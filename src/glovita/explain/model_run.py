"""`glovita_explain` for end-to-end runs: an encoder and a classification head trained on images.

For every case of the chosen split the input is built exactly as in validation (the run's own dataset
and test transform), and the explained score `target @ logits` is attributed to the input:

- `lrp`: conservative LRP through the whole network (glovita.explain.rules), signed, input resolution;
- `tokens`: exact split over the encoder's output tokens when the pooled feature is their mean and the
  head is affine (e.g. nnFoundation PRIMUS: 8^3-voxel tokens), signed, cheap;
- `ig`, `occlusion`: integrated gradients and block occlusion as references (slow: `comparison_cases`).

Multi-class runs explain a class against the others (or alone); multilabel runs explain the logit of one
label. Faithfulness removes image blocks (set to `baseline`, by default 0, the mean intensity of z-scored
images) in the order of the block-summed relevance, most and least relevant first. Masks next to the images
are compared with the relevances when the model input is the raw image or its centre crop/pad, up to an
affine intensity transform (normalisation), which is checked per case on the image itself.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm import tqdm

from glovita.training.checkpoint_io import load_run_checkpoint
from glovita.explain.metrics import region_metrics
from glovita.explain.readers import build_reader, resample_nearest
from glovita.explain.relevance import faithfulness_sign, target_vector
from glovita.explain.report import figure_selection, file_name, print_summary, read_case_table, summaries, write_run_outputs
from glovita.explain.report import region as mask_region
from glovita.explain.rules import autocast_dtype, efficient_attention, input_relevance, integrated_gradients, prefer_sdpa, rule_check, rule_warnings
from glovita.explain.tokens import token_size as token_size_of

if TYPE_CHECKING:
    from glovita.cli.explain import ExplainConfig

MODEL_METHODS = ("lrp", "tokens", "ig", "occlusion")
DEFAULT_METHODS = ("lrp", "tokens")
SLOW_METHODS = ("ig", "occlusion")
MODEL_DEFAULTS = {"ig_steps": 32, "faithfulness_steps": 10}
RULE_CHECK_TOLERANCE = 0.05  # |sum(relevance) / score - 1| on the constant-free model


# ---------------------------------------------------------------------------
# block helpers (any spatial dimensionality, block edge per axis)


def _block_shape(block: int | tuple[int, ...], ndim: int) -> tuple[int, ...]:
    return (int(block),) * ndim if isinstance(block, (int, np.integer)) else tuple(int(b) for b in block)


def _pad_to(array: np.ndarray, block: tuple[int, ...]) -> np.ndarray:
    pad = [(0, (-s) % b) for s, b in zip(array.shape, block)]
    return np.pad(array, pad) if any(p for _, p in pad) else array


def block_sums(values: np.ndarray, block: int | tuple[int, ...]) -> np.ndarray:
    """Sum of `values` (*spatial) over non-overlapping blocks (edge length per axis; the last blocks may be partial)."""
    block = _block_shape(block, values.ndim)
    padded = _pad_to(values, block)
    shape = []
    for s, b in zip(padded.shape, block):
        shape += [s // b, b]
    return padded.reshape(shape).sum(axis=tuple(range(1, 2 * values.ndim, 2)))


def block_any(mask: np.ndarray, block: int | tuple[int, ...]) -> np.ndarray:
    return block_sums(mask.astype(np.float32), block) > 0


def spread_blocks(values: np.ndarray, block: int | tuple[int, ...], shape: tuple[int, ...]) -> np.ndarray:
    """A block grid of totals as a per-voxel density on `shape` (each block's total spread uniformly)."""
    sizes = _block_shape(block, len(shape))
    dense = values / float(np.prod(sizes))
    for axis, size in enumerate(sizes):
        dense = np.repeat(dense, size, axis=axis)
    return dense[tuple(slice(0, s) for s in shape)]


def block_label(block: tuple[int, ...]) -> str:
    return "x".join(str(b) for b in block)


def patch_size(model: torch.nn.Module) -> tuple[int, ...] | None:
    """Kernel of a ViT-style patch embedding (the first convolution with stride == kernel > 1), else None."""
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
            kernel, stride = tuple(module.kernel_size), tuple(module.stride)
            return kernel if kernel == stride and max(kernel) > 1 else None
    return None


# ---------------------------------------------------------------------------
# attributions


def token_split(model, x: torch.Tensor, target: torch.Tensor, logits: torch.Tensor, autocast_dtype) -> dict | str:
    """Exact split of the score over the encoder's output tokens when the pooled feature is their mean.

    Returns the split, or the reason why it does not apply (no token grid, the head does not reproduce the
    model's logits from the token mean, or the head is not affine in the pooled feature).
    """
    from glovita.models.feature_aggregator import aggregate_features

    encoder = getattr(model, "encoder", None)
    if encoder is None or not hasattr(encoder, "forward_token_grid") or getattr(model.cls_head, "consumes_raw_features", False):
        return "the encoder has no token grid"
    with torch.no_grad(), torch.autocast(x.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        grid = encoder.forward_token_grid(x).float()  # (1, D, *grid)
    tokens = grid[0].flatten(1)  # (D, T)
    pooled = tokens.mean(dim=1, keepdim=True).T.clone().requires_grad_()

    def head(features):
        return model.cls_head(aggregate_features(features, model.feature_aggregation_method)).float()[0]

    with torch.enable_grad():
        head_logits = head(pooled)
        score = (head_logits * target.to(x.device)).sum()
        (grad,) = torch.autograd.grad(score, pooled)
    if not torch.allclose(head_logits, logits.to(head_logits), rtol=5e-2, atol=5e-2 * float(logits.abs().max()) + 1e-3):
        return "the head does not reproduce the logits from the token mean"
    with torch.no_grad():
        at_zero, at_double = head(torch.zeros_like(pooled)), head(2 * pooled)
        curvature = float((at_double - 2 * head_logits + at_zero).abs().max())
        if curvature > 1e-3 * (float(head_logits.abs().max()) + 1.0):  # f(2p) - 2 f(p) + f(0) = 0 for affine heads
            return "the head is not affine in the pooled feature"
        values = (tokens * grad.T).sum(dim=0) / tokens.shape[1]
        bias = float((at_zero * target.to(x.device)).sum())
    spatial = tuple(x.shape[2:])
    grid_shape = tuple(grid.shape[2:])
    return {
        "grid": values.reshape(grid_shape).cpu().numpy(),
        "token_size": token_size_of(spatial, grid_shape),
        "conservation_error": abs(float(values.sum()) + bias - float(score.detach())),
        "bias": bias,
    }


@torch.no_grad()
def _scores(model, inputs: torch.Tensor, target: torch.Tensor, autocast_dtype, batch_size: int) -> np.ndarray:
    out = []
    for start in range(0, len(inputs), batch_size):
        with torch.autocast(inputs.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            logits = model(inputs[start : start + batch_size]).float()
        out.append((logits * target.to(logits)).sum(dim=1))
    return torch.cat(out).cpu().numpy()


def _masked_inputs(x: torch.Tensor, removed: list[np.ndarray], block: int | tuple[int, ...], baseline: float = 0.0) -> torch.Tensor:
    """One input per boolean block mask in `removed`, with the removed blocks set to `baseline`."""
    spatial = tuple(x.shape[2:])
    batch = x.repeat(len(removed), *([1] * (x.ndim - 1)))
    for i, mask in enumerate(removed):
        keep = torch.from_numpy(spread_blocks((~mask).astype(np.float32), block, spatial) > 0).to(x.device)
        batch[i] = torch.where(keep, batch[i], torch.full_like(batch[i], baseline))
    return batch


def occlusion(model, x, target, size: int, autocast_dtype, batch_size: int, base_score: float, baseline: float = 0.0) -> np.ndarray:
    """Score drop when each block of edge `size` is set to `baseline`: a block grid of signed relevances."""
    grid_shape = tuple(math.ceil(s / size) for s in x.shape[2:])
    drops = np.zeros(int(np.prod(grid_shape)), dtype=np.float32)
    indices = np.arange(len(drops))
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        masks = [np.isin(np.arange(len(drops)), [i]).reshape(grid_shape) for i in chunk]
        drops[chunk] = base_score - _scores(model, _masked_inputs(x, masks, size, baseline), target, autocast_dtype, batch_size)
    return drops.reshape(grid_shape)


def block_faithfulness(model, x, target, block_maps: dict[str, np.ndarray], block: int | tuple[int, ...], steps: int, seed: int,
                       sign: float, autocast_dtype, batch_size: int, base_score: float, baseline: float = 0.0) -> dict[str, dict[str, float]]:
    """AUPC of most/least relevant first block removal and their difference (SRG) per method, plus a random order.

    `sign` orients the explained score and the signed relevances (see relevance.faithfulness_sign).
    """
    grid_shape = next(iter(block_maps.values())).shape
    n = int(np.prod(grid_shape))
    fractions = np.linspace(0.0, 1.0, steps, endpoint=False)
    counts = [min(int(round(f * n)), n - 1) for f in fractions]
    rankings = {m: sign * v.ravel() for m, v in block_maps.items()}
    rankings["random"] = np.random.default_rng(seed).random(n)
    oriented = sign * target
    results = {}
    for method, relevance in rankings.items():
        descending = np.argsort(-relevance, kind="stable")
        curves = []
        for order in (descending, descending[::-1]):
            masks = []
            for count in counts[1:]:
                mask = np.zeros(n, dtype=bool)
                mask[order[:count]] = True
                masks.append(mask.reshape(grid_shape))
            curve = np.concatenate([[sign * base_score], _scores(model, _masked_inputs(x, masks, block, baseline), oriented, autocast_dtype, batch_size)])
            curves.append(curve.mean())
        results[method] = {"aupc_morf": float(curves[0]), "aupc_lerf": float(curves[1]), "srg": float(curves[1] - curves[0])}
    return results


# ---------------------------------------------------------------------------
# masks on the model input grid


def _align(raw: np.ndarray, shape: tuple[int, ...]) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    """Centre crop/pad of `raw` to `shape`: (source slices, destination slices)."""
    src, dst = [], []
    for r, s in zip(raw.shape, shape):
        if r >= s:
            start = (r - s) // 2
            src.append(slice(start, start + s))
            dst.append(slice(0, s))
        else:
            start = (s - r) // 2
            src.append(slice(0, r))
            dst.append(slice(start, start + r))
    return tuple(src), tuple(dst)


def _affinely_equal(raw: np.ndarray, model: np.ndarray, tolerance: float = 1e-3, share: float = 0.99) -> bool:
    """Is `model` = a * `raw` + b (a > 0) for at least `share` of the voxels (clipped extremes may differ)?"""
    r, m = raw.ravel().astype(np.float64), model.ravel().astype(np.float64)
    if len(r) > 1_000_000:  # a fixed subsample is enough to recognise the transform
        pick = np.random.default_rng(0).choice(len(r), 1_000_000, replace=False)
        r, m = r[pick], m[pick]
    spread = m.std()
    if r.std() == 0 or spread == 0:
        return bool(np.allclose(r, m, rtol=tolerance, atol=tolerance))
    a, b = np.polyfit(r, m, 1)
    return bool(a > 0 and (np.abs(m - (a * r + b)) <= tolerance * spread).mean() >= share)


def mask_on_input(raw_mask: np.ndarray, raw_image: np.ndarray, model_image: np.ndarray) -> np.ndarray | None:
    """The mask on the model's input grid, if the input is the raw image or its centre crop/pad up to an affine
    intensity transform (checked on the image). Masks on another grid than the raw image are resampled first."""
    if raw_mask.shape != raw_image.shape:
        if raw_mask.ndim != raw_image.ndim:
            return None
        raw_mask = resample_nearest(raw_mask, raw_image.shape)
    src, dst = _align(raw_image, model_image.shape)
    if not _affinely_equal(raw_image[src], model_image[dst]):
        return None
    out = np.zeros(model_image.shape, dtype=raw_mask.dtype)
    out[dst] = raw_mask[src]
    return out


# ---------------------------------------------------------------------------


def _image_dir(dataset) -> Path | None:
    for attribute in ("img_dir", "images_root"):
        if getattr(dataset, attribute, None) is not None:
            return Path(getattr(dataset, attribute))
    return None


def _case_ids(dataset, image_dir: Path | None) -> list[str]:
    """Case ids: the dataset's own, else image paths relative to the image folder without suffix, else indices."""
    if getattr(dataset, "case_ids", None) is not None:
        return [str(c) for c in dataset.case_ids]
    paths = getattr(dataset, "img_paths", None)
    if paths is not None and image_dir is not None:
        ids = []
        for path in paths:
            path = Path(path)
            try:
                relative = path.relative_to(image_dir)
            except ValueError:
                relative = Path(path.name)
            ids.append(str(relative.with_suffix("")))
        return ids
    return [str(i) for i in range(len(dataset))]


class _ModelRun:
    """One trained end-to-end run with its validation dataset and image/mask access."""

    def __init__(self, ckpt_path: Path, config: ExplainConfig, map_path, device: torch.device):
        from glovita.cli.infer import _build_loader, _load_model, _load_run_config
        from glovita.configs.dataloading import DataloadingConfig
        from glovita.explain.report import SkipRun

        self.run_config = _load_run_config(ckpt_path)
        data = self.run_config.data
        if getattr(data, "task", "Classification") != "Classification":
            raise SkipRun(f"{getattr(data, 'task', '?')} run: explanations need a classification run")
        root = config.data_root_dir or map_path(data.data_root_dir)
        data = data.model_copy(update={"data_root_dir": root})
        state = load_run_checkpoint(ckpt_path, mmap=True)
        loader = _build_loader(data, self.run_config, ckpt_path, state, DataloadingConfig(batch_size=1, num_workers=0), config.split)
        self.dataset = loader.dataset
        self.model = _load_model(ckpt_path, state).to(device).eval()
        prefer_sdpa(self.model)
        del state
        self.device = device
        self.dtype = autocast_dtype(config.precision, device)
        self.multilabel = getattr(data, "subtask", None) == "multilabel"
        self.num_classes = int(getattr(data, "num_classes", None) or 1)
        self.single_logit = self.num_classes == 1 and not self.multilabel  # binary classification with one logit
        self.root = Path(getattr(self.dataset, "root", root))
        image_dir = _image_dir(self.dataset)
        self.case_ids = _case_ids(self.dataset, image_dir)
        self.image_reader = build_reader(image_dir, config.image_format) if image_dir is not None else None
        self.mask_reader = build_reader(self.root / config.masks_dir, config.image_format) if config.use_masks else None
        self.case_table = read_case_table(config.case_table or self.root / "cases.csv")
        self.warned: set[str] = set()

    def warn_once(self, key: str, message: str) -> None:
        if key not in self.warned:
            print(f"  {message}")
            self.warned.add(key)


def _region_rows(voxel_maps: dict[str, np.ndarray], block: tuple[int, ...], mask: np.ndarray, config: ExplainConfig) -> dict:
    row = {}
    for name, labels in (("target", config.target_labels), ("context", config.context_labels)):
        region = mask_region(mask, labels)
        if region is None or not region.any():
            continue
        inside = block_any(region, block).ravel()
        for method, voxels in voxel_maps.items():
            row.update(region_metrics(block_sums(voxels, block).ravel(), inside, True, f"{method}_{name}_"))
            positive = np.clip(voxels, 0, None)
            row[f"{method}_{name}_voxel_chance"] = float(region.mean())
            row[f"{method}_{name}_voxel_share"] = float(positive[region].sum() / positive.sum()) if positive.sum() > 0 else math.nan
    return row


def _prediction(run: _ModelRun, logits: torch.Tensor, y, config: ExplainConfig) -> tuple[dict, torch.Tensor, float]:
    """Table columns of the prediction, the target vector over the logits and the faithfulness orientation."""
    if run.single_logit:  # binary classification with one logit: explain it, i.e. the evidence for class 1
        p = float(logits.sigmoid()[0])
        prediction = int(p > 0.5)
        label = int(round(float(torch.as_tensor(y).reshape(-1)[0])))
        target = torch.ones(1)
        row = {"label": label, "prediction": prediction, "correct": int(prediction == label),
               "prob_predicted": p if prediction else 1.0 - p, "target_class": 1, "prob_target": p}
        return row, target.to(logits.device), -1.0 if prediction == 0 else 1.0
    if run.multilabel:  # explain the logit of one label: present (p > 0.5) or absent
        probs = logits.sigmoid()
        target_class = config.target_class if config.target_class is not None else int(probs.argmax())
        p = float(probs[target_class])
        prediction = int(p > 0.5)
        label = int(round(float(torch.as_tensor(y).reshape(-1)[target_class])))
        target = target_vector(len(logits), target_class, "none")
        row = {"label": label, "prediction": prediction, "correct": int(prediction == label),
               "prob_predicted": p if prediction else 1.0 - p, "target_class": target_class, "prob_target": p}
    else:
        probs = logits.softmax(dim=0)
        prediction = int(probs.argmax())
        target_class = config.target_class if config.target_class is not None else (1 if run.num_classes == 2 else prediction)
        target = target_vector(run.num_classes, target_class, config.contrast)
        label = int(y)
        row = {"label": label, "prediction": prediction, "correct": int(prediction == label), "prob_predicted": float(probs[prediction]),
               "target_class": target_class, "prob_target": float(probs[target_class])}
    sign = faithfulness_sign(run.num_classes, config.contrast, prediction, target_class, run.multilabel)
    return row, target.to(logits.device), sign


def _explain_case(run: _ModelRun, index: int, config: ExplainConfig, methods: list[str], ig_steps: int, steps: int,
                  measure: bool, check_precision: bool = False) -> tuple[dict, dict, dict, np.ndarray, np.ndarray | None]:
    """Relevances of one case; with `measure` also faithfulness and mask metrics. Returns row, arrays, voxel maps, input, mask."""
    device, dtype = run.device, run.dtype
    case_id = run.case_ids[index]
    x, y = run.dataset[index]
    x = x.unsqueeze(0).float().to(device)
    with torch.no_grad(), torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        logits = run.model(x).float()[0]
    prediction_row, target, sign = _prediction(run, logits, y, config)
    score = float((logits * target).sum())
    row = {"case_id": case_id, **prediction_row, "score": score}
    for column in config.group_by:
        row[column] = run.case_table.get(case_id, {}).get(column, "")
    if measure and dtype == torch.float16 and check_precision:  # fp16 is not the training precision: compare with fp32
        with torch.no_grad():
            reference = run.model(x).float()[0]
        row["logit_fp32_deviation"] = float((reference - logits).abs().max())

    spatial = tuple(x.shape[2:])
    voxel_maps: dict[str, np.ndarray] = {}
    arrays: dict[str, np.ndarray] = {"target": target.cpu().numpy(), "logits": logits.cpu().numpy()}
    token_size = None
    if "tokens" in methods:
        split = token_split(run.model, x, target, logits, dtype)
        if isinstance(split, str):
            run.warn_once("tokens", f"tokens skipped: {split}")
        else:
            token_size = split["token_size"]
            voxel_maps["tokens"] = spread_blocks(split["grid"], token_size, spatial)
            arrays.update(relevance_tokens=split["grid"].astype(np.float32), token_size=np.array(token_size))
            row["tokens_conservation_error"] = split["conservation_error"]
            row["tokens_bias"] = split["bias"]
    if "lrp" in methods:
        report: dict = {}
        relevance, lrp_logits = input_relevance(run.model, x, target, dtype, config.grad_checkpointing, report)
        for warning in rule_warnings(report):
            run.warn_once(warning, warning)
        voxel_maps["lrp"] = relevance.sum(dim=0).float().cpu().numpy()
        row["lrp_input_fraction"] = float(voxel_maps["lrp"].sum()) / score if score != 0 else math.nan
        row["lrp_logit_deviation"] = float((lrp_logits - logits).abs().max())  # the rules must not change the forward pass
    if "ig" in methods:
        voxel_maps["ig"] = integrated_gradients(run.model, x, target, ig_steps, dtype, config.grad_checkpointing, config.baseline).sum(dim=0).float().cpu().numpy()
        baseline_score = _scores(run.model, torch.full_like(x, config.baseline), target, dtype, 1)[0]
        row["ig_completeness_error"] = abs(float(voxel_maps["ig"].sum()) - (score - float(baseline_score)))
    if "occlusion" in methods:
        drops = occlusion(run.model, x, target, config.occlusion_size, dtype, config.perturbation_batch_size, score, config.baseline)
        voxel_maps["occlusion"] = spread_blocks(drops, config.occlusion_size, spatial)
        arrays["relevance_occlusion"] = drops

    if config.faithfulness_block is not None:
        block = (config.faithfulness_block,) * len(spatial)
    else:
        block = token_size or patch_size(run.model) or (16,) * len(spatial)
    block = tuple(min(int(b), s) for b, s in zip(block, spatial))
    block_maps = {m: block_sums(v, block) for m, v in voxel_maps.items()}
    arrays.update({f"blocks_{m}": v.astype(np.float32) for m, v in block_maps.items()})
    arrays["block_size"] = np.array(block)
    if measure and config.faithfulness and block_maps:
        results = block_faithfulness(
            run.model, x, target, block_maps, block, steps, seed=index, sign=sign,
            autocast_dtype=dtype, batch_size=config.perturbation_batch_size, base_score=score, baseline=config.baseline,
        )
        for method, values in results.items():
            row.update({f"{method}_{k}": v for k, v in values.items()})

    mask = None
    if run.mask_reader is not None and run.image_reader is not None and run.mask_reader.exists(case_id) and run.image_reader.exists(case_id):
        mask = mask_on_input(run.mask_reader.read(case_id), run.image_reader.read(case_id), x[0, 0].float().cpu().numpy())
        if mask is None:
            run.warn_once("mask", f"masks skipped for {case_id} (and possibly others): the input is not the raw image or its centre crop/pad")
    if measure and mask is not None:
        row.update(_region_rows(voxel_maps, block, mask, config))
    return row, arrays, voxel_maps, x[0].float().cpu().numpy(), mask


def explain_run(ckpt_path: Path, config: ExplainConfig, map_path) -> dict:
    methods = [m for m in (config.methods or DEFAULT_METHODS) if m in MODEL_METHODS]
    ig_steps = config.ig_steps or MODEL_DEFAULTS["ig_steps"]
    steps = config.faithfulness_steps or MODEL_DEFAULTS["faithfulness_steps"]
    device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    run = _ModelRun(ckpt_path, config, map_path, device)
    with efficient_attention():
        return _explain_run(run, ckpt_path, config, methods, ig_steps, steps)


def _rule_check(run: _ModelRun, index: int, config: ExplainConfig) -> dict:
    """Bias-free conservation of LRP on the first case: tells whether the rules cover every non-linearity of the model."""
    x, y = run.dataset[index]
    x = x.unsqueeze(0).float().to(run.device)
    with torch.no_grad(), torch.autocast(run.device.type, dtype=run.dtype, enabled=run.dtype is not None):
        logits = run.model(x).float()[0]
    _, target, _ = _prediction(run, logits, y, config)
    check = rule_check(run.model, x, target, run.dtype, config.grad_checkpointing)
    ratio = check["ratio"]
    ok = math.isfinite(ratio) and abs(ratio - 1) <= RULE_CHECK_TOLERANCE * (5 if run.dtype is not None else 1)
    print(f"  LRP rule check (constants zeroed): sum(relevance) / score = {ratio:.3f}" + ("" if ok else "  <- the rules do not cover this model"))
    if not ok:
        for warning in check["warnings"]:
            print(f"    {warning}")
    return {"lrp_rule_ratio": ratio, "lrp_rules_conservative": ok, "lrp_rule_warnings": check["warnings"]}


def _explain_run(run: _ModelRun, ckpt_path: Path, config: ExplainConfig, methods: list[str], ig_steps: int, steps: int) -> dict:
    run_dir = ckpt_path.parent.parent
    name = str(run_dir.relative_to(config.exp_dir)) if run_dir != config.exp_dir else run_dir.name
    out_dir = config.output_dir / name
    (out_dir / "relevance").mkdir(parents=True, exist_ok=True)
    precision = {None: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}[run.dtype]
    kind = "multilabel" if run.multilabel else ("binary (one logit)" if run.single_logit else f"{run.num_classes}-class")
    print(f"\n{name}: end-to-end {kind} run, {len(run.case_ids)} {config.split} cases, methods {', '.join(methods)}, {precision} on {run.device}")
    if run.multilabel and config.contrast == "rest":
        print("  multilabel: each case explains the logit of one label (--target_class, default: the most probable label)")
    if config.use_masks and run.mask_reader is None:
        print("  no masks found: region metrics are skipped")

    wanted = set(config.case_ids) if config.case_ids is not None else None
    indices = [i for i, c in enumerate(run.case_ids) if wanted is None or c in wanted]
    indices = indices[: config.max_cases] if config.max_cases else indices
    fixed_figures = set(config.figure_cases or [])
    missing = fixed_figures - {run.case_ids[i] for i in indices}
    if missing:
        print(f"  figure cases not among the explained cases (skipped): {', '.join(sorted(missing))}")
    checks = _rule_check(run, indices[0], config) if indices and "lrp" in methods else {}
    rows, index_of = [], {}
    for position, index in enumerate(tqdm(indices, desc="cases")):
        case_methods = [m for m in methods if m not in SLOW_METHODS or position < config.comparison_cases]
        row, arrays, voxel_maps, image, mask = _explain_case(
            run, index, config, case_methods, ig_steps, steps, measure=True, check_precision=position < config.comparison_cases
        )
        keep_voxels = config.save_voxel_relevance == "all" or (config.save_voxel_relevance == "figures" and row["case_id"] in fixed_figures)
        if keep_voxels:
            arrays.update({f"voxels_{m}": v.astype(np.float16) for m, v in voxel_maps.items() if m in ("lrp", "ig")})
        np.savez_compressed(out_dir / "relevance" / f"{file_name(row['case_id'])}.npz", **arrays)
        if row["case_id"] in fixed_figures:
            _figure(row, voxel_maps, image, mask, config, out_dir, tuple(arrays["block_size"]))
        rows.append(row)
        index_of[row["case_id"]] = (index, position)

    if not fixed_figures:  # the most confident cases per cell, recomputed (no faithfulness) to keep memory flat
        for case_id in tqdm(figure_selection(rows, config.num_figures), desc="figures"):
            index, position = index_of[case_id]
            figure_methods = [m for m in methods if m not in SLOW_METHODS or position < config.comparison_cases]
            if config.figure_method in figure_methods:
                figure_methods = [config.figure_method]
            row = next(r for r in rows if r["case_id"] == case_id)
            _, figure_arrays, voxel_maps, image, mask = _explain_case(run, index, config, figure_methods, ig_steps, steps, measure=False)
            _figure(row, voxel_maps, image, mask, config, out_dir, tuple(figure_arrays["block_size"]))
            if config.save_voxel_relevance == "figures":
                path = out_dir / "relevance" / f"{file_name(case_id)}.npz"
                with np.load(path) as saved:
                    arrays = dict(saved)
                arrays.update({f"voxels_{m}": v.astype(np.float16) for m, v in voxel_maps.items() if m in ("lrp", "ig")})
                np.savez_compressed(path, **arrays)

    summary = summaries(rows, config.group_by)
    summary["checks"] = checks
    write_run_outputs(out_dir, rows, summary)
    print_summary(name, summary, [m for m in MODEL_METHODS if any(f"{m}_srg" in r for r in rows)])
    return summary


def _figure(row: dict, voxel_maps: dict, image: np.ndarray, mask, config: ExplainConfig, out_dir: Path, block: tuple[int, ...]) -> None:
    from glovita.explain.plotting import VolumeFigure, plot_volume

    method = config.figure_method if config.figure_method in voxel_maps else next(iter(voxel_maps), None)
    if method is None:
        return
    relevance = voxel_maps[method]
    dense = method in ("lrp", "ig")
    resolution = ""
    if dense and config.figure_resolution == "blocks":
        relevance = spread_blocks(block_sums(relevance, block), block, relevance.shape)
        resolution = f" (summed per {block_label(block)} block)"
    title = (
        f"{row['case_id']}  label {row['label']}  predicted {row['prediction']} (p = {row['prob_predicted']:.2f})  "
        f"{method}{resolution} for class {row['target_class']}: score {row['score']:.2f}"
    )
    shown_image = None
    if config.use_images:
        shown_image = image[0] if relevance.ndim == 3 or image.shape[0] == 1 else image
    figure = VolumeFigure(
        case_id=row["case_id"],
        title=title,
        relevance=relevance,
        image=shown_image,
        target_mask=mask_region(mask, config.target_labels) if mask is not None else None,
        context_mask=mask_region(mask, config.context_labels) if mask is not None else None,
        axes_names="zyx" if relevance.ndim == 3 else "yx",
        first_axis_up=config.first_axis_up,
        smoothing=config.figure_smoothing if dense and config.figure_resolution == "voxels" else 0.0,
        unit="voxel" if relevance.ndim == 3 else "pixel",
    )
    plot_volume(figure, out_dir / "figures" / f"{file_name(row['case_id'])}.png")
