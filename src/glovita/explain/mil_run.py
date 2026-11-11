"""`glovita_explain` for MIL runs (CLAM, bag_pool) on their bags of precomputed features.

For every case of the chosen split: signed instance relevances (xMIL-LRP and other methods, see
glovita.explain.relevance), their faithfulness (instance dropping, needs no labels or masks), and
figures on the case image (3D volumes: orthogonal planes; 2D images and whole-slide images: an overlay on
a downsampled image). If segmentation masks exist next to the images (on the image grid or a coarser one,
e.g. a slide mask at a lower pyramid level), the relevances are also compared with a target region (e.g. a
lesion) and a context region (e.g. the organ). Optionally the relevance is split further over the encoder's
output tokens or carried through the encoder onto the image (glovita.explain.instance_input).

    output_dir/<run>/per_case.csv            one row per case: prediction, score, metrics per method
    output_dir/<run>/summary.json            means over all cases, correct cases, labels and groups
    output_dir/<run>/relevance/<case>.npz    per-instance relevances and boxes (+ token / input relevances)
    output_dir/<run>/figures/<case>.png
    output_dir/summary.json                  the summaries of all runs

Bag files are read like the training run read them (glovita.datasets.precomputed_features): variable-size
bags (`bag_ptr` or `bag_lengths`) or fixed-size bags (B, N, D), with the run's `dataset_kwargs` key names.
The command and its options are in glovita.cli.explain; runs on images go to glovita.explain.model_run.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np
import torch
from tqdm import tqdm

from glovita.training.checkpoint_io import load_run_checkpoint
from glovita.explain.geometry import BagGeometry, InstanceBoxes, bag_attr
from glovita.explain.metrics import region_metrics
from glovita.explain.readers import build_reader, resample_nearest
from glovita.explain.relevance import METHODS, SIGNED_METHODS, explain_bag, faithfulness, faithfulness_sign, target_vector, token_relevance
from glovita.explain.report import SkipRun, figure_selection, file_name, print_summary, read_case_table, summaries, write_run_outputs
from glovita.explain.report import region as mask_region
from glovita.explain.rules import autocast_dtype, efficient_attention
from glovita.explain.tokens import token_box_starts

if TYPE_CHECKING:
    from glovita.cli.explain import ExplainConfig

MIL_DEFAULTS = {"ig_steps": 64, "faithfulness_steps": 20}
MASK_MAX_SIZE = 2**28  # voxels/pixels of a mask read for the metrics (slides: the pyramid level that fits)
FIGURE_MAX_SIZE = 2048 * 2048  # pixels of the downsampled image of 2D figures
RULE_CHECK_TOLERANCE = 0.05


class _Run:
    """One trained run with its head, bag file and image/mask access."""

    def __init__(self, ckpt_path: Path, config: ExplainConfig, map_path):
        from glovita.cli.infer import _load_model, _load_run_config
        from glovita.datasets.precomputed_features import PrecomputedFeaturesDataset

        self.run_config = _load_run_config(ckpt_path)
        data = self.run_config.data
        if data.dataset != "precomputed_features":
            raise ValueError(f"{ckpt_path}: MIL explanations need runs trained on precomputed_features bags, not {data.dataset!r}.")
        bags_file = config.bags_file or getattr(data, f"{config.split}_features_file")
        if bags_file is None:
            raise ValueError(f"{ckpt_path}: the run config has no {config.split} file; pass --bags_file.")
        self.bags_file = map_path(bags_file)
        kwargs = {k: v for k, v in data.dataset_kwargs.items() if k in ("feature_key", "label_key", "bag_ptr_key", "bag_lengths_key")}
        self.dataset = PrecomputedFeaturesDataset(self.bags_file, **kwargs)
        if not self.dataset.is_bag_dataset:
            raise SkipRun(f"{self.bags_file} holds instance features, not bags: not a MIL run")
        state = load_run_checkpoint(ckpt_path, mmap=True)
        self.head = _load_model(ckpt_path, state).head.eval()
        if not getattr(self.head, "consumes_raw_features", False):
            raise SkipRun(f"head {type(self.head).__name__} does not take bags: not a MIL run")
        if getattr(data, "task", "Classification") != "Classification":
            raise SkipRun(f"{data.task} run: explanations need a classification run")
        self.num_classes = int(data.num_classes)
        self.multilabel = getattr(data, "subtask", None) == "multilabel"
        self.standardize = None
        if getattr(data, "standardize_features", False):  # recomputed from the training file, as the training run did
            mean, std = PrecomputedFeaturesDataset(map_path(data.train_features_file), **kwargs).compute_feature_stats()
            self.standardize = (torch.from_numpy(mean), torch.from_numpy(std))

        self.labels = self.dataset.labels
        self.case_ids = self.dataset.case_ids or [str(i) for i in range(len(self.dataset))]
        with h5py.File(self.bags_file, "r") as f:
            self.attrs = dict(f.attrs)
            self.has_coords = "coords" in f
        self.geometry = BagGeometry.from_attrs(self.attrs) if self.has_coords else None

        root = config.data_root_dir or (map_path(bag_attr(self.attrs, "data_root_dir")) if "data_root_dir" in self.attrs else None)
        images_dir = config.images_dir or bag_attr(self.attrs, "images_dir") or "images"
        self.root = root
        self.image_reader = build_reader(root / images_dir, config.image_format) if root is not None and config.use_images else None
        self.mask_reader = build_reader(root / config.masks_dir, config.image_format) if root is not None and config.use_masks else None
        self.case_table = read_case_table(config.case_table or (root / "cases.csv" if root is not None else None))
        self._masks: dict[str, tuple] = {}

    def bag(self, index: int) -> tuple[torch.Tensor, np.ndarray | None]:
        features = self.dataset[index][0].float()  # as stored (the dataset itself is not standardised)
        coords = None
        if self.has_coords:
            with h5py.File(self.bags_file, "r") as f:
                if self.dataset.is_variable_bag_dataset:
                    coords = f["coords"][int(self.dataset.bag_ptr[index]) : int(self.dataset.bag_ptr[index + 1])]
                else:
                    coords = f["coords"][index]
        if self.standardize is not None:
            features = (features - self.standardize[0]) / self.standardize[1]
        return features, coords

    def target(self, target_class: int, config: ExplainConfig) -> torch.Tensor:
        """Weights of the explained score over the logits (multilabel: the label's logit alone)."""
        return target_vector(self.num_classes, target_class, "none" if self.multilabel else config.contrast)

    def prediction(self, logits: torch.Tensor, index: int, config: ExplainConfig) -> tuple[dict, float]:
        """Prediction columns of one case (multilabel: of the explained label) and the faithfulness orientation."""
        label = self.labels[index]
        if self.multilabel:
            probs = logits.sigmoid()
            target_class = config.target_class if config.target_class is not None else int(probs.argmax())
            p = float(probs[target_class])
            prediction, label = int(p > 0.5), int(np.asarray(label).reshape(-1)[target_class])
            row = {"label": label, "prediction": prediction, "correct": int(prediction == label),
                   "prob_predicted": p if prediction else 1.0 - p, "target_class": target_class, "prob_target": p}
        else:
            probs = logits.softmax(dim=0)
            prediction = int(probs.argmax())
            target_class = config.target_class if config.target_class is not None else (1 if self.num_classes == 2 else prediction)
            row = {"label": int(label), "prediction": prediction, "correct": int(prediction == int(label)),
                   "prob_predicted": float(probs[prediction]), "target_class": target_class, "prob_target": float(probs[target_class])}
        sign = faithfulness_sign(self.num_classes, config.contrast, row["prediction"], target_class, self.multilabel)
        return row, sign

    def image_shape(self, case_id: str, boxes_extent=None) -> tuple[int, ...] | None:
        """Full-resolution image shape (level 0 of a slide); the mask's if there is no image, else the boxes' extent."""
        for reader in (self.image_reader, self.mask_reader):
            if reader is not None and reader.exists(case_id):
                return reader.shape(case_id)
        return boxes_extent

    def mask(self, case_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        """The case mask (downsampled if huge) and its scale per axis relative to the image grid; None without a mask."""
        if self.mask_reader is None or not self.mask_reader.exists(case_id):
            return None
        if case_id not in self._masks:
            self._masks.clear()  # one case at a time
            mask, _ = self.mask_reader.downsampled(case_id, MASK_MAX_SIZE)
            image_shape = self.image_shape(case_id)
            scale = np.array(mask.shape, dtype=np.float64) / np.array(image_shape, dtype=np.float64) if image_shape is not None else np.ones(mask.ndim)
            self._masks[case_id] = (mask, scale)
        return self._masks[case_id]

    def mask_on_image(self, case_id: str, shape: tuple[int, ...]) -> np.ndarray | None:
        """The case mask on the full image grid `shape` (for dense maps of 3D volumes)."""
        mask = self.mask(case_id)
        return None if mask is None else resample_nearest(mask[0], shape)


def _explain_case(run: _Run, index: int, config: ExplainConfig) -> tuple[dict, dict]:
    """Relevances and metrics of one case; returns the table row and the arrays to save."""
    case_id = run.case_ids[index]
    features, coords = run.bag(index)
    with torch.no_grad():
        logits = run.head(features).reshape(-1)
    prediction_row, sign = run.prediction(logits, index, config)
    target = run.target(prediction_row["target_class"], config)
    relevances, info = explain_bag(run.head, features, target, tuple(config.methods), config.ig_steps)

    row = {"case_id": case_id, **prediction_row, "score": info["score"], "num_instances": len(features)}
    if "lrp" in relevances:
        row["lrp_bias"] = info["bias"]
        row["lrp_conservation_error"] = abs(float(relevances["lrp"].sum()) + info["bias"] - info["score"])
    for column in config.group_by:
        row[column] = run.case_table.get(case_id, {}).get(column, "")
    if config.faithfulness and len(features) > 1:
        results = faithfulness(run.head, features, target, relevances, config.faithfulness_steps, seed=index, sign=sign)
        for method, values in results.items():
            row.update({f"{method}_{k}": v for k, v in values.items()})

    arrays = {"target": target.numpy(), **{f"relevance_{m}": v for m, v in relevances.items()}}
    if coords is not None and run.geometry is not None:
        shape = run.image_shape(case_id)
        boxes = run.geometry.boxes(coords, shape)
        arrays.update(coords=coords, box_start=boxes.start, box_size=boxes.size)
        mask = run.mask(case_id)
        if mask is not None:
            mask, scale = mask
            on_mask = boxes.scaled(scale)
            for name, labels in (("target", config.target_labels), ("context", config.context_labels)):
                region = mask_region(mask, labels)
                if region is None or not region.any():
                    continue
                inside = on_mask.count_inside(region) > 0
                for method, values in relevances.items():
                    row.update(region_metrics(values, inside, method in SIGNED_METHODS, f"{method}_{name}_"))
    return row, arrays


def _token_pass(run: _Run, index: int, config: ExplainConfig, row: dict, arrays: dict, inputs) -> tuple[InstanceBoxes, np.ndarray]:
    """Split the LRP relevance of the chosen instances of one case over their encoder tokens (adds to row/arrays).

    Returns the token boxes and relevances for the figure.
    """
    case_id = run.case_ids[index]
    features, coords = run.bag(index)
    target = run.target(row["target_class"], config)
    explained = run.head.explain_instances(features, target)
    lrp = explained["lrp"].numpy()
    if config.token_top_k is None:
        chosen = np.arange(len(lrp))
    else:
        order = np.argsort(-lrp)
        chosen = list(order[: config.token_top_k])
        chosen += [i for i in order[::-1][: config.token_top_k] if lrp[i] < 0 and i not in chosen]
        chosen = np.array(chosen)

    inputs.prepare_case(case_id, run.image_reader.read_channels(case_id))
    grids = inputs.token_grids(arrays["box_start"][chosen])  # (k, D, *grid)
    grid = tuple(grids.shape[2:])
    token_size = np.array(inputs.token_size(grid))
    values, starts, cosines = [], [], []
    for j, instance in enumerate(chosen):
        token_features = grids[j].flatten(1).T  # (T, D)
        values.append(token_relevance(run.head, token_features, explained["lrp_scale"][instance], run.standardize).numpy())
        starts.append(token_box_starts(arrays["box_start"][instance], grid, token_size))
        stored = features[instance] if run.standardize is None else features[instance] * run.standardize[1] + run.standardize[0]
        cosines.append(float(torch.nn.functional.cosine_similarity(token_features.mean(0), stored, dim=0)))
    token_values = np.concatenate(values)
    token_boxes = InstanceBoxes(np.concatenate(starts), np.tile(token_size, (len(token_values), 1)))
    arrays.update(
        token_instances=chosen,
        token_relevance=np.stack(values).reshape(len(chosen), *grid).astype(np.float32),
        token_size=token_size,
    )
    # share of each instance's relevance that reaches its tokens (the rest stays with the biases)
    assigned = np.array([v.sum() / lrp[i] if lrp[i] != 0 else math.nan for v, i in zip(values, chosen)])
    arrays["token_assigned_fraction"] = assigned
    row["token_assigned_fraction_median"] = float(np.nanmedian(assigned)) if np.isfinite(assigned).any() else math.nan
    row["token_feature_cosine_min"] = min(cosines)

    mask = run.mask(case_id)
    if mask is not None:
        mask, scale = mask
        on_mask = token_boxes.scaled(scale)
        for name, labels in (("target", config.target_labels), ("context", config.context_labels)):
            region = mask_region(mask, labels)
            if region is not None and region.any():
                row.update(region_metrics(token_values, on_mask.count_inside(region) > 0, True, f"token_{name}_"))
    return token_boxes, token_values


def _input_pass(run: _Run, index: int, config: ExplainConfig, row: dict, arrays: dict, inputs, device: torch.device, report: dict) -> tuple:
    """Carry the LRP relevance of every instance of one case through the encoder onto the image (adds to row/arrays).

    Returns the block sums of the case map, the block shape and the map shape, for the figure.
    """
    import copy

    from glovita.explain.instance_input import case_input_relevance
    from glovita.explain.model_run import block_any, block_sums

    case_id = run.case_ids[index]
    features, coords = run.bag(index)
    target = run.target(row["target_class"], config)
    explained = run.head.explain_instances(features, target)
    lrp = explained["lrp"].numpy()
    stored = features if run.standardize is None else features * run.standardize[1] + run.standardize[0]
    head = copy.deepcopy(run.head).to(device).eval()
    volume = _case_input(run, inputs, case_id)
    result = case_input_relevance(
        head, inputs, case_id, volume, arrays["box_start"], coords, explained["lrp_scale"], stored,
        run.standardize, np.arange(len(lrp)), device, autocast_dtype(config.precision, device), config.token_batch_size,
        config.grad_checkpointing, report,
    )
    # on the map grid (tile bags: a downsampled level-0 grid with map_scale map pixels per image pixel)
    block = tuple(max(1, min(config.input_block, int(math.ceil(s * result["map_scale"])))) for s in arrays["box_size"].min(axis=0))
    blocks = block_sums(result["map"], block)
    arrays.update(input_relevance=blocks.astype(np.float32), input_block=np.array(block), input_assigned=result["assigned"])
    fractions = np.array([a / r if r != 0 else math.nan for a, r in zip(result["assigned"], lrp)])
    row["input_assigned_fraction"] = float(result["assigned"].sum() / lrp.sum()) if lrp.sum() != 0 else math.nan
    row["input_assigned_fraction_median"] = float(np.nanmedian(fractions)) if np.isfinite(fractions).any() else math.nan
    row["input_feature_cosine_min"] = float(result["cosines"].min())
    row["input_outside_share"] = float(abs(result["outside"]) / max(np.abs(result["assigned"]).sum(), 1e-30))
    mask = run.mask_on_image(case_id, result["map"].shape)
    if mask is not None:
        for name, labels in (("target", config.target_labels), ("context", config.context_labels)):
            region = mask_region(mask, labels)
            if region is None or not region.any():
                continue
            row.update(region_metrics(blocks.ravel(), block_any(region, block).ravel(), True, f"input_{name}_"))
            positive = np.clip(result["map"], 0, None)
            row[f"input_{name}_voxel_chance"] = float(region.mean())
            row[f"input_{name}_voxel_share"] = float(positive[region].sum() / positive.sum()) if positive.sum() > 0 else math.nan
    return blocks, block, result["map"].shape


def _title(row: dict, what: str) -> str:
    return f"{row['case_id']}  label {row['label']}  predicted {row['prediction']} (p = {row['prob_predicted']:.2f})  {what}"


def _input_figure(run: _Run, config: ExplainConfig, row: dict, input_data: tuple, path: Path) -> None:
    from glovita.explain.model_run import block_label, spread_blocks
    from glovita.explain.plotting import VolumeFigure, plot_volume

    blocks, block, shape = input_data
    case_id = row["case_id"]
    mask = run.mask_on_image(case_id, shape)
    figure = VolumeFigure(
        case_id=case_id,
        title=_title(row, f"lrp on the image (summed per {block_label(block)} block) for class {row['target_class']}: score {row['score']:.2f}"),
        relevance=spread_blocks(blocks, block, shape),
        image=run.image_reader.read(case_id) if config.use_images else None,
        target_mask=mask_region(mask, config.target_labels) if mask is not None else None,
        context_mask=mask_region(mask, config.context_labels) if mask is not None else None,
        axes_names=run.geometry.image_axes,
        first_axis_up=config.first_axis_up,
    )
    plot_volume(figure, path)


def _input_figure_2d(run: _Run, config: ExplainConfig, row: dict, input_data: tuple, path: Path) -> None:
    """2D images and slides: the input relevance (block sums) as an overlay on the image at the map's resolution."""
    from glovita.explain.model_run import block_label, spread_blocks
    from glovita.explain.plotting import VolumeFigure, plot_volume

    blocks, block, shape = input_data
    case_id = row["case_id"]
    image = None
    if config.use_images:
        image, _ = run.image_reader.downsampled(case_id, max(int(np.prod(shape)), 1), channels=True)
        image = np.stack([resample_nearest(channel, shape) for channel in image])
        image = image if image.shape[0] in (1, 3) else image[0]
    mask = run.mask_on_image(case_id, shape)
    figure = VolumeFigure(
        case_id=case_id,
        title=_title(row, f"lrp on the image (summed per {block_label(block)} map-pixel block) for class {row['target_class']}: score {row['score']:.2f}"),
        relevance=spread_blocks(blocks, block, shape),
        image=image,
        target_mask=mask_region(mask, config.target_labels) if mask is not None else None,
        context_mask=mask_region(mask, config.context_labels) if mask is not None else None,
        axes_names=run.geometry.image_axes,
        unit="pixel",
    )
    plot_volume(figure, path)


def _figure_method(config: ExplainConfig, arrays: dict) -> str:
    if f"relevance_{config.figure_method}" in arrays:
        return config.figure_method
    return next(m for m in config.methods if f"relevance_{m}" in arrays)


def _figure_title(row: dict, method: str) -> str:
    if method in SIGNED_METHODS:
        return _title(row, f"{method} for class {row['target_class']}: score {row['score']:.2f}")
    return _title(row, f"{method} (not class-specific; score for class {row['target_class']}: {row['score']:.2f})")


def _figure(run: _Run, index: int, config: ExplainConfig, row: dict, arrays: dict, path: Path, token_data=None) -> None:
    """3D: orthogonal planes through the strongest evidence (glovita.explain.plotting.plot_case)."""
    from glovita.explain.plotting import CaseFigure, plot_case

    case_id = run.case_ids[index]
    method = _figure_method(config, arrays)
    boxes = InstanceBoxes(arrays["box_start"], arrays["box_size"])
    shape = tuple(run.image_shape(case_id, boxes.extent()))
    mask = run.mask_on_image(case_id, shape)
    use_tokens = token_data is not None and method == "lrp"
    figure = CaseFigure(
        case_id=case_id,
        title=_figure_title(row, method),
        shape=shape,
        boxes=boxes,
        relevance=arrays[f"relevance_{method}"],
        axes_names=run.geometry.image_axes,
        stack_axis=run.geometry.stack_axis,
        image_reader=run.image_reader if run.image_reader is not None and run.image_reader.exists(case_id) and config.use_images else None,
        target_mask=mask_region(mask, config.target_labels) if mask is not None else None,
        context_mask=mask_region(mask, config.context_labels) if mask is not None else None,
        token_boxes=token_data[0] if use_tokens else None,
        token_relevance=token_data[1] if use_tokens else None,
        token_instances=arrays.get("token_instances") if use_tokens else None,
        first_axis_up=config.first_axis_up,
        signed=method in SIGNED_METHODS,
        value_name=method,
    )
    plot_case(figure, path)


def _figure_2d(run: _Run, index: int, config: ExplainConfig, row: dict, arrays: dict, path: Path) -> None:
    """2D images and whole-slide images: the instance relevance as an overlay on a downsampled image."""
    from glovita.explain.plotting import VolumeFigure, plot_volume

    case_id = run.case_ids[index]
    method = _figure_method(config, arrays)
    boxes = InstanceBoxes(arrays["box_start"], arrays["box_size"])
    full = tuple(run.image_shape(case_id, boxes.extent()))
    image = None
    if run.image_reader is not None and run.image_reader.exists(case_id) and config.use_images:
        image, scale = run.image_reader.downsampled(case_id, FIGURE_MAX_SIZE, channels=True)
        shape = tuple(image.shape[1:])
        image = image if image.shape[0] in (1, 3) else image[0]
    else:
        factor = min(1.0, math.sqrt(FIGURE_MAX_SIZE / max(int(np.prod(full)), 1)))
        shape = tuple(max(1, int(round(s * factor))) for s in full)
        scale = tuple(s / f for s, f in zip(shape, full))
    on_figure = boxes.scaled(scale)
    density = on_figure.density(arrays[f"relevance_{method}"], shape)
    mask = run.mask(case_id)
    if mask is not None:
        mask = resample_nearest(mask[0], shape)
    figure = VolumeFigure(
        case_id=case_id,
        title=_figure_title(row, method),
        relevance=density,
        image=image,
        target_mask=mask_region(mask, config.target_labels) if mask is not None else None,
        context_mask=mask_region(mask, config.context_labels) if mask is not None else None,
        axes_names=run.geometry.image_axes,
        signed=method in SIGNED_METHODS,
        value_name=method,
        unit="pixel",
    )
    plot_volume(figure, path)


def _tile_overrides(config: ExplainConfig) -> dict:
    """Tile-adapter attributes given on the command line (for bag files converted from other tools)."""
    return {key: getattr(config, key, None) for key in ("tile_encoder", "tile_encoder_weights", "tile_read_level", "tile_size",
                                                         "tile_mean", "tile_std", "tile_feature")}


def _case_input(run: _Run, inputs, case_id: str):
    """What the adapter encodes a case from: its own lazy source (slides) or the whole case array."""
    if hasattr(inputs, "case_source"):
        return inputs.case_source(run.image_reader, case_id)
    return run.image_reader.read_channels(case_id)


def _build_inputs(run: _Run, config: ExplainConfig, map_path, device: torch.device, need_tokens: bool):
    """The instance adapter of the bag file (one encoder for token and input relevance), or None with a message."""
    from glovita.explain.instance_input import build_instance_inputs, has_tokens

    if run.image_reader is None:
        print("  no token / input relevance: the case images are not found")
        return None
    if not hasattr(run.head, "explain_instances"):
        print(f"  no token / input relevance: head {type(run.head).__name__} has no LRP support (explain_instances)")
        return None
    try:
        inputs = build_instance_inputs(run.attrs, map_path, device, run.root, autocast_dtype(config.precision, device),
                                       config.token_batch_size, overrides=_tile_overrides(config))
    except Exception as error:  # an optional extra: report and go on with the instance relevances
        print(f"  no token / input relevance: {type(error).__name__}: {error}")
        return None
    if need_tokens and not has_tokens(inputs):
        what = type(getattr(inputs, "encoder", inputs)).__name__
        print(f"  no token relevance: {type(inputs).__name__} ({what}) features are not token means (e.g. a CLS token or tiles)")
    return inputs


def _adapter_check(run: _Run, inputs, case_id: str, arrays: dict, config: ExplainConfig, device: torch.device) -> dict:
    from glovita.explain.instance_input import adapter_rule_check

    features, coords = run.bag(run.case_ids.index(case_id))
    check = adapter_rule_check(inputs, case_id, _case_input(run, inputs, case_id), arrays["box_start"][0], coords[0], device,
                               autocast_dtype(config.precision, device), config.grad_checkpointing)
    ratio = check["ratio"]
    tolerance = RULE_CHECK_TOLERANCE * (5 if autocast_dtype(config.precision, device) is not None else 1)
    ok = math.isfinite(ratio) and abs(ratio - 1) <= tolerance
    print(f"  input relevance rule check (encoder constants zeroed): sum(relevance) / score = {ratio:.3f}"
          + ("" if ok else "  <- the rules do not cover this encoder"))
    if not ok:
        for warning in check["warnings"]:
            print(f"    {warning}")
    return {"input_rule_ratio": ratio, "input_rules_conservative": ok, "input_rule_warnings": check["warnings"]}


def explain_run(ckpt_path: Path, config: ExplainConfig, map_path) -> dict:
    config = config.model_copy(
        update={
            "methods": [m for m in (config.methods or METHODS) if m in METHODS],
            **{k: getattr(config, k) or v for k, v in MIL_DEFAULTS.items()},
        }
    )
    run = _Run(ckpt_path, config, map_path)
    run_dir = ckpt_path.parent.parent
    name = str(run_dir.relative_to(config.exp_dir)) if run_dir != config.exp_dir else run_dir.name
    out_dir = config.output_dir / name
    (out_dir / "relevance").mkdir(parents=True, exist_ok=True)
    print(f"\n{name}: {run.bags_file} ({len(run.case_ids)} bags)")
    draw = run.geometry is not None and run.geometry.ndim in (2, 3)
    if run.geometry is None:
        print("  no instance positions in the bag file: no figures and no mask metrics")
    elif not draw:
        print(f"  {run.geometry.ndim}D instance positions: figures are drawn for 2D and 3D images only")
    elif run.image_reader is None:
        print("  no images found: figures show the relevance without the image")
    if config.use_masks and run.mask_reader is None:
        print("  no masks found: region metrics are skipped")

    indices = [i for i, c in enumerate(run.case_ids) if config.case_ids is None or c in set(config.case_ids)]
    indices = indices[: config.max_cases] if config.max_cases else indices
    methods = config.methods
    rows, case_arrays = [], {}
    for index in tqdm(indices, desc="cases"):
        row, arrays = _explain_case(run, index, config)
        rows.append(row)
        case_arrays[index] = arrays
        np.savez_compressed(out_dir / "relevance" / f"{file_name(row['case_id'])}.npz", **arrays)

    explained_ids = {r["case_id"] for r in rows}
    if config.figure_cases and set(config.figure_cases) - explained_ids:
        print(f"  figure cases not among the explained cases (skipped): {', '.join(sorted(set(config.figure_cases) - explained_ids))}")
    figure_ids = set(config.figure_cases or figure_selection(rows, config.num_figures)) & explained_ids if draw else set()
    device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sub_ids = explained_ids if config.token_cases == "all" else figure_ids
    from glovita.explain.instance_input import has_tokens

    token_ids = set(sub_ids) if config.token_relevance and draw else set()
    input_ids = set(sub_ids) if config.input_relevance and draw else set()
    inputs = _build_inputs(run, config, map_path, device, bool(token_ids)) if token_ids or input_ids else None
    if inputs is None:
        token_ids, input_ids = set(), set()
    elif not has_tokens(inputs):
        token_ids = set()

    by_id = {r["case_id"]: (i, r) for i, r in zip(indices, rows)}
    checks: dict = {}
    report: dict = {}
    with efficient_attention():
        for case_id in tqdm(sorted(figure_ids | token_ids | input_ids), desc="tokens, input relevance and figures"):
            index, row = by_id[case_id]
            arrays = case_arrays[index]
            has_image = run.image_reader is not None and run.image_reader.exists(case_id)
            token_data = _token_pass(run, index, config, row, arrays, inputs) if case_id in token_ids and has_image else None
            input_data = None
            if case_id in input_ids and has_image:
                if not checks:
                    checks = _adapter_check(run, inputs, case_id, arrays, config, device)
                input_data = _input_pass(run, index, config, row, arrays, inputs, device, report)
            if token_data is not None or input_data is not None:
                np.savez_compressed(out_dir / "relevance" / f"{file_name(case_id)}.npz", **arrays)
            if case_id in figure_ids:
                path = out_dir / "figures" / f"{file_name(case_id)}.png"
                if run.geometry.ndim == 3:
                    _figure(run, index, config, row, arrays, path, token_data)
                else:
                    _figure_2d(run, index, config, row, arrays, path)
                if input_data is not None and run.geometry.ndim == 3:
                    _input_figure(run, config, row, input_data, out_dir / "figures" / f"{file_name(case_id)}_input.png")
                elif input_data is not None:
                    _input_figure_2d(run, config, row, input_data, out_dir / "figures" / f"{file_name(case_id)}_input.png")

    summary = summaries(rows, config.group_by)
    summary["checks"] = checks
    write_run_outputs(out_dir, rows, summary)
    print_summary(name, summary, methods)
    return summary
