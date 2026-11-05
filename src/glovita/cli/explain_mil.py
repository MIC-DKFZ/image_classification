"""Explain the predictions of trained MIL runs (CLAM, bag_pool) on their bags of precomputed features.

For every case of the chosen split: signed instance relevances (xMIL-LRP and other methods, see
glovita.explain.relevance), their faithfulness (instance dropping, needs no labels or masks), and
figures on the case image. If segmentation masks exist next to the images, the relevances are also
compared with a target region (e.g. a lesion) and a context region (e.g. the organ). Optionally the
relevance of the most relevant 3D patches is split over the encoder's output tokens, which gives a
finer resolution at the encoder's training patch size.

    output_dir/<run>/per_case.csv            one row per case: prediction, score, metrics per method
    output_dir/<run>/summary.json            means over all cases, correct cases, labels and groups
    output_dir/<run>/relevance/<case>.npz    per-instance relevances and boxes (+ token relevances)
    output_dir/<run>/figures/<case>.png
    output_dir/summary.json                  the summaries of all runs
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import torch
from pydantic import BaseModel, Field
from tqdm import tqdm

from glovita.configs.cli import parse_cli
from glovita.explain.geometry import BagGeometry, InstanceBoxes, bag_attr
from glovita.explain.metrics import region_metrics, summarize
from glovita.explain.readers import build_reader
from glovita.explain.relevance import METHODS, SIGNED_METHODS, explain_bag, faithfulness, target_vector, token_relevance
from glovita.explain.tokens import token_box_starts

Method = Literal["lrp", "single", "ig", "attention", "instance"]


class ExplainMilConfig(BaseModel):
    """Instance-level explanations of trained MIL runs on precomputed bags."""

    exp_dir: Path = Field(description="Run directory, or any parent of run directories; checkpoints are searched recursively.")
    output_dir: Path = Field(description="Directory for the per-case tables, relevances, figures and summaries.")
    checkpoint: Literal["last", "best"] = Field(default="last", description="Which checkpoint to explain: last.pt or best.pt.")
    fold: str | None = Field(default=None, description="Only explain run directories with this fold name.")
    split: Literal["train", "val", "test"] = Field(default="val", description="Bag file of each run's config to explain.")
    bags_file: Path | None = Field(default=None, description="Explain this bag file instead of the split file of each run.")
    case_ids: list[str] | None = Field(default=None, description="Only explain these cases.")
    max_cases: int | None = Field(default=None, ge=1, description="Only explain the first n cases (for quick tests).")
    path_map: list[str] = Field(
        default_factory=list,
        description="Path prefix replacements OLD=NEW for paths stored in run configs and bag files (e.g. cluster -> local mount).",
    )

    methods: list[Method] = Field(default_factory=lambda: list(METHODS), description="Explanation methods (unsupported ones are skipped).")
    target_class: int | None = Field(
        default=None, description="Class to explain. None: class 1 for binary tasks (evidence for/against it), else the predicted class."
    )
    contrast: Literal["rest", "none"] = Field(
        default="rest", description="Explain the class logit minus the mean of the other logits (rest) or the class logit alone (none)."
    )
    ig_steps: int = Field(default=64, ge=1, description="Integration steps of integrated gradients.")
    faithfulness: bool = Field(default=True, description="Measure faithfulness for the predicted class by instance dropping (MoRF/LeRF, SRG).")
    faithfulness_steps: int = Field(default=20, ge=2, description="Number of drop fractions per curve.")

    data_root_dir: Path | None = Field(default=None, description="Root with the images and masks. None: the data_root_dir stored in the bag file.")
    images_dir: str | None = Field(default=None, description="Image folder inside the root. None: the bag file's images_dir, else 'images'.")
    image_format: Literal["auto", "blosc2"] = Field(default="auto", description="Image and mask file format (see glovita.explain.readers).")
    use_images: bool = Field(default=True, description="Draw the relevance on the case images (if found).")
    masks_dir: str = Field(default="masks", description="Mask folder inside the root (label maps on the image grid). Missing masks are fine.")
    use_masks: bool = Field(default=True, description="Compare the relevances with the masks (if found).")
    target_labels: list[int] = Field(default_factory=lambda: [1], description="Mask labels of the target region (e.g. the lesion).")
    context_labels: list[int] = Field(default_factory=list, description="Mask labels of a context region (e.g. the organ); empty = none.")
    case_table: Path | None = Field(default=None, description="CSV with a case_id column for group summaries. None: <root>/cases.csv if it exists.")
    group_by: list[str] = Field(default_factory=list, description="case_table columns to summarise by (e.g. scanner).")

    num_figures: int = Field(default=12, ge=0, description="Figures for the most confident cases of every label/prediction combination.")
    figure_cases: list[str] | None = Field(default=None, description="Draw figures for exactly these cases instead.")
    figure_method: Method = Field(default="lrp", description="Relevance drawn in the figures.")
    first_axis_up: bool = Field(default=True, description="Draw the first image axis upwards in views that contain it (z = superior in LPS).")

    token_relevance: bool = Field(default=False, description="Split the relevance of the top instances over the encoder tokens (3D patch bags, needs a GPU).")
    token_cases: Literal["figures", "all"] = Field(default="figures", description="Cases that get token relevances.")
    token_top_k: int | None = Field(
        default=None,
        ge=1,
        description="Split only the k most positive and k most negative instances into tokens. None: all instances, so every part of the figure has token resolution.",
    )
    token_batch_size: int = Field(default=2, ge=1, description="Patches per encoder forward pass.")
    device: str | None = Field(default=None, description="Device for the token encoder. None: cuda if available.")


def _path_mapper(pairs: list[str]):
    mapping = [tuple(p.split("=", 1)) for p in pairs]

    def map_path(path) -> Path:
        text = str(path)
        for old, new in mapping:
            if text.startswith(old):
                return Path(new + text[len(old):])
        return Path(text)

    return map_path


def _read_case_table(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def _figure_selection(rows: list[dict], n: int) -> list[str]:
    """Most confident cases of every (label, prediction) cell, taken round-robin."""
    cells: dict[tuple, list[dict]] = {}
    for row in rows:
        cells.setdefault((row["label"], row["prediction"]), []).append(row)
    queues = [sorted(c, key=lambda r: -r["prob_predicted"]) for _, c in sorted(cells.items())]
    selected: list[str] = []
    while len(selected) < n and any(queues):
        for queue in queues:
            if queue and len(selected) < n:
                selected.append(queue.pop(0)["case_id"])
    return selected


class _Run:
    """One trained run with its head, bag file and image/mask access."""

    def __init__(self, ckpt_path: Path, config: ExplainMilConfig, map_path):
        from glovita.cli.infer import _load_model, _load_run_config

        self.run_config = _load_run_config(ckpt_path)
        data = self.run_config.data
        if data.dataset != "precomputed_features":
            raise ValueError(f"{ckpt_path}: explain_mil needs runs trained on precomputed_features bags, not {data.dataset!r}.")
        state = torch.load(ckpt_path, map_location="cpu", mmap=True)
        self.head = _load_model(ckpt_path, state).head.eval()
        self.num_classes = int(data.num_classes)

        bags_file = config.bags_file or getattr(data, f"{config.split}_features_file")
        if bags_file is None:
            raise ValueError(f"{ckpt_path}: the run config has no {config.split} file; pass --bags_file.")
        self.bags_file = map_path(bags_file)
        self.standardize = None
        if getattr(data, "standardize_features", False):  # recomputed from the training file, as the training run did
            from glovita.datasets.precomputed_features import PrecomputedFeaturesDataset

            mean, std = PrecomputedFeaturesDataset(map_path(data.train_features_file)).compute_feature_stats()
            self.standardize = (torch.from_numpy(mean), torch.from_numpy(std))

        with h5py.File(self.bags_file, "r") as f:
            self.attrs = dict(f.attrs)
            self.labels = f["labels"][:].astype(np.int64)
            self.bag_ptr = f["bag_ptr"][:] if "bag_ptr" in f else None
            if self.bag_ptr is None:
                raise ValueError(f"{self.bags_file}: explain_mil needs variable-size bags (bag_ptr).")
            self.case_ids = [c.decode() if isinstance(c, bytes) else str(c) for c in f["case_ids"][:]] if "case_ids" in f else [
                str(i) for i in range(len(self.labels))
            ]
            self.has_coords = "coords" in f
        self.geometry = BagGeometry.from_attrs(self.attrs) if self.has_coords else None

        root = config.data_root_dir or (map_path(bag_attr(self.attrs, "data_root_dir")) if "data_root_dir" in self.attrs else None)
        images_dir = config.images_dir or bag_attr(self.attrs, "images_dir") or "images"
        self.root = root
        self.image_reader = build_reader(root / images_dir, config.image_format) if root is not None and config.use_images else None
        self.mask_reader = build_reader(root / config.masks_dir, config.image_format) if root is not None and config.use_masks else None
        self.case_table = _read_case_table(config.case_table or (root / "cases.csv" if root is not None else None))

    def bag(self, index: int) -> tuple[torch.Tensor, np.ndarray | None]:
        start, stop = int(self.bag_ptr[index]), int(self.bag_ptr[index + 1])
        with h5py.File(self.bags_file, "r") as f:
            features = torch.from_numpy(f["features"][start:stop].astype(np.float32))
            coords = f["coords"][start:stop] if self.has_coords else None
        if self.standardize is not None:
            features = (features - self.standardize[0]) / self.standardize[1]
        return features, coords

    def target(self, prediction: int, config: ExplainMilConfig) -> tuple[int, torch.Tensor]:
        if config.target_class is not None:
            target_class = config.target_class
        else:
            target_class = 1 if self.num_classes == 2 else prediction
        return target_class, target_vector(self.num_classes, target_class, config.contrast)

    def image_shape(self, case_id: str, boxes_extent=None) -> tuple[int, ...] | None:
        for reader in (self.image_reader, self.mask_reader):
            if reader is not None and reader.exists(case_id):
                return reader.shape(case_id)
        return boxes_extent


def _explain_case(run: _Run, index: int, config: ExplainMilConfig) -> tuple[dict, dict]:
    """Relevances and metrics of one case; returns the table row and the arrays to save."""
    case_id = run.case_ids[index]
    features, coords = run.bag(index)
    with torch.no_grad():
        logits = run.head(features).reshape(-1)
    probs = logits.softmax(dim=0)
    prediction = int(probs.argmax())
    target_class, target = run.target(prediction, config)
    relevances, info = explain_bag(run.head, features, target, tuple(config.methods), config.ig_steps)

    row = {
        "case_id": case_id,
        "label": int(run.labels[index]),
        "prediction": prediction,
        "correct": int(prediction == run.labels[index]),
        "prob_predicted": float(probs[prediction]),
        "target_class": target_class,
        "prob_target": float(probs[target_class]),
        "score": info["score"],
        "num_instances": len(features),
    }
    if "lrp" in relevances:
        row["lrp_bias"] = info["bias"]
        row["lrp_conservation_error"] = abs(float(relevances["lrp"].sum()) + info["bias"] - info["score"])
    for column in config.group_by:
        row[column] = run.case_table.get(case_id, {}).get(column, "")
    if config.faithfulness and len(features) > 1:
        # measured for the predicted class: for two classes with contrast "rest" that is the explained score or its negative
        flip = run.num_classes == 2 and config.contrast == "rest" and prediction != target_class
        results = faithfulness(run.head, features, target, relevances, config.faithfulness_steps, seed=index, sign=-1.0 if flip else 1.0)
        for method, values in results.items():
            row.update({f"{method}_{k}": v for k, v in values.items()})

    arrays = {"target": target.numpy(), **{f"relevance_{m}": v for m, v in relevances.items()}}
    if coords is not None and run.geometry is not None:
        shape = run.image_shape(case_id)
        boxes = run.geometry.boxes(coords, shape)
        arrays.update(coords=coords, box_start=boxes.start, box_size=boxes.size)
        mask = run.mask_reader.read(case_id) if run.mask_reader is not None and run.mask_reader.exists(case_id) else None
        if mask is not None:
            for name, labels in (("target", config.target_labels), ("context", config.context_labels)):
                region = np.isin(mask, labels) if labels else None
                if region is None or not region.any():
                    continue
                inside = boxes.count_inside(region) > 0
                for method, values in relevances.items():
                    row.update(region_metrics(values, inside, method in SIGNED_METHODS, f"{method}_{name}_"))
    return row, arrays


def _token_pass(run: _Run, index: int, config: ExplainMilConfig, row: dict, arrays: dict, tokens) -> tuple[InstanceBoxes, np.ndarray]:
    """Split the LRP relevance of the top instances of one case over their encoder tokens (adds to row/arrays).

    Returns the token boxes and relevances for the figure.
    """
    case_id = run.case_ids[index]
    features, _ = run.bag(index)
    _, target = run.target(row["prediction"], config)
    explained = run.head.explain_instances(features, target)
    lrp = explained["lrp"].numpy()
    if config.token_top_k is None:
        chosen = np.arange(len(lrp))
    else:
        order = np.argsort(-lrp)
        chosen = list(order[: config.token_top_k])
        chosen += [i for i in order[::-1][: config.token_top_k] if lrp[i] < 0 and i not in chosen]
        chosen = np.array(chosen)

    volume = run.image_reader.read(case_id)
    grids = tokens(volume, arrays["box_start"][chosen])  # (k, D, *grid)
    grid = tuple(grids.shape[2:])
    token_size = np.array(tokens.token_size(grid))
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
    row["token_assigned_fraction_median"] = float(np.nanmedian(assigned))
    row["token_feature_cosine_min"] = min(cosines)

    if run.mask_reader is not None and run.mask_reader.exists(case_id):
        mask = run.mask_reader.read(case_id)
        for name, labels in (("target", config.target_labels), ("context", config.context_labels)):
            region = np.isin(mask, labels) if labels else None
            if region is not None and region.any():
                row.update(region_metrics(token_values, token_boxes.count_inside(region) > 0, True, f"token_{name}_"))
    return token_boxes, token_values


def _figure(run: _Run, index: int, config: ExplainMilConfig, row: dict, arrays: dict, path: Path, token_data=None) -> None:
    from glovita.explain.plotting import CaseFigure, plot_case

    case_id = run.case_ids[index]
    method = config.figure_method if f"relevance_{config.figure_method}" in arrays else next(
        m for m in config.methods if f"relevance_{m}" in arrays
    )
    boxes = InstanceBoxes(arrays["box_start"], arrays["box_size"])
    shape = run.image_shape(case_id, boxes.extent())
    mask = run.mask_reader.read(case_id) if run.mask_reader is not None and run.mask_reader.exists(case_id) else None
    use_tokens = token_data is not None and method == "lrp"
    figure = CaseFigure(
        case_id=case_id,
        title=(
            f"{case_id}  label {row['label']}  predicted {row['prediction']} (p = {row['prob_predicted']:.2f})  "
            f"{method} for class {row['target_class']}: score {row['score']:.2f}"
        ),
        shape=tuple(shape),
        boxes=boxes,
        relevance=arrays[f"relevance_{method}"],
        axes_names=run.geometry.image_axes,
        stack_axis=run.geometry.stack_axis,
        image_reader=run.image_reader if run.image_reader is not None and run.image_reader.exists(case_id) else None,
        target_mask=np.isin(mask, config.target_labels) if mask is not None and config.target_labels else None,
        context_mask=np.isin(mask, config.context_labels) if mask is not None and config.context_labels else None,
        token_boxes=token_data[0] if use_tokens else None,
        token_relevance=token_data[1] if use_tokens else None,
        token_instances=arrays.get("token_instances") if use_tokens else None,
        first_axis_up=config.first_axis_up,
    )
    plot_case(figure, path)


def _summaries(rows: list[dict], group_by: list[str]) -> dict:
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and k not in ("label", "prediction", "target_class")})
    summary = {"all": summarize(rows, keys), "correct": summarize([r for r in rows if r["correct"]], keys)}
    for label in sorted({r["label"] for r in rows}):
        summary[f"label={label}"] = summarize([r for r in rows if r["label"] == label], keys)
    for column in group_by:
        for value in sorted({str(r[column]) for r in rows}):
            summary[f"{column}={value}"] = summarize([r for r in rows if str(r[column]) == value], keys)
    return summary


def _print_summary(name: str, summary: dict, methods: list[str]) -> None:
    def mean(group: str, key: str) -> str:
        value = summary.get(group, {}).get(key, {}).get("mean")
        return f"{value:8.3f}" if value is not None else f"{'-':>8s}"

    print(f"\n{name}: faithfulness on correct cases, region agreement on cases with a target region")
    print(f"{'method':10s} {'SRG':>8s} {'tgt chance':>10s} {'tgt share':>9s} {'tgt AUROC':>9s} {'tgt top1':>8s}")
    for method in [*methods, "random"]:
        print(
            f"{method:10s} {mean('correct', f'{method}_srg')} {mean('all', f'{method}_target_chance'):>10s} "
            f"{mean('all', f'{method}_target_share'):>9s} {mean('all', f'{method}_target_auroc'):>9s} {mean('all', f'{method}_target_top1')}"
        )
    if "token_target_share" in summary.get("all", {}):
        print(
            f"{'tokens':10s} {'':8s} {mean('all', 'token_target_chance'):>10s} {mean('all', 'token_target_share'):>9s} "
            f"{mean('all', 'token_target_auroc'):>9s} {mean('all', 'token_target_top1')}"
        )


def explain_run(ckpt_path: Path, config: ExplainMilConfig, map_path) -> dict:
    run = _Run(ckpt_path, config, map_path)
    run_dir = ckpt_path.parent.parent
    name = str(run_dir.relative_to(config.exp_dir)) if run_dir != config.exp_dir else run_dir.name
    out_dir = config.output_dir / name
    (out_dir / "relevance").mkdir(parents=True, exist_ok=True)
    print(f"\n{name}: {run.bags_file} ({len(run.case_ids)} bags)")
    if run.geometry is None:
        print("  no instance positions in the bag file: no figures and no mask metrics")
    elif run.image_reader is None:
        print("  no images found: figures show the relevance without the image")
    if config.use_masks and run.mask_reader is None:
        print("  no masks found: region metrics are skipped")

    indices = [i for i, c in enumerate(run.case_ids) if config.case_ids is None or c in set(config.case_ids)]
    indices = indices[: config.max_cases] if config.max_cases else indices
    methods = [m for m in config.methods if m in METHODS]
    rows, case_arrays = [], {}
    for index in tqdm(indices, desc="cases"):
        row, arrays = _explain_case(run, index, config)
        rows.append(row)
        case_arrays[index] = arrays
        np.savez_compressed(out_dir / "relevance" / f"{row['case_id']}.npz", **arrays)

    draw = run.geometry is not None and run.geometry.ndim == 3
    figure_ids = set(config.figure_cases or _figure_selection(rows, config.num_figures)) if draw else set()
    token_ids = set()
    if config.token_relevance and draw:
        token_ids = {r["case_id"] for r in rows} if config.token_cases == "all" else figure_ids
    tokens = None
    if token_ids:
        from glovita.explain.tokens import VolumePatchTokens

        device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            if run.image_reader is None or not hasattr(run.head, "explain_instances"):
                raise ValueError("token relevance needs the case images and a head with LRP support (clam, bag_pool)")
            tokens = VolumePatchTokens.from_attrs(run.attrs, map_path, device, config.token_batch_size)
        except ValueError as error:
            print(f"  no token relevance: {error}")
            token_ids = set()

    by_id = {r["case_id"]: (i, r) for i, r in zip(indices, rows)}
    for case_id in tqdm(sorted(figure_ids | token_ids), desc="tokens and figures"):
        if case_id not in by_id:
            continue
        index, row = by_id[case_id]
        arrays = case_arrays[index]
        with_tokens = case_id in token_ids and run.image_reader.exists(case_id)
        token_data = _token_pass(run, index, config, row, arrays, tokens) if with_tokens else None
        if token_data is not None:
            np.savez_compressed(out_dir / "relevance" / f"{case_id}.npz", **arrays)
        if case_id in figure_ids:
            _figure(run, index, config, row, arrays, out_dir / "figures" / f"{case_id}.png", token_data)

    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (out_dir / "per_case.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = _summaries(rows, config.group_by)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    _print_summary(name, summary, methods)
    return summary


def main(config: ExplainMilConfig | None = None) -> None:
    from glovita.cli.infer import _collect_checkpoints

    if config is None:
        config = parse_cli(ExplainMilConfig)
    map_path = _path_mapper(config.path_map)
    summaries = {}
    for ckpt_path in _collect_checkpoints(config.exp_dir, config.fold, config.checkpoint):
        run_dir = ckpt_path.parent.parent
        summaries[str(run_dir)] = explain_run(ckpt_path, config, map_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "summary.json").write_text(json.dumps(summaries, indent=1))


if __name__ == "__main__":
    main()
