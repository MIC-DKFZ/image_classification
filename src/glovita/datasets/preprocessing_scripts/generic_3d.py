#!/usr/bin/env python3
"""
Generic 3D preprocessing: NIfTI / any SimpleITK-readable volumes -> the generic_3d_dataset format.

Input is a case table, one row per case (a pandas DataFrame from a dataset adapter, or a CSV for the CLI):

    case_id       unique id, also the output file name
    image_path    the image; several channels as a list (CSV: paths separated by ";")
    mask_path     optional segmentation (empty / missing: no mask for this case)
    <label>       the classification target (--label_column); an int class index or a multi-hot list
    <group>       optional grouping for the splits (--group_column, e.g. the patient id)
    ...           any further columns can be copied into cases.csv (--case_columns)

Output, one dataset per target spacing (out_dir/<name_prefix>_<spacing name>/):

    images/<case>.b2nd   float32 (C, z, y, x), oriented (--orientation), normalised per channel
    masks/<case>.b2nd    uint8 (1, z, y, x), on the image grid (cases with a mask only)
    dataset.json, labels.json, splits.json, cases.csv

Steps per case (nnssl / nnFoundation style):
    1. read the image channels and the mask; a mask on another grid is resampled onto the image grid (nearest)
    2. reorient to --orientation (e.g. LPS; nnssl ignores direction cosines, so mixed orientations must be unified)
    3. intensity normalisation per channel before resampling: "ct" clips below --clip_min and z-scores,
       "zscore" z-scores, "none" keeps the values
    4. nnU-Net resampling (nnunetv2 resample_data_or_seg_to_shape) to every target spacing: '1mm',
       'median' (per-axis median of the oriented spacings of all cases in the table) or explicit 'ZxYxX'

Splits: a fixed stratified (by label) and grouped (by --group_column) test set of --test_frac, then
--n_folds stratified group folds of the rest; every fold carries the same test list (--n_folds 0: no splits).

Cases are scheduled against a memory budget estimated from the image headers (--mem_budget_gb, --min_free_gb)
and all workers are killed if free memory drops below --abort_free_gb, so the machine is not run out of memory.
Outputs are written atomically and finished cases (per the jsonl log) are skipped, so runs can be resumed.
`--metadata_only` rewrites dataset.json / labels.json / splits.json / cases.csv from the log without processing.

Dataset adapters (e.g. panorama.py) build the case table and pass dataset-specific dataset.json entries.

Derive stage (`derive resize|roi_crop`): fixed-size datasets from a preprocessed dataset.
    resize    whole volume resized to fit --target_shape keeping its aspect ratio (in voxels), then centre-padded
              (images: area interpolation when shrinking, trilinear when enlarging; masks: nearest); the
              spacing then differs per case (case metadata, cases.csv, `median_spacing` in dataset.json)
    roi_crop  --target_shape crop centred on the bounding box of the mask labels --roi_labels, padded where it
              leaves the volume; no resampling. Optional QC of how much of --lesion_label the crop contains.
    Images are padded with their per-channel minimum, masks with 0. labels.json / splits.json are copied,
    restricted to the cases with an output; --case_columns of the source cases.csv are carried over.

Usage (`glovita_preprocess <script>` runs a script of this folder by name; `python generic_3d.py ...` works too):
    glovita_preprocess generic_3d preprocess --cases cases.csv --out_dir OUT --name_prefix MyData --spacings 1mm median \
        --intensity ct --clip_min -1024 --label_column label --group_column patient_id
    glovita_preprocess generic_3d derive roi_crop --src OUT/MyData_1mm --dst OUT/MyData_1mm_roi192 --roi_labels 1 2
    glovita_preprocess generic_3d derive resize --src OUT/MyData_1mm --dst OUT/MyData_1mm_downsampled192
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Optional

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd

GiB = 1024**3
INTENSITY_MODES = ("ct", "zscore", "none")


@dataclass
class Preprocess3dConfig:
    out_dir: Path
    name_prefix: str
    spacings: list = field(default_factory=lambda: ["1mm"])
    orientation: Optional[str] = "LPS"          # None: keep the stored orientation
    intensity: list = field(default_factory=lambda: ["zscore"])  # one mode, or one per channel
    clip_min: Optional[float] = None            # "ct": values below are clipped before the z-score
    image_order: int = 3
    image_order_z: int = 0
    mask_order: int = 1
    mask_order_z: int = 0
    max_mask_label: Optional[int] = None        # larger mask values raise (catches wrong label files)
    mask_labels: Optional[dict] = None          # name -> value, recorded in dataset.json
    label_column: str = "label"
    group_column: Optional[str] = None
    n_folds: int = 5
    test_frac: float = 0.2
    seed: int = 42
    case_columns: list = field(default_factory=list)  # case-table columns copied into cases.csv
    num_classes: Optional[int] = None           # default: from the labels
    subtask: Optional[str] = None               # default: multilabel for list labels, else multiclass
    class_names: Optional[list] = None
    blosc2_patch_size: tuple = (192, 192, 192)  # chunking tuned for patches of this size
    num_workers: int = 4
    mem_budget_gb: float = 20.0
    min_free_gb: float = 8.0
    abort_free_gb: float = 3.0
    case_ids: Optional[list] = None             # only process these (targets and splits still use all cases)
    metadata_only: bool = False
    # (base dataset.json, name, target spacing, labels) -> dataset.json; adapters add / reorder entries
    dataset_json_fn: Optional[Callable] = None


# ---------------------------------------------------------------------------
# geometry


def image_paths(row) -> list[str]:
    paths = row["image_path"]
    if isinstance(paths, str):
        paths = paths.split(";")
    return [str(p) for p in paths]


def mask_path(row) -> Optional[str]:
    path = row.get("mask_path") if hasattr(row, "get") else None
    if path is None or (isinstance(path, float) and np.isnan(path)) or str(path) == "":
        return None
    return str(path)


def read_header(path: str):
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.ReadImageInformation()
    return reader


def oriented_spacing_and_shape(path: str, orientation: Optional[str]):
    """(z, y, x) spacing and shape after reorientation to `orientation`, read from the header only."""
    import SimpleITK as sitk

    reader = read_header(path)
    axes = [0, 1, 2]
    if orientation is not None:
        img = sitk.Image([1, 1, 1], sitk.sitkUInt8)
        img.SetSpacing(reader.GetSpacing())
        img.SetDirection(reader.GetDirection())
        # permutation implied by the reorientation, resolved on a dummy image
        perm = sitk.DICOMOrientImageFilter()
        perm.SetDesiredCoordinateOrientation(orientation)
        perm.Execute(img)
        axes = list(perm.GetPermuteOrder())
    spacing_xyz = np.array(reader.GetSpacing())[axes]
    shape_xyz = np.array(reader.GetSize())[axes]
    return spacing_xyz[::-1].astype(float), shape_xyz[::-1].astype(int)


def resolve_target_spacings(names, cases: pd.DataFrame):
    """'1mm' -> isotropic 1 mm, 'median' -> per-axis median of the oriented (z, y, x) spacings of all cases,
    'ZxYxX' -> explicit (e.g. 1.5x0.75x0.75)."""
    targets = {}
    for name in names:
        if name == "1mm":
            targets["1mm"] = [1.0, 1.0, 1.0]
        elif name == "median":
            spacings = np.stack(cases["orig_spacing_zyx"].to_list())
            targets["median"] = [round(float(s), 4) for s in np.median(spacings, axis=0)]
        else:
            targets[name] = [float(s) for s in name.split("x")]
    return targets


def new_shape(shape_zyx, spacing_zyx, target_zyx):
    return np.array([int(round(i / j * k)) for i, j, k in zip(spacing_zyx, target_zyx, shape_zyx)])


def estimate_memory_bytes(n_in: int, n_out: int) -> int:
    """
    Rough peak RSS of one worker (per image channel). nnU-Net's resampling converts to float64 (8 B/voxel in),
    separate-z builds int64 + float64 coordinate grids (~50-70 B/voxel out), full 3D order-3 zoom holds input +
    spline coefficients. Calibrated against measured peak RSS on CT (logged per case); errs on the high side.
    """
    return int(20 * n_in + 60 * n_out + 0.8 * GiB)


# ---------------------------------------------------------------------------
# per-case worker


def _save_b2nd(array: np.ndarray, path: Path, metadata: dict, patch_size):
    from glovita.datasets.blosc2io import Blosc2IO

    blocks, chunks = Blosc2IO.comp_blosc2_params(array.shape, patch_size, bytes_per_pixel=array.itemsize)
    tmp = path.with_name(path.stem + ".tmp.b2nd")
    if tmp.exists():
        tmp.unlink()
    Blosc2IO.save(array, str(tmp), chunks=chunks, blocks=blocks, metadata=metadata)
    os.replace(tmp, path)


def _same_grid(a, b) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-3)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-2)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-3)
    )


def _modes(cfg: Preprocess3dConfig, n_channels: int) -> list[str]:
    modes = list(cfg.intensity)
    if len(modes) == 1:
        modes = modes * n_channels
    if len(modes) != n_channels:
        raise ValueError(f"{len(modes)} intensity modes for {n_channels} image channels")
    return modes


def process_case(case: dict, targets: dict, out_dirs: dict, cfg: Preprocess3dConfig) -> dict:
    import SimpleITK as sitk
    from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape

    t0 = time.time()
    case_id = case["case_id"]
    channels = [sitk.ReadImage(p) for p in image_paths(case)]
    reference = channels[0]
    for i, channel in enumerate(channels[1:], 1):  # all channels on the grid of the first one
        if not _same_grid(reference, channel):
            channels[i] = sitk.Resample(channel, reference, sitk.Transform(), sitk.sitkBSpline, 0.0, channel.GetPixelID())
    seg_file = mask_path(case)
    seg = sitk.ReadImage(seg_file) if seg_file is not None else None

    # image and mask must share a grid; otherwise bring the mask onto the image grid
    same_grid = seg is None or _same_grid(reference, seg)
    if not same_grid:
        seg = sitk.Resample(seg, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, seg.GetPixelID())

    orig_direction = [round(d, 4) for d in reference.GetDirection()]
    if cfg.orientation is not None:
        channels = [sitk.DICOMOrient(c, cfg.orientation) for c in channels]
        seg = sitk.DICOMOrient(seg, cfg.orientation) if seg is not None else None
    spacing_zyx = list(channels[0].GetSpacing())[::-1]

    data = np.stack([sitk.GetArrayFromImage(c).astype(np.float32) for c in channels])  # (C, z, y, x)
    del channels, reference
    mask = mask_values = None
    if seg is not None:
        mask = np.rint(sitk.GetArrayFromImage(seg)).astype(np.uint8)[None]
        del seg
        mask_values = sorted(int(v) for v in np.unique(mask))
        if cfg.max_mask_label is not None and mask_values[-1] > cfg.max_mask_label:
            raise ValueError(f"{case_id}: unexpected mask values {mask_values}")

    # normalise before resampling (nnssl), per channel
    means, stds = [], []
    for c, mode in enumerate(_modes(cfg, len(data))):
        channel = data[c:c + 1]
        if mode == "none":
            means.append(None)
            stds.append(None)
            continue
        if mode == "ct" and cfg.clip_min is not None:
            np.maximum(channel, cfg.clip_min, out=channel)
        mean, std = float(channel.mean(dtype=np.float64)), float(channel.std(dtype=np.float64))
        channel -= mean
        channel /= max(std, 1e-8)
        means.append(mean)
        stds.append(std)

    shapes_out = {}
    for name, target in targets.items():
        shape_out = new_shape(data.shape[1:], spacing_zyx, target)
        out_img = resample_data_or_seg_to_shape(
            data, shape_out, spacing_zyx, target, is_seg=False, order=cfg.image_order, order_z=cfg.image_order_z,
            force_separate_z=None,
        )
        meta = {"case_id": case_id, "spacing": [float(s) for s in target], "orig_spacing": spacing_zyx}
        _save_b2nd(out_img.astype(np.float32, copy=False), out_dirs[name] / "images" / f"{case_id}.b2nd", meta,
                   cfg.blosc2_patch_size)
        del out_img
        if mask is not None:
            out_seg = resample_data_or_seg_to_shape(
                mask, shape_out, spacing_zyx, target, is_seg=True, order=cfg.mask_order, order_z=cfg.mask_order_z,
                force_separate_z=None,
            )
            _save_b2nd(out_seg.astype(np.uint8, copy=False), out_dirs[name] / "masks" / f"{case_id}.b2nd", meta,
                       cfg.blosc2_patch_size)
            del out_seg
        shapes_out[name] = [int(s) for s in shape_out]

    single = len(means) == 1
    return {
        "case_id": case_id,
        "orig_direction": orig_direction,
        "mask_regridded": not same_grid,
        "mask_values": mask_values,
        "zscore_mean": means[0] if single else means,
        "zscore_std": stds[0] if single else stds,
        "shapes_zyx": shapes_out,
        "seconds": round(time.time() - t0, 1),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
    }


def _worker_init():
    os.nice(19)
    try:  # idle IO priority so other work on the machine keeps its disk / file-system throughput
        import psutil

        psutil.Process().ionice(psutil.IOPRIO_CLASS_IDLE)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# splits / metadata


def _label_value(value):
    if isinstance(value, str) and value.strip().startswith("["):
        value = json.loads(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [int(v) for v in value]
    return int(value)


def make_splits(cases: pd.DataFrame, cfg: Preprocess3dConfig) -> list:
    """Fixed stratified group test set, then n_folds stratified group folds of the rest (seeds seed, seed + 1)."""
    from sklearn.model_selection import StratifiedGroupKFold

    ids = cases["case_id"].to_numpy()
    labels = [_label_value(v) for v in cases[cfg.label_column]]
    # multilabel: stratify by the label combination
    y = np.array([json.dumps(v) if isinstance(v, list) else v for v in labels])
    groups = cases[cfg.group_column].to_numpy() if cfg.group_column else ids

    n_test_splits = max(2, int(round(1 / cfg.test_frac)))
    sgkf = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=cfg.seed)
    trainval_idx, test_idx = next(sgkf.split(ids, y, groups))
    test_ids = sorted(ids[test_idx].tolist())

    folds = []
    sgkf = StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed + 1)
    for train_idx, val_idx in sgkf.split(ids[trainval_idx], y[trainval_idx], groups[trainval_idx]):
        folds.append(
            {
                "train": sorted(ids[trainval_idx][train_idx].tolist()),
                "val": sorted(ids[trainval_idx][val_idx].tolist()),
                "test": test_ids,
            }
        )
    return folds


def normalization_description(cfg: Preprocess3dConfig, n_channels: int) -> str:
    modes = _modes(cfg, n_channels)
    scope = "per-image" if n_channels == 1 else "per-channel"
    texts = []
    for mode in dict.fromkeys(modes):
        if mode == "ct":
            clip = f" after clipping < {cfg.clip_min} HU" if cfg.clip_min is not None else ""
            texts.append(f"{scope} z-score{clip}, computed before resampling")
        elif mode == "zscore":
            texts.append(f"{scope} z-score, computed before resampling")
        else:
            texts.append("none")
    return texts[0] if len(texts) == 1 else "; ".join(f"channel(s) {[i for i, m in enumerate(modes) if m == mode]}: {t}"
                                                      for mode, t in zip(dict.fromkeys(modes), texts))


def base_dataset_json(cfg: Preprocess3dConfig, name: str, target, labels: dict, n_channels: int) -> dict:
    values = list(labels.values())
    multilabel = bool(values) and isinstance(values[0], list)
    subtask = cfg.subtask or ("multilabel" if multilabel else "multiclass")
    num_classes = cfg.num_classes or (len(values[0]) if multilabel else (max(values) + 1 if values else 0))
    out = {"name": f"{cfg.name_prefix}_{name}", "num_classes": num_classes, "subtask": subtask}
    if cfg.class_names is not None:
        out["class_names"] = list(cfg.class_names)
    out.update(
        {
            "num_cases": len(labels),
            "axis_order": "(C, z, y, x)",
            "orientation": cfg.orientation,
            "spacing": [float(s) for s in target],
            "normalization": normalization_description(cfg, n_channels),
            "resampling": (
                f"nnunetv2 resample_data_or_seg_to_shape (images: order {cfg.image_order}, order_z {cfg.image_order_z}; "
                f"masks: order {cfg.mask_order}, order_z {cfg.mask_order_z})"
            ),
        }
    )
    if cfg.mask_labels is not None:
        out["masks"] = {"dir": "masks", "labels": cfg.mask_labels}
    if cfg.n_folds:
        out["splits"] = {"n_folds": cfg.n_folds, "test_frac": cfg.test_frac, "seed": cfg.seed, "grouped_by": cfg.group_column}
    return out


def _joined(values, fmt="{}") -> str:
    return " ".join(fmt.format(v) for v in values) if values is not None else ""


def write_metadata(out_dir: Path, name: str, target, cases: pd.DataFrame, results: dict, splits: Optional[list],
                   cfg: Preprocess3dConfig):
    done = cases[cases["case_id"].isin(results)].copy()
    labels = {c: _label_value(v) for c, v in zip(done["case_id"], done[cfg.label_column])}
    n_channels = len(image_paths(done.iloc[0])) if len(done) else 1

    dataset_json = base_dataset_json(cfg, name, target, labels, n_channels)
    if cfg.dataset_json_fn is not None:
        dataset_json = cfg.dataset_json_fn(dataset_json, name, target, labels)
    (out_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2))
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2))
    if splits is not None:
        splits = [{k: [c for c in v if c in labels] for k, v in fold.items()} for fold in splits]
        (out_dir / "splits.json").write_text(json.dumps(splits, indent=2))

    rows = []
    for _, r in done.iterrows():
        res = results[r["case_id"]]
        rows.append(
            {
                "case_id": r["case_id"],
                **{col: r[col] for col in cfg.case_columns},
                "mask_regridded": res["mask_regridded"],
                "mask_values": _joined(res["mask_values"]),
                "orig_spacing_zyx": _joined(r["orig_spacing_zyx"], "{:.4f}"),
                "orig_shape_zyx": _joined(r["orig_shape_zyx"]),
                "orig_direction": _joined(res["orig_direction"]),
                "shape_zyx": _joined(res["shapes_zyx"][name]),
                "zscore_mean": res["zscore_mean"],
                "zscore_std": res["zscore_std"],
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "cases.csv", index=False)


# ---------------------------------------------------------------------------
# preprocess


def preprocess(cases: pd.DataFrame, cfg: Preprocess3dConfig) -> None:
    """Preprocess every case of `cases` (see the module docstring) into one dataset per target spacing."""
    import psutil

    out_root = Path(cfg.out_dir)
    available = [all(Path(p).exists() for p in image_paths(row)) for _, row in cases.iterrows()]
    if not all(available):
        print(f"skipping {len(available) - sum(available)} cases without an image", flush=True)
    cases = cases[available].reset_index(drop=True)
    if cases["case_id"].duplicated().any():
        raise ValueError(f"duplicate case ids: {cases['case_id'][cases['case_id'].duplicated()].tolist()[:5]}")

    geo = [oriented_spacing_and_shape(image_paths(row)[0], cfg.orientation) for _, row in cases.iterrows()]
    cases["orig_spacing_zyx"] = [g[0] for g in geo]
    cases["orig_shape_zyx"] = [g[1] for g in geo]

    targets = resolve_target_spacings(cfg.spacings, cases)
    out_dirs = {name: out_root / f"{cfg.name_prefix}_{name}" for name in targets}
    has_masks = any(mask_path(row) is not None for _, row in cases.iterrows())
    for name, d in out_dirs.items():
        (d / "images").mkdir(parents=True, exist_ok=True)
        if has_masks:
            (d / "masks").mkdir(parents=True, exist_ok=True)
        print(f"{name}: spacing (z, y, x) = {targets[name]} -> {d}", flush=True)

    results_path = out_root / f"{cfg.name_prefix.lower()}_preprocess_log_{'_'.join(targets)}.jsonl"
    results = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                results[r["case_id"]] = r

    n_done, n_err = 0, 0
    if not cfg.metadata_only:
        n_done, n_err = _run_cases(cases, targets, out_dirs, results, results_path, cfg, psutil)

    splits = make_splits(cases, cfg) if cfg.n_folds else None
    for name, d in out_dirs.items():
        write_metadata(d, name, targets[name], cases, results, splits, cfg)
    print(f"done: {n_done} new, {len(results)} total, {n_err} errors", flush=True)


def _run_cases(cases, targets, out_dirs, results, results_path, cfg, psutil) -> tuple[int, int]:
    def is_done(row):
        subs = ("images", "masks") if mask_path(row) is not None else ("images",)
        return row["case_id"] in results and all(
            (d / sub / f"{row['case_id']}.b2nd").exists() for d in out_dirs.values() for sub in subs
        )

    selected = cases if cfg.case_ids is None else cases[cases["case_id"].isin(cfg.case_ids)]
    todo = []
    for _, row in selected.iterrows():
        if is_done(row):
            continue
        n_channels = len(image_paths(row))
        n_in = int(np.prod(row["orig_shape_zyx"]))
        n_out = max(int(np.prod(new_shape(row["orig_shape_zyx"], row["orig_spacing_zyx"], t))) for t in targets.values())
        case = {"case_id": row["case_id"], "image_path": image_paths(row), "mask_path": mask_path(row)}
        todo.append((n_channels * estimate_memory_bytes(n_in, n_out), case))
    todo.sort(key=lambda t: t[0], reverse=True)  # big cases first, while the budget is free
    budget, reserve = cfg.mem_budget_gb * GiB, cfg.min_free_gb * GiB
    print(f"{len(selected)} cases, {len(results)} done, {len(todo)} to do; budget {cfg.mem_budget_gb} GiB, "
          f"workers {cfg.num_workers}", flush=True)

    worker_cfg = Preprocess3dConfig(**{**cfg.__dict__, "dataset_json_fn": None})  # picklable for spawn workers
    running = {}
    n_done, n_err, t_start = 0, 0, time.time()
    with ProcessPoolExecutor(
        max_workers=cfg.num_workers, mp_context=get_context("spawn"), initializer=_worker_init, max_tasks_per_child=1
    ) as pool, open(results_path, "a") as log:
        while todo or running:
            # launch as many cases as the memory budget and the free system memory allow
            launched = True
            while todo and len(running) < cfg.num_workers and launched:
                launched = False
                in_use = sum(est for est, _ in running.values())
                free = psutil.virtual_memory().available
                for i, (est, case) in enumerate(todo):
                    fits_budget = in_use + est <= budget or not running
                    fits_system = free - est >= reserve
                    if fits_budget and fits_system:
                        future = pool.submit(process_case, case, targets, out_dirs, worker_cfg)
                        running[future] = (est, case)
                        todo.pop(i)
                        launched = True
                        break
                if not running and not launched:
                    est, case = todo.pop(0)
                    print(f"SKIP {case['case_id']}: needs ~{est / GiB:.1f} GiB, only {free / GiB:.1f} GiB free", flush=True)
                    log.write(json.dumps({"case_id": case["case_id"], "error": "insufficient memory"}) + "\n")
                    n_err += 1
            if not running:
                continue

            finished, _ = wait(running, timeout=5, return_when=FIRST_COMPLETED)
            free = psutil.virtual_memory().available
            if free < cfg.abort_free_gb * GiB:
                # protect the machine: kill all workers; unfinished cases are redone on the next run
                print(f"ABORT: only {free / GiB:.1f} GiB free, killing {len(running)} workers", flush=True)
                for child in psutil.Process().children(recursive=True):
                    child.kill()
                log.flush()
                os._exit(2)
            for future in finished:
                est, case = running.pop(future)
                try:
                    r = future.result()
                    r["est_gb"] = round(est / GiB, 2)
                    results[r["case_id"]] = r
                    n_done += 1
                    rate = n_done / (time.time() - t_start)
                    print(
                        f"[{n_done + n_err}/{n_done + n_err + len(todo) + len(running)}] {r['case_id']} {r['seconds']}s "
                        f"rss {r['peak_rss_gb']} GiB (est {r['est_gb']}) eta {len(todo) / max(rate, 1e-9) / 3600:.1f} h",
                        flush=True,
                    )
                except Exception as e:  # keep going; failed cases are retried on the next run
                    r = {"case_id": case["case_id"], "error": repr(e), "traceback": traceback.format_exc()}
                    n_err += 1
                    print(f"ERROR {case['case_id']}: {e!r}", flush=True)
                log.write(json.dumps(r) + "\n")
                log.flush()
    return n_done, n_err


# ---------------------------------------------------------------------------
# derive: fixed-size datasets from a preprocessed dataset

DERIVE_MODES = ("resize", "roi_crop")


@dataclass
class DeriveConfig:
    src: Path
    dst: Path
    mode: str                                   # "resize" or "roi_crop"
    target_shape: tuple = (192, 192, 192)
    roi_labels: Optional[list] = None           # roi_crop: mask labels whose bounding box centres the crop
    lesion_label: Optional[int] = None          # roi_crop QC: how much of this label the crop contains
    case_columns: Optional[list] = None         # source cases.csv columns carried over (None: none)
    blosc2_patch_size: Optional[tuple] = None   # default: target_shape
    num_workers: int = 4
    case_ids: Optional[list] = None
    metadata_only: bool = False
    # (dataset.json, labels) -> dataset.json, after the generic update; adapters refresh their own entries
    dataset_json_fn: Optional[Callable] = None


def _load_b2nd(path: Path):
    from glovita.datasets.blosc2io import Blosc2IO

    data, meta = Blosc2IO.load(str(path), mode="r")
    return data[...], meta


def _pad_value(img: np.ndarray):
    """Pad value per channel: the channel minimum (air for CT); shape (C, 1, 1, 1)."""
    return img.reshape(img.shape[0], -1).min(axis=1).reshape(-1, 1, 1, 1)


def _pad_to(array: np.ndarray, target_shape, value) -> tuple[np.ndarray, list[int]]:
    """Centre-pad the spatial dims of a (C, z, y, x) array to target_shape; returns the leading pad per axis."""
    before = [(t - s) // 2 for s, t in zip(array.shape[1:], target_shape)]
    out = np.empty((array.shape[0], *target_shape), dtype=array.dtype)
    out[...] = value
    out[(slice(None), *(slice(b, b + s) for b, s in zip(before, array.shape[1:])))] = array
    return out, before


def _crop_with_pad(array: np.ndarray, start, size, value) -> np.ndarray:
    """Crop (C, z, y, x)[start:start + size], padding with `value` where the window leaves the volume."""
    out = np.empty((array.shape[0], *size), dtype=array.dtype)
    out[...] = value
    src, dst = [slice(None)], [slice(None)]
    for st, sz, dim in zip(start, size, array.shape[1:]):
        lo, hi = max(st, 0), min(st + sz, dim)
        src.append(slice(lo, max(hi, lo)))
        dst.append(slice(lo - st, lo - st + max(hi - lo, 0)))
    out[tuple(dst)] = array[tuple(src)]
    return out


def derive_resize(img, seg, target_shape):
    """Resize to fit target_shape keeping the aspect ratio in voxels (area down / trilinear up, masks nearest),
    then centre-pad (images with the channel minimum, masks with 0)."""
    import torch
    import torch.nn.functional as F

    shape = np.array(img.shape[1:])
    scale = float(np.min(np.array(target_shape) / shape))
    new_shape_ = [max(1, min(int(round(s * scale)), t)) for s, t in zip(shape, target_shape)]

    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None]
    mode = "area" if scale < 1 else "trilinear"
    kwargs = {} if mode == "area" else {"align_corners": False}
    img_r = F.interpolate(x, size=new_shape_, mode=mode, **kwargs)[0].numpy()
    seg_r = None
    if seg is not None:
        seg_r = F.interpolate(torch.from_numpy(seg)[None].float(), size=new_shape_, mode="nearest-exact")[0]
        seg_r = seg_r.numpy().astype(seg.dtype)

    img_r, before = _pad_to(img_r, target_shape, _pad_value(img).astype(img_r.dtype))
    if seg_r is not None:
        seg_r, _ = _pad_to(seg_r, target_shape, 0)
    info = {"scale": round(scale, 5), "resized_shape_zyx": new_shape_, "pad_before_zyx": before}
    return img_r, seg_r, info


def derive_roi_crop(img, seg, target_shape, roi_labels, lesion_label=None):
    """Crop target_shape centred on the bounding box of `roi_labels` (volume centre if absent), padded outside."""
    roi = np.isin(seg[0], roi_labels)
    if roi.any():
        coords = np.argwhere(roi)
        lo, hi = coords.min(0), coords.max(0) + 1
        center = (lo + hi) // 2
        bbox = (hi - lo).tolist()
    else:  # no ROI found: fall back to the volume centre
        center = np.array(img.shape[1:]) // 2
        bbox = [0, 0, 0]
    start = [int(c - t // 2) for c, t in zip(center, target_shape)]

    img_c = _crop_with_pad(img, start, target_shape, _pad_value(img))
    seg_c = _crop_with_pad(seg, start, target_shape, 0)
    info = {
        "roi_found": bool(roi.any()),
        "roi_bbox_zyx": bbox,
        "roi_truncated": bool(any(b > t for b, t in zip(bbox, target_shape))),
        "crop_start_zyx": start,
    }
    if lesion_label is not None:
        lesion_total = int((seg == lesion_label).sum())
        lesion_in = int((seg_c == lesion_label).sum())
        info["lesion_voxels"] = lesion_total
        info["lesion_coverage"] = round(lesion_in / lesion_total, 4) if lesion_total else None
    return img_c, seg_c, info


def derive_case(case_id: str, cfg: DeriveConfig) -> dict:
    t0 = time.time()
    src, dst = Path(cfg.src), Path(cfg.dst)
    img, meta = _load_b2nd(src / "images" / f"{case_id}.b2nd")
    mask_file = src / "masks" / f"{case_id}.b2nd"
    seg = _load_b2nd(mask_file)[0] if mask_file.exists() else None
    if meta.get("spacing") is None:
        raise ValueError(f"{case_id}: no 'spacing' in the image metadata (as written by generic_3d)")

    if cfg.mode == "resize":
        img_o, seg_o, info = derive_resize(img, seg, cfg.target_shape)
        spacing = [round(float(s) / info["scale"], 4) for s in meta["spacing"]]
    else:
        if seg is None:
            raise FileNotFoundError(f"roi_crop needs a mask: {mask_file}")
        img_o, seg_o, info = derive_roi_crop(img, seg, cfg.target_shape, cfg.roi_labels, cfg.lesion_label)
        spacing = meta["spacing"]

    out_meta = {**meta, "spacing": spacing, "derived_from": str(src.name), "derivation": cfg.mode}
    patch = tuple(cfg.blosc2_patch_size or cfg.target_shape)
    _save_b2nd(np.ascontiguousarray(img_o.astype(np.float32, copy=False)), dst / "images" / f"{case_id}.b2nd", out_meta, patch)
    if seg_o is not None:
        _save_b2nd(np.ascontiguousarray(seg_o), dst / "masks" / f"{case_id}.b2nd", out_meta, patch)
    return {"case_id": case_id, "source_shape_zyx": list(img.shape[1:]), "spacing_zyx": spacing, **info,
            "seconds": round(time.time() - t0, 1)}


def write_filtered_splits(src_path: Path, dst_path: Path, keep: set):
    """Copy a split file (single split, list of folds or dict of folds) keeping only the ids in `keep`."""
    splits = json.loads(src_path.read_text())

    def _filter(split: dict) -> dict:
        return {name: [c for c in ids if c in keep] for name, ids in split.items()}

    if isinstance(splits, list):
        splits = [_filter(fold) for fold in splits]
    elif splits and all(isinstance(v, dict) for v in splits.values()):
        splits = {name: _filter(fold) for name, fold in splits.items()}
    else:
        splits = _filter(splits)
    dst_path.write_text(json.dumps(splits, indent=2))


def _derive_worker_init():
    _worker_init()
    import torch

    torch.set_num_threads(1)


def derive(cfg: DeriveConfig) -> None:
    """Fixed-size dataset from a preprocessed generic_3d_dataset: `resize` (whole volume fitted into target_shape,
    keeping the aspect ratio) or `roi_crop` (target_shape crop around the bounding box of mask labels)."""
    if cfg.mode not in DERIVE_MODES:
        raise ValueError(f"mode must be one of {DERIVE_MODES}, got {cfg.mode!r}")
    if cfg.mode == "roi_crop" and not cfg.roi_labels:
        raise ValueError("roi_crop needs roi_labels (the mask labels whose bounding box centres the crop)")
    src, dst = Path(cfg.src), Path(cfg.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    if (src / "masks").is_dir():
        (dst / "masks").mkdir(parents=True, exist_ok=True)

    labels = json.loads((src / "labels.json").read_text())
    case_ids = cfg.case_ids or sorted(labels)
    log_path = dst / f"derive_{cfg.mode}_log.jsonl"
    results = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                results[r["case_id"]] = r

    n_err = 0
    if not cfg.metadata_only:
        todo = [c for c in case_ids if not (c in results and (dst / "images" / f"{c}.b2nd").exists())]
        print(f"{cfg.mode}: {len(case_ids)} cases, {len(todo)} to do -> {dst}", flush=True)
        worker_cfg = DeriveConfig(**{**cfg.__dict__, "dataset_json_fn": None})  # picklable for spawn workers
        with ProcessPoolExecutor(cfg.num_workers, mp_context=get_context("spawn"), initializer=_derive_worker_init) as pool, \
                open(log_path, "a") as log:
            futures = {pool.submit(derive_case, c, worker_cfg): c for c in todo}
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    r = future.result()
                    results[r["case_id"]] = r
                except Exception as e:  # keep going; failed cases are retried on the next run
                    r = {"case_id": futures[future], "error": repr(e)}
                    n_err += 1
                    print(f"ERROR {futures[future]}: {e!r}", flush=True)
                log.write(json.dumps(r) + "\n")
                log.flush()
                if i % 50 == 0 or i == len(todo):
                    print(f"[{i}/{len(todo)}] {n_err} errors", flush=True)

    # metadata: the source labels / splits restricted to the cases with an output, plus the derivation
    done = {c for c in case_ids if c in results and (cfg.metadata_only or (dst / "images" / f"{c}.b2nd").exists())}
    out_labels = {c: v for c, v in labels.items() if c in done}
    (dst / "labels.json").write_text(json.dumps(out_labels, indent=2))
    if (src / "splits.json").exists():
        write_filtered_splits(src / "splits.json", dst / "splits.json", done)
    dataset_json = json.loads((src / "dataset.json").read_text())
    dataset_json.update(
        {
            "name": dst.name,
            "derived_from": src.name,
            "derivation": {
                "mode": cfg.mode,
                "target_shape": list(cfg.target_shape),
                **({"roi_labels": list(cfg.roi_labels)} if cfg.mode == "roi_crop" else {}),
                **({"interpolation": "image area (down) / trilinear (up), mask nearest"} if cfg.mode == "resize" else {}),
            },
        }
    )
    if "num_cases" in dataset_json:
        dataset_json["num_cases"] = len(out_labels)
    if cfg.mode == "resize":
        dataset_json["spacing"] = "per case, see cases.csv"
        # numeric summary for anisotropy-aware augmentation (glovita.datasets.generic_3d_dataset.dataset_spacing)
        case_spacings = [results[c]["spacing_zyx"] for c in done if results[c].get("spacing_zyx")]
        if case_spacings:
            dataset_json["median_spacing"] = [round(float(v), 4) for v in np.median(np.asarray(case_spacings), axis=0)]
    if cfg.dataset_json_fn is not None:
        dataset_json = cfg.dataset_json_fn(dataset_json, out_labels)
    (dst / "dataset.json").write_text(json.dumps(dataset_json, indent=2))

    rows = [results[c] for c in case_ids if c in done]
    df = pd.DataFrame(rows)
    src_cases = src / "cases.csv"
    if cfg.case_columns and src_cases.exists() and len(df):
        source = pd.read_csv(src_cases, dtype={"case_id": str})
        columns = [c for c in cfg.case_columns if c in source.columns]
        missing = sorted(set(cfg.case_columns) - set(columns))
        if missing:
            print(f"warning: {src_cases} has no columns {missing}", flush=True)
        df = source[["case_id", *columns]].merge(df, on="case_id")
    df.to_csv(dst / "cases.csv", index=False)

    if cfg.mode == "roi_crop" and len(df):
        summary = f"ROI found {df['roi_found'].mean():.1%}, truncated {df['roi_truncated'].mean():.1%}"
        if "lesion_voxels" in df:
            pos = df[df["lesion_voxels"] > 0]
            summary += (f"; lesion fully inside crop {(pos['lesion_coverage'] >= 0.999).mean():.1%} of {len(pos)} lesion "
                        f"cases, min coverage {pos['lesion_coverage'].min() if len(pos) else float('nan')}")
        print(summary, flush=True)
    print(f"done: {len(rows)}/{len(case_ids)} cases, {n_err} errors", flush=True)


# ---------------------------------------------------------------------------
# CLI


def add_run_arguments(p: argparse.ArgumentParser) -> None:
    """Options shared by this CLI and the dataset adapters."""
    p.add_argument("--out_dir", required=True, help="Output root; one <name_prefix>_<spacing> dataset per target spacing")
    p.add_argument("--spacings", nargs="+", default=["1mm"], help="'1mm', 'median' or explicit 'ZxYxX'")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--mem_budget_gb", type=float, default=20.0, help="Summed memory estimate of running cases")
    p.add_argument("--min_free_gb", type=float, default=8.0, help="System memory that must stay free when launching a case")
    p.add_argument("--abort_free_gb", type=float, default=3.0, help="Kill all workers and exit if free memory drops below this")
    p.add_argument("--n_folds", type=int, default=5, help="CV folds (0: no splits.json)")
    p.add_argument("--test_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--case_ids", nargs="*", default=None, help="Only process these cases (for testing)")
    p.add_argument("--metadata_only", action="store_true", help="Only rewrite the metadata files from the log")


def run_kwargs(args) -> dict:
    keys = ("out_dir", "spacings", "num_workers", "mem_budget_gb", "min_free_gb", "abort_free_gb", "n_folds",
            "test_frac", "seed", "case_ids", "metadata_only")
    return {k: getattr(args, k) for k in keys}


def add_derive_arguments(p: argparse.ArgumentParser) -> None:
    """Options of the derive stage shared by this CLI and the dataset adapters."""
    p.add_argument("mode", choices=DERIVE_MODES)
    p.add_argument("--src", required=True, help="Preprocessed dataset (images/, masks/, labels.json, splits.json, dataset.json)")
    p.add_argument("--dst", required=True, help="Output dataset root")
    p.add_argument("--target_shape", type=int, nargs=3, default=[192, 192, 192])
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--case_ids", nargs="*", default=None, help="Only process these cases (for testing)")
    p.add_argument("--metadata_only", action="store_true", help="Only rewrite the metadata files from the log")


def derive_kwargs(args) -> dict:
    keys = ("mode", "src", "dst", "num_workers", "case_ids", "metadata_only")
    return {**{k: getattr(args, k) for k in keys}, "target_shape": tuple(args.target_shape)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("preprocess", help="raw volumes -> generic_3d_dataset at target spacings")
    p.add_argument("--cases", required=True, help="Case table (CSV); see the module docstring")
    p.add_argument("--name_prefix", required=True)
    p.add_argument("--orientation", default="LPS", help="Target orientation, or 'none' to keep the stored one")
    p.add_argument("--intensity", nargs="+", default=["zscore"], choices=INTENSITY_MODES,
                   help="Normalisation, one for all channels or one per channel")
    p.add_argument("--clip_min", type=float, default=None, help="'ct': clip below this before the z-score (e.g. -1024)")
    p.add_argument("--label_column", default="label")
    p.add_argument("--group_column", default=None)
    p.add_argument("--case_columns", nargs="*", default=[], help="Case-table columns copied into cases.csv")
    p.add_argument("--max_mask_label", type=int, default=None)
    p.add_argument("--class_names", nargs="*", default=None)
    add_run_arguments(p)

    p = sub.add_parser("derive", help="fixed-size dataset (resize / roi_crop) from a preprocessed dataset")
    add_derive_arguments(p)
    p.add_argument("--roi_labels", type=int, nargs="+", default=None, help="roi_crop: mask labels whose bounding box centres the crop")
    p.add_argument("--lesion_label", type=int, default=None, help="roi_crop QC: record how much of this label the crop contains")
    p.add_argument("--case_columns", nargs="*", default=None, help="Columns of the source cases.csv carried over")
    args = ap.parse_args()

    if args.stage == "derive":
        derive(DeriveConfig(roi_labels=args.roi_labels, lesion_label=args.lesion_label, case_columns=args.case_columns,
                            **derive_kwargs(args)))
        return
    cases = pd.read_csv(args.cases, dtype={"case_id": str})
    cfg = Preprocess3dConfig(
        name_prefix=args.name_prefix,
        orientation=None if args.orientation.lower() == "none" else args.orientation,
        intensity=args.intensity,
        clip_min=args.clip_min,
        label_column=args.label_column,
        group_column=args.group_column,
        case_columns=args.case_columns,
        max_mask_label=args.max_mask_label,
        class_names=args.class_names,
        **run_kwargs(args),
    )
    preprocess(cases, cfg)


if __name__ == "__main__":
    main()
