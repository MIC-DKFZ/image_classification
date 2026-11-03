#!/usr/bin/env python3
"""
Preprocess the PANORAMA pancreatic cancer (PDAC) CT dataset into the generic_3d_dataset format.

Data:
    images  https://zenodo.org/records/13715870 (batch_1), 13742336 (batch_2), 11034011 (batch_3), 10999754 (batch_4)
    labels  https://github.com/DIAGNijmegen/panorama_labels (masks + clinical_information.xlsx)

Expected raw layout (raw_dir):
    raw_dir/
      zips/batch_{1..4}.zip
      panorama_labels/{automatic_labels,manual_labels}/<study>.nii.gz, clinical_information.xlsx
      images/<study>_0000.nii.gz        written by the `extract` stage

Stages:
    extract     unzip the (selected) images flat into raw_dir/images
    preprocess  write one dataset per target spacing:
                  out_dir/<name>/
                    images/<study>.b2nd     float32 (1, z, y, x), LPS-oriented, z-scored
                    masks/<study>.b2nd      uint8 (1, z, y, x), PANORAMA labels 0-6
                    dataset.json, labels.json, splits.json, cases.csv

Preprocessing follows nnssl / nnFoundation (per-image z-score before resampling, nnU-Net resampling with
order 3 / order_z 0 for images and order 1 / order_z 0 for masks), plus:
    - reorientation to LPS, since nnssl ignores the direction cosines and PANORAMA orientations are mixed
    - intensities below -1024 HU are clipped before the z-score so scanner padding does not skew the statistics

Cases from MSD (all PDAC-related) and NIH (all healthy) are excluded by default, because the source would
leak the label. Splits hold out a fixed test set and run k-fold CV on the rest, grouped by patient and
stratified by label.

Each case is scheduled against a memory budget estimated from its NIfTI header, so the run stays within
the given RAM limits. Outputs are written atomically and existing cases are skipped, so the run can be resumed.

Usage:
    python panorama.py extract --raw_dir RAW
    python panorama.py preprocess --raw_dir RAW --out_dir OUT --spacings 1mm median --num_workers 6 --mem_budget_gb 20
"""

import argparse
import json
import os
import resource
import shutil
import time
import traceback
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd

EXCLUDED_LEVELS = ("MSD_dataset", "NIH_dataset")
MASK_LABELS = {
    "background": 0,
    "pdac_lesion": 1,
    "veins": 2,
    "arteries": 3,
    "pancreas_parenchyma": 4,
    "pancreatic_duct": 5,
    "common_bile_duct": 6,
}
HU_MIN = -1024.0
ORIENTATION = "LPS"
BLOSC2_PATCH_SIZE = (192, 192, 192)  # nnFoundation recommended downstream patch size
GiB = 1024**3


# ---------------------------------------------------------------------------
# case table


def load_cases(raw_dir: Path, include_external: bool) -> pd.DataFrame:
    labels_dir = raw_dir / "panorama_labels"
    df = pd.read_excel(labels_dir / "clinical_information.xlsx", dtype={"PANORAMA_study_id": str})
    df = df.rename(columns={"PANORAMA_study_id": "case_id", "PANORAMA_patient_id": "patient_id"})
    df["pdac"] = (df["label"] == "PDAC").astype(int)
    if not include_external:
        df = df[~df["level"].isin(EXCLUDED_LEVELS)]

    mask_paths = []
    for case_id in df["case_id"]:
        manual = labels_dir / "manual_labels" / f"{case_id}.nii.gz"
        mask_paths.append(manual if manual.exists() else labels_dir / "automatic_labels" / f"{case_id}.nii.gz")
    df["mask_path"] = [str(p) for p in mask_paths]
    df["mask_source"] = ["manual" if "manual_labels" in p else "automatic" for p in df["mask_path"]]
    df["image_path"] = [str(raw_dir / "images" / f"{c}_0000.nii.gz") for c in df["case_id"]]
    return df.sort_values("case_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# extract


def extract(raw_dir: Path, include_external: bool, zip_names=None):
    """Unzip the selected studies flat into raw_dir/images (batch_3/4 store files in a sub-folder)."""
    wanted = {f"{c}_0000.nii.gz" for c in load_cases(raw_dir, include_external)["case_id"]}
    out_dir = raw_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_paths = [raw_dir / "zips" / z for z in zip_names] if zip_names else sorted((raw_dir / "zips").glob("batch_*.zip"))
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.infolist() if Path(m.filename).name in wanted]
            print(f"{zip_path.name}: {len(members)} selected studies", flush=True)
            for m in members:
                target = out_dir / Path(m.filename).name
                if target.exists() and target.stat().st_size == m.file_size:
                    continue
                tmp = target.with_name(target.name + ".tmp")
                with zf.open(m) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=16 * 1024**2)
                os.replace(tmp, target)
    missing = sorted(wanted - {p.name for p in out_dir.glob("*_0000.nii.gz")})
    print(f"extracted {len(wanted) - len(missing)}/{len(wanted)} studies; missing: {missing[:10]}", flush=True)


# ---------------------------------------------------------------------------
# geometry


def read_header(path: str):
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.ReadImageInformation()
    return reader


def oriented_spacing_and_shape(path: str):
    """(z, y, x) spacing and shape after reorientation to ORIENTATION, read from the header only."""
    import SimpleITK as sitk

    reader = read_header(path)
    img = sitk.Image([1, 1, 1], sitk.sitkUInt8)
    img.SetSpacing(reader.GetSpacing())
    img.SetDirection(reader.GetDirection())
    # permutation implied by the reorientation, resolved on a dummy image
    perm = sitk.DICOMOrientImageFilter()
    perm.SetDesiredCoordinateOrientation(ORIENTATION)
    perm.Execute(img)
    axes = perm.GetPermuteOrder()
    spacing_xyz = np.array(reader.GetSpacing())[list(axes)]
    shape_xyz = np.array(reader.GetSize())[list(axes)]
    return spacing_xyz[::-1].astype(float), shape_xyz[::-1].astype(int)


def resolve_target_spacings(names, cases: pd.DataFrame):
    """'1mm' -> isotropic 1 mm, 'median' -> per-axis median of the oriented (z, y, x) spacings of all included cases."""
    targets = {}
    for name in names:
        if name == "1mm":
            targets["1mm"] = [1.0, 1.0, 1.0]
        elif name == "median":
            spacings = np.stack(cases["orig_spacing_zyx"].to_list())
            targets["median"] = [round(float(s), 4) for s in np.median(spacings, axis=0)]
        else:
            targets[name] = [float(s) for s in name.split("x")]  # explicit "z x y x x", e.g. 1.5x0.75x0.75
    return targets


def new_shape(shape_zyx, spacing_zyx, target_zyx):
    return np.array([int(round(i / j * k)) for i, j, k in zip(spacing_zyx, target_zyx, shape_zyx)])


def estimate_memory_bytes(n_in: int, n_out: int) -> int:
    """
    Rough peak RSS of one worker. nnU-Net's resampling converts to float64 (8 B/voxel in), separate-z builds
    int64 + float64 coordinate grids (~50-70 B/voxel out), full 3D order-3 zoom holds input + spline coefficients.
    Calibrated against measured peak RSS (logged per case); errs on the high side.
    """
    return int(20 * n_in + 60 * n_out + 0.8 * GiB)


# ---------------------------------------------------------------------------
# per-case worker


def _save_b2nd(array: np.ndarray, path: Path, metadata: dict):
    from glovita.datasets.blosc2io import Blosc2IO

    blocks, chunks = Blosc2IO.comp_blosc2_params(array.shape, BLOSC2_PATCH_SIZE, bytes_per_pixel=array.itemsize)
    tmp = path.with_name(path.stem + ".tmp.b2nd")
    if tmp.exists():
        tmp.unlink()
    Blosc2IO.save(array, str(tmp), chunks=chunks, blocks=blocks, metadata=metadata)
    os.replace(tmp, path)


def process_case(case: dict, targets: dict, out_dirs: dict) -> dict:
    import SimpleITK as sitk
    from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape

    t0 = time.time()
    case_id = case["case_id"]
    img = sitk.ReadImage(case["image_path"])
    seg = sitk.ReadImage(case["mask_path"])

    # image and mask must share a grid; otherwise bring the mask onto the image grid
    same_grid = (
        img.GetSize() == seg.GetSize()
        and np.allclose(img.GetSpacing(), seg.GetSpacing(), atol=1e-3)
        and np.allclose(img.GetOrigin(), seg.GetOrigin(), atol=1e-2)
        and np.allclose(img.GetDirection(), seg.GetDirection(), atol=1e-3)
    )
    if not same_grid:
        seg = sitk.Resample(seg, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, seg.GetPixelID())

    orig_direction = [round(d, 4) for d in img.GetDirection()]
    img = sitk.DICOMOrient(img, ORIENTATION)
    seg = sitk.DICOMOrient(seg, ORIENTATION)
    spacing_zyx = list(img.GetSpacing())[::-1]

    data = sitk.GetArrayFromImage(img).astype(np.float32)[None]  # (1, z, y, x)
    del img
    mask = np.rint(sitk.GetArrayFromImage(seg)).astype(np.uint8)[None]
    del seg
    mask_values = sorted(int(v) for v in np.unique(mask))
    if mask_values[-1] > max(MASK_LABELS.values()):
        raise ValueError(f"{case_id}: unexpected mask values {mask_values}")

    # nnssl: normalize before resampling (here after clipping air / padding at -1024 HU)
    np.maximum(data, HU_MIN, out=data)
    mean, std = float(data.mean(dtype=np.float64)), float(data.std(dtype=np.float64))
    data -= mean
    data /= max(std, 1e-8)

    shapes_out = {}
    for name, target in targets.items():
        shape_out = new_shape(data.shape[1:], spacing_zyx, target)
        out_img = resample_data_or_seg_to_shape(
            data, shape_out, spacing_zyx, target, is_seg=False, order=3, order_z=0, force_separate_z=None
        )
        meta = {"case_id": case_id, "spacing": [float(s) for s in target], "orig_spacing": spacing_zyx}
        _save_b2nd(out_img.astype(np.float32, copy=False), out_dirs[name] / "images" / f"{case_id}.b2nd", meta)
        del out_img
        out_seg = resample_data_or_seg_to_shape(
            mask, shape_out, spacing_zyx, target, is_seg=True, order=1, order_z=0, force_separate_z=None
        )
        _save_b2nd(out_seg.astype(np.uint8, copy=False), out_dirs[name] / "masks" / f"{case_id}.b2nd", meta)
        del out_seg
        shapes_out[name] = [int(s) for s in shape_out]

    return {
        "case_id": case_id,
        "orig_direction": orig_direction,
        "mask_regridded": not same_grid,
        "mask_values": mask_values,
        "zscore_mean": mean,
        "zscore_std": std,
        "shapes_zyx": shapes_out,
        "seconds": round(time.time() - t0, 1),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
    }


def _worker_init():
    os.nice(19)
    try:  # idle IO priority so the share and the local disk stay responsive
        import psutil

        psutil.Process().ionice(psutil.IOPRIO_CLASS_IDLE)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# splits / metadata


def make_splits(cases: pd.DataFrame, n_folds: int, test_frac: float, seed: int) -> list:
    from sklearn.model_selection import StratifiedGroupKFold

    ids = cases["case_id"].to_numpy()
    y = cases["pdac"].to_numpy()
    groups = cases["patient_id"].to_numpy()

    n_test_splits = max(2, int(round(1 / test_frac)))
    sgkf = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(sgkf.split(ids, y, groups))
    test_ids = sorted(ids[test_idx].tolist())

    folds = []
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed + 1)
    for train_idx, val_idx in sgkf.split(ids[trainval_idx], y[trainval_idx], groups[trainval_idx]):
        folds.append(
            {
                "train": sorted(ids[trainval_idx][train_idx].tolist()),
                "val": sorted(ids[trainval_idx][val_idx].tolist()),
                "test": test_ids,
            }
        )
    return folds


def write_metadata(out_dir: Path, name: str, target, cases: pd.DataFrame, results: dict, splits: list, args):
    done = cases[cases["case_id"].isin(results)].copy()
    labels = {c: int(p) for c, p in zip(done["case_id"], done["pdac"])}
    splits = [{k: [c for c in v if c in labels] for k, v in fold.items()} for fold in splits]

    dataset_json = {
        "name": f"PANORAMA_{name}",
        "num_classes": 2,
        "subtask": "multiclass",
        "class_names": ["non-PDAC", "PDAC"],
        "num_cases": len(labels),
        "num_pdac": int(sum(labels.values())),
        "modality": "CT (portal-venous)",
        "axis_order": "(C, z, y, x)",
        "orientation": ORIENTATION,
        "spacing": [float(s) for s in target],
        "normalization": f"per-image z-score after clipping < {HU_MIN} HU, computed before resampling",
        "resampling": "nnunetv2 resample_data_or_seg_to_shape (images: order 3, order_z 0; masks: order 1, order_z 0)",
        "masks": {"dir": "masks", "labels": MASK_LABELS},
        "excluded_levels": [] if args.include_external else list(EXCLUDED_LEVELS),
        "splits": {"n_folds": args.n_folds, "test_frac": args.test_frac, "seed": args.seed, "grouped_by": "patient_id"},
        "source": "https://panorama.grand-challenge.org (CC BY-NC 4.0)",
    }
    (out_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2))
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2))
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2))

    rows = []
    for _, r in done.iterrows():
        res = results[r["case_id"]]
        rows.append(
            {
                "case_id": r["case_id"],
                "patient_id": r["patient_id"],
                "label": r["label"],
                "pdac": r["pdac"],
                "level": r["level"],
                "scanner": r["scanner"],
                "patient_age": r["patient_age"],
                "patient_sex": r["patient_sex"],
                "mask_source": r["mask_source"],
                "mask_regridded": res["mask_regridded"],
                "mask_values": " ".join(map(str, res["mask_values"])),
                "orig_spacing_zyx": " ".join(f"{s:.4f}" for s in r["orig_spacing_zyx"]),
                "orig_shape_zyx": " ".join(map(str, r["orig_shape_zyx"])),
                "orig_direction": " ".join(map(str, res["orig_direction"])),
                "shape_zyx": " ".join(map(str, res["shapes_zyx"][name])),
                "zscore_mean": res["zscore_mean"],
                "zscore_std": res["zscore_std"],
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "cases.csv", index=False)


# ---------------------------------------------------------------------------
# preprocess


def preprocess(args):
    import psutil

    raw_dir, out_root = Path(args.raw_dir), Path(args.out_dir)
    cases = load_cases(raw_dir, args.include_external)
    if args.case_ids:
        cases = cases[cases["case_id"].isin(args.case_ids)].reset_index(drop=True)
    available = [Path(p).exists() for p in cases["image_path"]]
    if not all(available):
        print(f"skipping {len(available) - sum(available)} cases without an extracted image", flush=True)
    cases = cases[available].reset_index(drop=True)

    geo = [oriented_spacing_and_shape(p) for p in cases["image_path"]]
    cases["orig_spacing_zyx"] = [g[0] for g in geo]
    cases["orig_shape_zyx"] = [g[1] for g in geo]

    targets = resolve_target_spacings(args.spacings, cases)
    out_dirs = {name: out_root / f"PANORAMA_{name}" for name in targets}
    for name, d in out_dirs.items():
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "masks").mkdir(parents=True, exist_ok=True)
        print(f"{name}: spacing (z, y, x) = {targets[name]} -> {d}", flush=True)

    results_path = out_root / f"panorama_preprocess_log_{'_'.join(targets)}.jsonl"
    results = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                results[r["case_id"]] = r

    def is_done(case_id):
        return case_id in results and all(
            (d / sub / f"{case_id}.b2nd").exists() for d in out_dirs.values() for sub in ("images", "masks")
        )

    todo = []
    for _, row in cases.iterrows():
        if is_done(row["case_id"]):
            continue
        n_in = int(np.prod(row["orig_shape_zyx"]))
        n_out = max(int(np.prod(new_shape(row["orig_shape_zyx"], row["orig_spacing_zyx"], t))) for t in targets.values())
        todo.append((estimate_memory_bytes(n_in, n_out), row[["case_id", "image_path", "mask_path"]].to_dict()))
    todo.sort(key=lambda t: t[0], reverse=True)  # big cases first, while the budget is free
    budget, reserve = args.mem_budget_gb * GiB, args.min_free_gb * GiB
    print(f"{len(cases)} cases, {len(results)} done, {len(todo)} to do; budget {args.mem_budget_gb} GiB, workers {args.num_workers}", flush=True)

    running = {}
    n_done, n_err, t_start = 0, 0, time.time()
    with ProcessPoolExecutor(
        max_workers=args.num_workers, mp_context=get_context("spawn"), initializer=_worker_init, max_tasks_per_child=1
    ) as pool, open(results_path, "a") as log:
        while todo or running:
            # launch as many cases as the memory budget and the free system memory allow
            launched = True
            while todo and len(running) < args.num_workers and launched:
                launched = False
                in_use = sum(est for est, _ in running.values())
                free = psutil.virtual_memory().available
                for i, (est, case) in enumerate(todo):
                    fits_budget = in_use + est <= budget or not running
                    fits_system = free - est >= reserve
                    if fits_budget and fits_system:
                        future = pool.submit(process_case, case, targets, out_dirs)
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
            if free < args.abort_free_gb * GiB:
                # protect the workstation: kill all workers; unfinished cases are redone on the next run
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

    splits = make_splits(cases, args.n_folds, args.test_frac, args.seed)
    for name, d in out_dirs.items():
        write_metadata(d, name, targets[name], cases, results, splits, args)
    print(f"done: {n_done} new, {len(results)} total, {n_err} errors", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    for stage in ("extract", "preprocess"):
        p = sub.add_parser(stage)
        p.add_argument("--raw_dir", required=True, help="Folder with zips/, panorama_labels/ and (after extract) images/")
        p.add_argument("--include_external", action="store_true", help="Keep the MSD and NIH cases")

    sub.choices["extract"].add_argument("--zips", nargs="*", default=None, help="Only these zip names (default: all batch_*.zip)")

    p = sub.choices["preprocess"]
    p.add_argument("--out_dir", required=True, help="Output root; one PANORAMA_<spacing> dataset per target spacing")
    p.add_argument("--spacings", nargs="+", default=["1mm", "median"], help="'1mm', 'median' or explicit 'ZxYxX'")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--mem_budget_gb", type=float, default=20.0, help="Summed memory estimate of running cases")
    p.add_argument("--min_free_gb", type=float, default=8.0, help="System memory that must stay free when launching a case")
    p.add_argument("--abort_free_gb", type=float, default=3.0, help="Kill all workers and exit if free memory drops below this")
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--test_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--case_ids", nargs="*", default=None, help="Only process these studies (for testing)")
    args = ap.parse_args()

    if args.stage == "extract":
        extract(Path(args.raw_dir), args.include_external, args.zips)
    else:
        preprocess(args)


if __name__ == "__main__":
    main()
