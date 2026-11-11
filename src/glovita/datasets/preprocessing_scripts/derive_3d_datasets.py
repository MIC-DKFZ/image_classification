#!/usr/bin/env python3
"""
Derive fixed-size datasets from a preprocessed generic_3d_dataset (images/ + masks/ as written by panorama.py).

Modes:
    resize    whole volume resized with preserved aspect ratio to fit `target_shape`, then centre-padded
              (images: area interpolation when downsampling, trilinear when upsampling; masks: nearest)
    roi_crop  `target_shape` crop centred on the bounding box of the mask labels in `roi_labels`, padded
              where it leaves the volume. No resampling, so the source spacing is kept.

Both modes pad images with the volume minimum (air) and masks with 0. dataset.json is copied from the
source; labels.json and splits.json are copied restricted to the cases with an output (failed cases and
cases outside --case_ids are left out, so every listed case can be loaded); cases.csv records per-case geometry and QC (ROI truncation, lesion
coverage). Existing outputs are skipped, so the run can be resumed.

Usage:
    python derive_3d_datasets.py resize   --src PANORAMA_1mm --dst PANORAMA_1mm_downsampled192
    python derive_3d_datasets.py roi_crop --src PANORAMA_1mm --dst PANORAMA_1mm_pancreas192 --roi_labels 4 5
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd

BLOSC2_PATCH_SIZE = (192, 192, 192)


def _load(path: Path) -> tuple[np.ndarray, dict]:
    from glovita.datasets.blosc2io import Blosc2IO

    data, meta = Blosc2IO.load(str(path), mode="r")
    return data[...], meta


def _save(array: np.ndarray, path: Path, metadata: dict):
    from glovita.datasets.blosc2io import Blosc2IO

    blocks, chunks = Blosc2IO.comp_blosc2_params(array.shape, BLOSC2_PATCH_SIZE, bytes_per_pixel=array.itemsize)
    tmp = path.with_name(path.stem + ".tmp.b2nd")
    if tmp.exists():
        tmp.unlink()
    Blosc2IO.save(np.ascontiguousarray(array), str(tmp), chunks=chunks, blocks=blocks, metadata=metadata)
    os.replace(tmp, path)


def _pad_to(array: np.ndarray, target_shape, value) -> tuple[np.ndarray, list[int]]:
    """Centre-pad the spatial dims of a (C, z, y, x) array to target_shape; returns the leading pad per axis."""
    before = [(t - s) // 2 for s, t in zip(array.shape[1:], target_shape)]
    pad = [(0, 0)] + [(b, t - s - b) for b, s, t in zip(before, array.shape[1:], target_shape)]
    return np.pad(array, pad, mode="constant", constant_values=value), before


def _crop_with_pad(array: np.ndarray, start, size, value) -> np.ndarray:
    """Crop (C, z, y, x)[start:start + size], padding with `value` where the window leaves the volume."""
    out = np.full((array.shape[0], *size), value, dtype=array.dtype)
    src, dst = [slice(None)], [slice(None)]
    for st, sz, dim in zip(start, size, array.shape[1:]):
        lo, hi = max(st, 0), min(st + sz, dim)
        src.append(slice(lo, max(hi, lo)))
        dst.append(slice(lo - st, lo - st + max(hi - lo, 0)))
    out[tuple(dst)] = array[tuple(src)]
    return out


def derive_resize(img, seg, target_shape):
    import torch
    import torch.nn.functional as F

    shape = np.array(img.shape[1:])
    scale = float(np.min(np.array(target_shape) / shape))
    new_shape = [max(1, min(int(round(s * scale)), t)) for s, t in zip(shape, target_shape)]

    x = torch.from_numpy(img)[None]
    mode = "area" if scale < 1 else "trilinear"
    kwargs = {} if mode == "area" else {"align_corners": False}
    img_r = F.interpolate(x, size=new_shape, mode=mode, **kwargs)[0].numpy()
    seg_r = None
    if seg is not None:
        seg_r = F.interpolate(torch.from_numpy(seg)[None].float(), size=new_shape, mode="nearest-exact")[0]
        seg_r = seg_r.numpy().astype(np.uint8)

    img_r, before = _pad_to(img_r, target_shape, float(img.min()))
    if seg_r is not None:
        seg_r, _ = _pad_to(seg_r, target_shape, 0)
    info = {"scale": round(scale, 5), "resized_shape_zyx": new_shape, "pad_before_zyx": before}
    return img_r, seg_r, info


def derive_roi_crop(img, seg, target_shape, roi_labels, lesion_label):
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

    img_c = _crop_with_pad(img, start, target_shape, float(img.min()))
    seg_c = _crop_with_pad(seg, start, target_shape, 0)

    lesion_total = int((seg == lesion_label).sum())
    lesion_in = int((seg_c == lesion_label).sum())
    info = {
        "roi_found": bool(roi.any()),
        "roi_bbox_zyx": bbox,
        "roi_truncated": bool(any(b > t for b, t in zip(bbox, target_shape))),
        "crop_start_zyx": start,
        "lesion_voxels": lesion_total,
        "lesion_coverage": round(lesion_in / lesion_total, 4) if lesion_total else None,
    }
    return img_c, seg_c, info


def process_case(case_id: str, args) -> dict:
    t0 = time.time()
    src, dst = Path(args.src), Path(args.dst)
    img, meta = _load(src / "images" / f"{case_id}.b2nd")
    mask_path = src / "masks" / f"{case_id}.b2nd"
    seg = _load(mask_path)[0] if mask_path.exists() else None

    if args.mode == "resize":
        img_o, seg_o, info = derive_resize(img, seg, args.target_shape)
        spacing = [round(float(s) / info["scale"], 4) for s in meta.get("spacing", [1.0, 1.0, 1.0])]
    else:
        if seg is None:
            raise FileNotFoundError(f"roi_crop needs a mask: {mask_path}")
        img_o, seg_o, info = derive_roi_crop(img, seg, args.target_shape, args.roi_labels, args.lesion_label)
        spacing = meta.get("spacing")

    out_meta = {**meta, "spacing": spacing, "derived_from": str(src.name), "derivation": args.mode}
    _save(img_o.astype(np.float32, copy=False), dst / "images" / f"{case_id}.b2nd", out_meta)
    if seg_o is not None:
        _save(seg_o.astype(np.uint8, copy=False), dst / "masks" / f"{case_id}.b2nd", out_meta)
    return {"case_id": case_id, "source_shape_zyx": list(img.shape[1:]), "spacing_zyx": spacing, **info,
            "seconds": round(time.time() - t0, 1)}


def write_filtered_splits(src_path: Path, dst_path: Path, keep: set[str]):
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


def _worker_init():
    os.nice(19)
    try:
        import psutil

        psutil.Process().ionice(psutil.IOPRIO_CLASS_IDLE)
    except Exception:
        pass
    import torch

    torch.set_num_threads(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["resize", "roi_crop"])
    ap.add_argument("--src", required=True, help="Source generic_3d_dataset root (with images/ and masks/)")
    ap.add_argument("--dst", required=True, help="Output dataset root")
    ap.add_argument("--target_shape", type=int, nargs=3, default=[192, 192, 192])
    ap.add_argument("--roi_labels", type=int, nargs="+", default=[4, 5], help="Mask labels defining the ROI (roi_crop)")
    ap.add_argument("--lesion_label", type=int, default=1, help="Mask label used for the lesion coverage QC (roi_crop)")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--case_ids", nargs="*", default=None, help="Only process these cases (for testing)")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "masks").mkdir(parents=True, exist_ok=True)

    labels = json.loads((src / "labels.json").read_text())
    case_ids = args.case_ids or sorted(labels)
    log_path = dst / f"derive_{args.mode}_log.jsonl"
    results = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                results[r["case_id"]] = r
    todo = [c for c in case_ids if not (c in results and (dst / "images" / f"{c}.b2nd").exists())]
    print(f"{args.mode}: {len(case_ids)} cases, {len(todo)} to do -> {dst}", flush=True)

    n_err = 0
    with ProcessPoolExecutor(args.num_workers, mp_context=get_context("spawn"), initializer=_worker_init) as pool, open(
        log_path, "a"
    ) as log:
        futures = {pool.submit(process_case, c, args): c for c in todo}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                r = future.result()
                results[r["case_id"]] = r
            except Exception as e:
                r = {"case_id": futures[future], "error": repr(e)}
                n_err += 1
                print(f"ERROR {futures[future]}: {e!r}", flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {n_err} errors", flush=True)

    # metadata: the source labels/splits restricted to cases with an output, plus the derivation
    done = {c for c in case_ids if c in results and (dst / "images" / f"{c}.b2nd").exists()}
    out_labels = {c: v for c, v in labels.items() if c in done}
    (dst / "labels.json").write_text(json.dumps(out_labels, indent=2))
    write_filtered_splits(src / "splits.json", dst / "splits.json", done)
    dataset_json = json.loads((src / "dataset.json").read_text())
    dataset_json.update(
        {
            "name": dst.name,
            "derived_from": src.name,
            "derivation": {
                "mode": args.mode,
                "target_shape": args.target_shape,
                **({"roi_labels": args.roi_labels} if args.mode == "roi_crop" else {}),
                **({"interpolation": "image area (down) / trilinear (up), mask nearest"} if args.mode == "resize" else {}),
            },
        }
    )
    if "num_cases" in dataset_json:
        dataset_json["num_cases"] = len(out_labels)
    if "num_pdac" in dataset_json:
        dataset_json["num_pdac"] = int(sum(int(v) for v in out_labels.values()))
    if args.mode == "resize":
        dataset_json["spacing"] = "per case, see cases.csv"
        # numeric summary for anisotropy-aware augmentation (glovita.datasets.generic_3d_dataset.dataset_spacing)
        case_spacings = [results[c]["spacing_zyx"] for c in done if results[c].get("spacing_zyx")]
        if case_spacings:
            dataset_json["median_spacing"] = [round(float(v), 4) for v in np.median(np.asarray(case_spacings), axis=0)]
    (dst / "dataset.json").write_text(json.dumps(dataset_json, indent=2))

    rows = [results[c] for c in case_ids if c in results]
    df = pd.DataFrame(rows)
    src_cases = src / "cases.csv"
    if src_cases.exists():
        df = pd.read_csv(src_cases, dtype={"case_id": str})[["case_id", "patient_id", "label", "pdac"]].merge(df, on="case_id")
    df.to_csv(dst / "cases.csv", index=False)

    if args.mode == "roi_crop" and len(df):
        pos = df[df["lesion_voxels"] > 0]
        print(
            f"ROI found {df['roi_found'].mean():.1%}, truncated {df['roi_truncated'].mean():.1%}; "
            f"lesion fully inside crop {(pos['lesion_coverage'] >= 0.999).mean():.1%} of {len(pos)} lesion cases, "
            f"min coverage {pos['lesion_coverage'].min() if len(pos) else float('nan')}",
            flush=True,
        )
    print(f"done: {len(rows)}/{len(case_ids)} cases, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
