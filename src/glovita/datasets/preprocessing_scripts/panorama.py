#!/usr/bin/env python3
"""
PANORAMA pancreatic cancer (PDAC) CT dataset -> generic_3d_dataset, as an adapter over generic_3d.py.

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
    preprocess  write one dataset per target spacing with generic_3d:
                  out_dir/PANORAMA_<name>/
                    images/<study>.b2nd     float32 (1, z, y, x), LPS-oriented, z-scored
                    masks/<study>.b2nd      uint8 (1, z, y, x), PANORAMA labels 0-6
                    dataset.json, labels.json, splits.json, cases.csv
    derive      fixed-size datasets from a preprocessed one (generic_3d's derive stage):
                  roi_crop  192^3 crop around the pancreas (parenchyma + duct, deliberately not the lesion),
                            with the lesion coverage of the crop as QC
                  resize    whole volume downsampled into 192^3

What is PANORAMA-specific (everything else is generic_3d):
    - the case table from clinical_information.xlsx: label PDAC -> 1, manual masks preferred over automatic ones
    - cases from MSD (all PDAC-related) and NIH (all healthy) are excluded by default, because the source would
      leak the label
    - CT intensities: values below -1024 HU are clipped before the per-image z-score, so scanner padding does not
      skew the statistics; mask values above 6 are rejected
    - splits grouped by patient, stratified by PDAC; dataset.json with the PANORAMA class names, mask labels,
      exclusions and source

Usage:
    glovita_preprocess panorama extract --raw_dir RAW
    glovita_preprocess panorama preprocess --raw_dir RAW --out_dir OUT --spacings 1mm median --num_workers 6 --mem_budget_gb 20
    glovita_preprocess panorama derive roi_crop --src OUT/PANORAMA_1mm --dst OUT/PANORAMA_1mm_pancreas192
    glovita_preprocess panorama derive resize   --src OUT/PANORAMA_1mm --dst OUT/PANORAMA_1mm_downsampled192
"""

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # generic_3d next to this file

import pandas as pd  # noqa: E402

from generic_3d import (  # noqa: E402
    DeriveConfig,
    Preprocess3dConfig,
    add_derive_arguments,
    add_run_arguments,
    derive,
    derive_kwargs,
    preprocess,
    run_kwargs,
)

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
CASE_COLUMNS = ["patient_id", "label", "pdac", "level", "scanner", "patient_age", "patient_sex", "mask_source"]
DERIVED_CASE_COLUMNS = ["patient_id", "label", "pdac"]  # carried into the cases.csv of derived datasets
ROI_LABELS = [MASK_LABELS["pancreas_parenchyma"], MASK_LABELS["pancreatic_duct"]]  # not the lesion: no label leakage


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
# preprocess


def panorama_config(args) -> Preprocess3dConfig:
    def dataset_json(base: dict, name: str, target, labels: dict) -> dict:
        return {
            "name": base["name"],
            "num_classes": 2,
            "subtask": "multiclass",
            "class_names": ["non-PDAC", "PDAC"],
            "num_cases": base["num_cases"],
            "num_pdac": int(sum(labels.values())),
            "modality": "CT (portal-venous)",
            "axis_order": base["axis_order"],
            "orientation": base["orientation"],
            "spacing": base["spacing"],
            "normalization": base["normalization"],
            "resampling": base["resampling"],
            "masks": base["masks"],
            "excluded_levels": [] if args.include_external else list(EXCLUDED_LEVELS),
            "splits": base["splits"],
            "source": "https://panorama.grand-challenge.org (CC BY-NC 4.0)",
        }

    return Preprocess3dConfig(
        name_prefix="PANORAMA",
        orientation=ORIENTATION,
        intensity=["ct"],
        clip_min=HU_MIN,
        max_mask_label=max(MASK_LABELS.values()),
        mask_labels=MASK_LABELS,
        label_column="pdac",
        group_column="patient_id",
        case_columns=CASE_COLUMNS,
        num_classes=2,
        subtask="multiclass",
        class_names=["non-PDAC", "PDAC"],
        dataset_json_fn=dataset_json,
        **run_kwargs(args),
    )


def panorama_derive_config(args) -> DeriveConfig:
    def dataset_json(meta: dict, labels: dict) -> dict:
        if "num_pdac" in meta:
            meta["num_pdac"] = int(sum(int(v) for v in labels.values()))
        return meta

    return DeriveConfig(
        roi_labels=args.roi_labels,
        lesion_label=MASK_LABELS["pdac_lesion"],
        case_columns=DERIVED_CASE_COLUMNS,
        dataset_json_fn=dataset_json,
        **derive_kwargs(args),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    for stage in ("extract", "preprocess"):
        p = sub.add_parser(stage)
        p.add_argument("--raw_dir", required=True, help="Folder with zips/, panorama_labels/ and (after extract) images/")
        p.add_argument("--include_external", action="store_true", help="Keep the MSD and NIH cases")

    sub.choices["extract"].add_argument("--zips", nargs="*", default=None, help="Only these zip names (default: all batch_*.zip)")

    p = sub.choices["preprocess"]
    add_run_arguments(p)
    p.set_defaults(spacings=["1mm", "median"])

    p = sub.add_parser("derive")
    add_derive_arguments(p)
    p.add_argument("--roi_labels", type=int, nargs="+", default=ROI_LABELS, help="roi_crop: mask labels centring the crop")
    args = ap.parse_args()

    if args.stage == "extract":
        extract(Path(args.raw_dir), args.include_external, args.zips)
    elif args.stage == "derive":
        derive(panorama_derive_config(args))
    else:
        preprocess(load_cases(Path(args.raw_dir), args.include_external), panorama_config(args))


if __name__ == "__main__":
    main()
