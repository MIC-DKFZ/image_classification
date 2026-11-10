#!/usr/bin/env python3
"""
Create splits.json and labels.json for the ChestXray14 dataset.

Labels are multi-hot lists over the 14 findings in
``glovita.datasets.chestxray14.FINDINGS`` (alphabetical); "No Finding" is all zeros.
Splits are patient-level (no patient in two splits), stratified by each patient's
most frequent finding combination where possible.
"""

import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

from glovita.datasets.chestxray14 import FINDINGS


def extract_patient_id(image_name: str) -> str:
    """Extract patient ID from image name (e.g., '00000001_000.png' -> '00000001')"""
    return image_name.split("_")[0]


def parse_finding_labels(finding_str: str) -> list[int]:
    """
    Multi-hot vector over FINDINGS from an NIH "Finding Labels" string.
    Multi-label format: "Cardiomegaly|Emphysema"
    Single finding: "Cardiomegaly"
    No finding: "No Finding" -> all zeros
    """
    findings = {f.strip() for f in str(finding_str).split("|") if f.strip()}
    findings.discard("No Finding")
    unknown = findings - set(FINDINGS)
    if unknown:
        raise ValueError(f"Unknown findings {sorted(unknown)} in {finding_str!r}; expected {FINDINGS}.")
    return [int(name in findings) for name in FINDINGS]


def _stratified_or_grouped_split(frame, test_size, seed, min_stratum=10):
    """Split a per-patient frame stratified by patient_key (rare keys pooled); random split if that fails."""
    keys = frame["patient_key"]
    counts = keys.map(keys.value_counts())
    y = np.where(counts >= min_stratum, keys.to_numpy(), "rare")
    try:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(np.zeros(len(y)), y))
    except ValueError:
        splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(np.zeros(len(y))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Dataset root")
    ap.add_argument("--csv_file", default="Data_Entry_2017_v2020.csv")
    ap.add_argument("--out_json", default="splits.json", help="Output splits file")
    ap.add_argument("--out_labels", default="labels.json", help="Output labels file")
    ap.add_argument("--train_frac", type=float, default=0.6)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not np.isclose(args.train_frac + args.val_frac + args.test_frac, 1.0):
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0")

    root = Path(args.root)
    csv_path = root / args.csv_file

    # Load data
    df = pd.read_csv(csv_path)
    df = df[["Image Index", "Finding Labels", "Patient ID"]].copy()
    df = df.dropna()

    # Multi-hot labels over the 14 findings
    df["label"] = df["Finding Labels"].apply(parse_finding_labels)
    class_to_idx = {finding: idx for idx, finding in enumerate(FINDINGS)}

    # Patient-level stratification key: the patient's most frequent finding combination
    df["label_key"] = df["label"].apply(lambda v: "".join(map(str, v)))
    patient_df = df.groupby("Patient ID")["label_key"].agg(lambda x: x.mode().iloc[0]).reset_index()
    patient_df.columns = ["patient_id", "patient_key"]

    trainval_idx, test_idx = _stratified_or_grouped_split(patient_df, args.test_frac, args.seed)
    trainval_patients = patient_df.iloc[trainval_idx]
    test_patients = patient_df.iloc[test_idx]

    # Split train vs val
    val_rel = args.val_frac / (args.train_frac + args.val_frac)
    train_idx, val_idx = _stratified_or_grouped_split(trainval_patients, val_rel, args.seed + 1)

    train_patients = trainval_patients.iloc[train_idx]
    val_patients = trainval_patients.iloc[val_idx]

    # Get image IDs for each split
    train_patient_ids = set(train_patients["patient_id"])
    val_patient_ids = set(val_patients["patient_id"])
    test_patient_ids = set(test_patients["patient_id"])

    # Verify no patient overlap
    assert train_patient_ids.isdisjoint(val_patient_ids)
    assert train_patient_ids.isdisjoint(test_patient_ids)
    assert val_patient_ids.isdisjoint(test_patient_ids)

    train_images = df[df["Patient ID"].isin(train_patient_ids)]["Image Index"].tolist()
    val_images = df[df["Patient ID"].isin(val_patient_ids)]["Image Index"].tolist()
    test_images = df[df["Patient ID"].isin(test_patient_ids)]["Image Index"].tolist()

    # Create labels dict
    labels_dict = {name: [int(v) for v in label] for name, label in zip(df["Image Index"], df["label"])}

    # Save splits
    splits_out = {"train": train_images, "val": val_images, "test": test_images}
    splits_path = root / args.out_json
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits_out, f, indent=2)

    # Save labels
    labels_path = root / args.out_labels
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels_dict, f, indent=2)

    # Save class mapping
    class_map_path = root / "class_map.json"
    with open(class_map_path, "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)

    print(f"Wrote {splits_path}")
    print(f"Wrote {labels_path}")
    print(f"Wrote {class_map_path}")
    print(f"train: patients={len(train_patient_ids)}, images={len(train_images)}")
    print(f"val:   patients={len(val_patient_ids)}, images={len(val_images)}")
    print(f"test:  patients={len(test_patient_ids)}, images={len(test_images)}")
    print(f"Number of findings (multilabel classes): {len(class_to_idx)}")


if __name__ == "__main__":
    main()
