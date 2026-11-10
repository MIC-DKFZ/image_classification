#!/usr/bin/env python3
"""
Create splits.json for PCam dataset.

PCam has H5 files that need to be extracted first:
- camelyonpatch_level_2_split_train_x.h5 (images)
- camelyonpatch_level_2_split_train_y.h5 (labels)
- camelyonpatch_level_2_split_valid_x.h5
- camelyonpatch_level_2_split_valid_y.h5
- camelyonpatch_level_2_split_test_x.h5.gz (needs unzipping)
- camelyonpatch_level_2_split_test_y.h5.gz (needs unzipping)

This script extracts the images from the H5 files and keeps PCam's official splits
(train -> "train", valid -> "val", test -> "test"). The official splits are disjoint by
whole-slide image, so patches of one slide never appear in two splits; re-splitting per
patch would leak slides between train and test.

With --skip_extraction the images already in images/ are reused; their labels are read
from the y H5 files (or, without them, from an existing labels.json).
"""

import argparse
import json
from pathlib import Path
import numpy as np
import h5py
from PIL import Image
from tqdm import tqdm

# official PCam split file prefix -> our split name
OFFICIAL_SPLITS = {"train": "train", "valid": "val", "test": "test"}


def extract_h5_to_images(h5_path, y_h5_path, output_dir, prefix):
    """Extract images from H5 file and save as PNG files."""
    print(f"Extracting {h5_path}...")

    with h5py.File(h5_path, 'r') as f_x, h5py.File(y_h5_path, 'r') as f_y:
        images = f_x['x'][:]  # Shape: (N, 96, 96, 3)
        labels = f_y['y'][:, 0, 0, 0]  # Shape: (N, 1, 1, 1) -> (N,)

        image_ids = []
        image_labels = []

        output_dir.mkdir(parents=True, exist_ok=True)

        for idx in tqdm(range(len(images))):
            img_array = images[idx]  # (96, 96, 3)
            label = int(labels[idx])

            img_name = f"{prefix}_{idx:06d}.png"
            img_path = output_dir / img_name

            img = Image.fromarray(img_array)
            img.save(img_path)

            image_ids.append(img_name)
            image_labels.append(label)

    return image_ids, image_labels


def read_h5_labels(y_h5_path, prefix):
    """Image ids and labels of one official split without extracting the images."""
    with h5py.File(y_h5_path, "r") as f_y:
        labels = f_y["y"][:, 0, 0, 0]
    return [f"{prefix}_{idx:06d}.png" for idx in range(len(labels))], [int(v) for v in labels]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Dataset root (contains pcamv1/ folder)")
    ap.add_argument("--pcam_dir", default="pcamv1", help="PCam folder with H5 files")
    ap.add_argument("--images_dir", default="images", help="Output images folder")
    ap.add_argument("--out_json", default="splits.json", help="Output splits file")
    ap.add_argument("--out_labels", default="labels.json", help="Output labels file")
    ap.add_argument("--skip_extraction", action="store_true", help="Reuse images extracted by an earlier run")
    args = ap.parse_args()

    root = Path(args.root)
    pcam_dir = root / args.pcam_dir
    images_dir = root / args.images_dir
    labels_path = root / args.out_labels
    previous_labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}

    splits_out = {}
    labels_dict = {}
    for prefix, split in OFFICIAL_SPLITS.items():
        x_path = pcam_dir / f"camelyonpatch_level_2_split_{prefix}_x.h5"
        y_path = pcam_dir / f"camelyonpatch_level_2_split_{prefix}_y.h5"
        if not args.skip_extraction:
            if not (x_path.exists() and y_path.exists()):
                print(f"Warning: {x_path.name} / {y_path.name} not found (unzip the .h5.gz files first); no {split} split.")
                continue
            ids, labels = extract_h5_to_images(x_path, y_path, images_dir, prefix)
        elif y_path.exists():
            ids, labels = read_h5_labels(y_path, prefix)
        else:
            ids = sorted(p.name for p in images_dir.glob(f"{prefix}_*.png"))
            missing = [i for i in ids if i not in previous_labels]
            if missing:
                raise FileNotFoundError(
                    f"--skip_extraction: {len(missing)} {prefix} images have no label (no {y_path.name} and not in "
                    f"{labels_path}), e.g. {missing[:3]}"
                )
            labels = [int(previous_labels[i]) for i in ids]
        missing_images = [i for i in ids if not (images_dir / i).is_file()]
        if missing_images:
            raise FileNotFoundError(f"{len(missing_images)} {prefix} images missing under {images_dir}, e.g. {missing_images[:3]}")
        if not ids:
            continue
        splits_out[split] = ids
        labels_dict.update(zip(ids, labels))

    if "train" not in splits_out or "val" not in splits_out:
        raise FileNotFoundError(f"PCam train and valid H5 files are required under {pcam_dir}.")

    splits_path = root / args.out_json
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits_out, f, indent=2)
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels_dict, f, indent=2)

    # Save class mapping (binary classification)
    class_map = {"tumor": 1, "normal": 0}
    class_map_path = root / "class_map.json"
    with open(class_map_path, "w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2)

    print(f"Wrote {splits_path}")
    print(f"Wrote {labels_path}")
    print(f"Wrote {class_map_path}")
    for split, ids in splits_out.items():
        positives = sum(labels_dict[i] for i in ids)
        print(f"{split}: {len(ids)} images, {positives} tumor")


if __name__ == "__main__":
    main()
