import os

import pandas as pd
import torch

from glovita.datasets.split_image_dataset import SplitFileImageDataset


class EyePACSData(SplitFileImageDataset):
    """EyePACS / Kaggle DR dataset with a minimal splits.json.

    Folder layout (example):
        root/
          train/              (images)
          trainLabels.csv     columns image, level
          splits.json         {"train":[...], "val":[...], "test":[...]} or per-fold splits

    Ids may be stored as "10_left" or "10_left.jpeg"; labels are keyed by the stem.
    """

    default_images_dir = "train"
    default_allowed_exts = (".jpeg", ".jpg", ".png", ".tif", ".tiff")

    def __init__(self, root, split, transform=None, labels_file="trainLabels.csv", image_col="image", label_col="level", **kwargs):
        self.image_col = image_col
        self.label_col = label_col
        super().__init__(root, split, transform, labels_file=labels_file, **kwargs)

    def _load_label_map(self, labels_path):
        df = pd.read_csv(labels_path)
        if self.image_col not in df.columns or self.label_col not in df.columns:
            raise ValueError(f"{labels_path} must contain columns '{self.image_col}' and '{self.label_col}'")
        df = df[[self.image_col, self.label_col]].dropna().copy()
        return dict(zip(df[self.image_col].astype(str), df[self.label_col].astype(int)))

    def _label_key(self, sample_id):
        return os.path.splitext(sample_id)[0]

    def _resolve_path(self, sample_id):
        return self._resolve_with_extensions(sample_id)


if __name__ == '__main__':
    import os
    from torch.utils.data import DataLoader
    from glovita.augmentation.policies.dataset_specific.diabetic_retina import build_test_transform, build_train_transform

    # Get DATA_ROOT from environment or use default
    data_root = os.environ.get("DATA_ROOT", "./data")

    print("="*80)
    print("Testing DiabeticRetinopathy Dataset")
    print(f"Using DATA_ROOT: {data_root}")
    print("="*80)

    # Build augmentation transforms
    train_aug = build_train_transform()
    val_aug = build_test_transform()

    # Test train set with augmentations
    print("\n[Train Set with Augmentations]")
    train_ds = EyePACSData(root=f"{data_root}/DiabeticRetinopathy", split="train", transform=train_aug)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2)

    print(f"Total train samples: {len(train_ds)}")
    for batch_idx, (imgs, labels) in enumerate(train_loader):
        if batch_idx >= 2:  # Test 2 batches
            break
        print(f"\nBatch {batch_idx + 1}:")
        print(f"  Images: {imgs.shape}, dtype={imgs.dtype}, min={imgs.min().item():.3f}, max={imgs.max().item():.3f}")
        print(f"  Labels: {labels.shape}, dtype={labels.dtype}")
        print(f"  Unique labels: {torch.unique(labels).tolist()}")

    # Test val set with augmentations
    print("\n[Val Set with Augmentations]")
    val_ds = EyePACSData(root=f"{data_root}/DiabeticRetinopathy", split="val", transform=val_aug)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2)

    print(f"Total val samples: {len(val_ds)}")
    for batch_idx, (imgs, labels) in enumerate(val_loader):
        if batch_idx >= 2:  # Test 2 batches
            break
        print(f"\nBatch {batch_idx + 1}:")
        print(f"  Images: {imgs.shape}, dtype={imgs.dtype}, min={imgs.min().item():.3f}, max={imgs.max().item():.3f}")
        print(f"  Labels: {labels.shape}, dtype={labels.dtype}")
        print(f"  Unique labels: {torch.unique(labels).tolist()}")

    print("\n" + "="*80)
    print("✓ DiabeticRetinopathy Dataset test completed successfully!")
    print("="*80)
