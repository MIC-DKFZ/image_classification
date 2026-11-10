import torch

from glovita.datasets.split_image_dataset import SplitFileImageDataset


FINDINGS = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
)


class ChestXray14Data(SplitFileImageDataset):
    """ChestXray14 (NIH) multilabel loader: 14 findings, "No Finding" is all zeros.

    Folder layout (written by helpers/chestxray14_split.py):
        root/
          images/
            00000001_000.png
            ...
          labels.json       {"00000001_000.png": [0, 1, 0, ...], ...}   multi-hot over FINDINGS
          splits.json       {"train":[...], "val":[...], "test":[...]}  patient-disjoint

    Targets are int64 multi-hot tensors of length 14 (the trainer casts them to float for BCE).
    """

    multilabel = True

    def _convert_label(self, raw_label, sample_id):
        if not isinstance(raw_label, list) or len(raw_label) != len(FINDINGS):
            raise ValueError(
                f"Label of {sample_id!r} must be a multi-hot list of {len(FINDINGS)} findings, got {raw_label!r}. "
                "Regenerate labels.json with glovita.datasets.helpers.chestxray14_split."
            )
        return [int(v) for v in raw_label]


if __name__ == '__main__':
    import os
    from torch.utils.data import DataLoader
    from glovita.augmentation.policies.dataset_specific.chestxray14 import build_test_transform, build_train_transform

    # Get DATA_ROOT from environment or use default
    data_root = os.environ.get("DATA_ROOT", "./data")

    print("="*80)
    print("Testing ChestXray14 Dataset")
    print(f"Using DATA_ROOT: {data_root}")
    print("="*80)

    # Build augmentation transforms
    train_aug = build_train_transform()
    val_aug = build_test_transform()

    # Test train set with augmentations
    print("\n[Train Set with Augmentations]")
    train_ds = ChestXray14Data(root=f"{data_root}/ChestXray14", split="train", transform=train_aug)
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
    val_ds = ChestXray14Data(root=f"{data_root}/ChestXray14", split="val", transform=val_aug)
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
    print("✓ ChestXray14 Dataset test completed successfully!")
    print("="*80)
