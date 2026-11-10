import torch

from glovita.datasets.split_image_dataset import SplitFileImageDataset


class ZooScanNetData(SplitFileImageDataset):
    """ZooScanNet dataset loader.

    Folder layout:
        root/
          images/
            Copepoda/
              img1.jpg
              img2.jpg
            Medusae/
              ...
          labels.json       {"Copepoda/img1.jpg": 0, ...}
          splits.json       {"train":[...], "val":[...], "test":[...]} or per-fold splits

    The number of classes depends on the helper's filtering (see class_map.json); set
    data.num_classes to match it (the default config assumes 20).
    """

    default_allowed_exts = (".jpeg", ".jpg", ".png", ".tif", ".tiff")


if __name__ == '__main__':
    import os
    from torch.utils.data import DataLoader
    from glovita.augmentation.policies.dataset_specific.zooscannet import build_test_transform, build_train_transform

    # Get DATA_ROOT from environment or use default
    data_root = os.environ.get("DATA_ROOT", "./data")

    print("="*80)
    print("Testing ZooScanNet Dataset")
    print(f"Using DATA_ROOT: {data_root}")
    print("="*80)

    # Build augmentation transforms
    train_aug = build_train_transform()
    val_aug = build_test_transform()

    # Test train set with augmentations
    print("\n[Train Set with Augmentations]")
    train_ds = ZooScanNetData(root=f"{data_root}/ZooScanNet", split="train", transform=train_aug)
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
    val_ds = ZooScanNetData(root=f"{data_root}/ZooScanNet", split="val", transform=val_aug)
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
    print("✓ ZooScanNet Dataset test completed successfully!")
    print("="*80)
