import torch

from glovita.datasets.split_image_dataset import SplitFileImageDataset


class RxRx1Data(SplitFileImageDataset):
    """RxRx1 dataset loader.

    RxRx1 images are stored in a hierarchical structure:
    images/experiment/Plate{plate}/well_s{site}.png
    Example: images/HEPG2-01/Plate1/B02_s1.png

    Site IDs in metadata: "HEPG2-01_1_B02_1" (experiment_plate_well_site)
    Image path: images/HEPG2-01/Plate1/B02_s1.png

    ``channel`` is unused and kept for API compatibility.
    """

    def __init__(self, root, split, transform=None, channel=1, **kwargs):
        self.channel = channel
        super().__init__(root, split, transform, **kwargs)
        self.site_ids = self.img_files

    def _resolve_path(self, sample_id):
        parts = sample_id.split("_")
        if len(parts) < 4:
            if self.strict:
                raise ValueError(f"Invalid site_id format: '{sample_id}'")
            return None
        experiment, plate, well, site = parts[:4]
        path = self.img_dir / experiment / f"Plate{plate}" / f"{well}_s{site}.png"
        return path if path.is_file() else None


if __name__ == '__main__':
    import os
    from torch.utils.data import DataLoader
    from glovita.augmentation.policies.dataset_specific.rxrx1 import build_test_transform, build_train_transform

    # Get DATA_ROOT from environment or use default
    data_root = os.environ.get("DATA_ROOT", "./data")

    print("="*80)
    print("Testing RxRx1 Dataset")
    print(f"Using DATA_ROOT: {data_root}")
    print("="*80)

    # Build augmentation transforms
    train_aug = build_train_transform()
    val_aug = build_test_transform()

    # Test train set with augmentations
    print("\n[Train Set with Augmentations]")
    train_ds = RxRx1Data(root=f"{data_root}/RxRx1", split="train", transform=train_aug)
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
    val_ds = RxRx1Data(root=f"{data_root}/RxRx1", split="val", transform=val_aug)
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
    print("✓ RxRx1 Dataset test completed successfully!")
    print("="*80)
