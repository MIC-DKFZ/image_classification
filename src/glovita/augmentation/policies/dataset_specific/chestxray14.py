"""ChestXray14 policies.

The dataset-specific train policy keeps augmentations anatomically plausible
for frontal chest X-rays: no vertical flips, small rotations (+-10 deg), mild
scale/shift and brightness/contrast changes. Horizontal flips are kept (common
practice for the 14 ChestXray14 findings, none of which is lateralized).
"""
from __future__ import annotations

import albumentations as A
import cv2

from glovita.augmentation.policies.metadata import TrainPolicySpec
from glovita.augmentation.policies.two_dim import defaults as defaults_2d


def build_train_transform(
    *,
    image_size: int = 224,
    resize_size: int = 256,
    mean: tuple[float, ...] = defaults_2d.IMAGENET_MEAN,
    std: tuple[float, ...] = defaults_2d.IMAGENET_STD,
):
    return defaults_2d.albumentations_pipeline(
        [
            A.SmallestMaxSize(max_size=resize_size),
            A.RandomCrop(height=image_size, width=image_size),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=(-10, 10),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.5,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
        ],
        mean=mean,
        std=std,
    )


def build_test_transform(
    *,
    image_size: int = 224,
    resize_size: int = 256,
    mean: tuple[float, ...] = defaults_2d.IMAGENET_MEAN,
    std: tuple[float, ...] = defaults_2d.IMAGENET_STD,
):
    return defaults_2d.build_test_transform(
        image_size=image_size,
        resize_size=resize_size,
        mean=mean,
        std=std,
    )


SPATIAL_DIM = 2
TRAIN_POLICIES = {
    "dataset_specific": TrainPolicySpec(
        build_train_transform,
        {"image_size": 224, "resize_size": 256},
    ),
}
TEST_POLICIES: dict[str, object] = {}
