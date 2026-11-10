"""AID policies: crop a large region (`crop_size`) of an image resized to
`resize_size`, then resize the crop to the model input size `image_size`.

`resize_size` and `crop_size` belong to the policy: an encoder only sets
`image_size` (its preprocessing resize describes its own crop ratio and is
ignored here). An explicit `resize_size` without `crop_size` keeps the policy's
crop ratio (600 / 640); `crop_size > resize_size` raises at build time.
"""
from __future__ import annotations

import albumentations as A
import cv2

from glovita.augmentation.policies.metadata import TrainPolicySpec
from glovita.augmentation.policies.two_dim import defaults as defaults_2d


def _check_sizes(resize_size: int, crop_size: int) -> None:
    if crop_size > resize_size:
        raise ValueError(f"AID policy: crop_size={crop_size} must not exceed resize_size={resize_size}.")


def build_train_transform(
    *,
    image_size: int = 224,
    resize_size: int = 640,
    crop_size: int = 600,
    mean: tuple[float, ...] = defaults_2d.IMAGENET_MEAN,
    std: tuple[float, ...] = defaults_2d.IMAGENET_STD,
):
    _check_sizes(resize_size, crop_size)
    return defaults_2d.albumentations_pipeline(
        [
            A.SmallestMaxSize(max_size=resize_size),
            A.RandomCrop(height=crop_size, width=crop_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=(-180, 180), border_mode=cv2.BORDER_REFLECT, p=0.5),
            defaults_2d.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.0,
                p=0.5,
            ),
            A.Resize(height=image_size, width=image_size),
        ],
        mean=mean,
        std=std,
    )


def build_test_transform(
    *,
    image_size: int = 224,
    resize_size: int = 640,
    crop_size: int = 600,
    mean: tuple[float, ...] = defaults_2d.IMAGENET_MEAN,
    std: tuple[float, ...] = defaults_2d.IMAGENET_STD,
):
    _check_sizes(resize_size, crop_size)
    return defaults_2d.albumentations_pipeline(
        [
            A.SmallestMaxSize(max_size=resize_size),
            A.CenterCrop(height=crop_size, width=crop_size),
            A.Resize(height=image_size, width=image_size),
        ],
        mean=mean,
        std=std,
    )


SPATIAL_DIM = 2
TRAIN_POLICIES = {
    "aid_large_crop": TrainPolicySpec(
        build_train_transform,
        {"image_size": 224, "resize_size": 640, "crop_size": 600},
    ),
}
TEST_POLICIES = {
    "default": build_test_transform,
}
