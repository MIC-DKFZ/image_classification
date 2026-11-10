"""CIFAR-10/100 policies.

The native policies (`baseline`, `baseline_cutout`, `autoaugment`,
`randaugment`, `albumentations` and the `default` test policy) work at the
native 32 px. When `image_size` differs from 32 (e.g. set by a pretrained
encoder's preprocessing defaults), images are first resized to `image_size`
and the crop padding and the default cutout size are scaled along, so train
and test inputs keep matching sizes.
"""
from __future__ import annotations

import albumentations as A
import torchvision.transforms as transforms

from glovita.augmentation.policies.metadata import TrainPolicySpec
from glovita.augmentation.policies.two_dim.defaults import albumentations_pipeline
from glovita.augmentation.policies.two_dim.normalization import ChannelAwareNormalize, EnsurePILImage
from glovita.augmentation.policies.two_dim.randaugment import CIFAR10Policy, Cutout, RandAugment

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)
NATIVE_SIZE = 32
NATIVE_PADDING = 4


def _upscale(image_size: int) -> list:
    return [] if image_size == NATIVE_SIZE else [transforms.Resize((image_size, image_size))]


def _padding(image_size: int) -> int:
    return max(1, int(round(NATIVE_PADDING * image_size / NATIVE_SIZE)))


def _cutout_size(cutout_size: int | None, image_size: int) -> int:
    return cutout_size if cutout_size is not None else max(1, image_size // 2)


def build_baseline_transform(
    *,
    image_size: int = NATIVE_SIZE,
    mean: tuple[float, ...] = MEAN,
    std: tuple[float, ...] = STD,
):
    return transforms.Compose(
        [
            EnsurePILImage("cifar"),
            *_upscale(image_size),
            transforms.RandomCrop(image_size, padding=_padding(image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            ChannelAwareNormalize(mean, std),
        ]
    )


def build_baseline_cutout_transform(
    *,
    image_size: int = NATIVE_SIZE,
    cutout_size: int | None = None,
    mean: tuple[float, ...] = MEAN,
    std: tuple[float, ...] = STD,
):
    return transforms.Compose(
        [
            EnsurePILImage("cifar"),
            *_upscale(image_size),
            transforms.RandomCrop(image_size, padding=_padding(image_size)),
            transforms.RandomHorizontalFlip(),
            Cutout(size=_cutout_size(cutout_size, image_size)),
            transforms.ToTensor(),
            ChannelAwareNormalize(mean, std),
        ]
    )


def build_autoaugment_transform(
    *,
    image_size: int = NATIVE_SIZE,
    cutout_size: int | None = None,
    mean: tuple[float, ...] = MEAN,
    std: tuple[float, ...] = STD,
):
    return transforms.Compose(
        [
            EnsurePILImage("cifar"),
            *_upscale(image_size),
            transforms.RandomCrop(image_size, padding=_padding(image_size)),
            transforms.RandomHorizontalFlip(),
            CIFAR10Policy(),
            Cutout(size=_cutout_size(cutout_size, image_size)),
            transforms.ToTensor(),
            ChannelAwareNormalize(mean, std),
        ]
    )


def build_train_transform(
    *,
    image_size: int = NATIVE_SIZE,
    cutout_size: int | None = None,
    mean: tuple[float, ...] = MEAN,
    std: tuple[float, ...] = STD,
):
    return transforms.Compose(
        [
            EnsurePILImage("cifar"),
            *_upscale(image_size),
            transforms.RandomCrop(image_size, padding=_padding(image_size)),
            transforms.RandomHorizontalFlip(),
            RandAugment(),
            Cutout(size=_cutout_size(cutout_size, image_size)),
            transforms.ToTensor(),
            ChannelAwareNormalize(mean, std),
        ]
    )


def build_album_augment_transform(
    *,
    image_size: int = NATIVE_SIZE,
    mean: tuple[float, ...] = MEAN,
    std: tuple[float, ...] = STD,
):
    padded_size = image_size + _padding(image_size)
    upscale = [] if image_size == NATIVE_SIZE else [A.Resize(height=image_size, width=image_size)]
    return albumentations_pipeline(
        [
            *upscale,
            A.InvertImg(p=0.2),
            A.PadIfNeeded(min_height=padded_size, min_width=padded_size, border_mode=4, p=0.2),
            A.RandomCrop(height=image_size, width=image_size, p=1.0),
            A.HorizontalFlip(p=0.2),
            A.RandomBrightnessContrast(p=0.2),
            A.Affine(
                translate_percent={"x": (-0.2, 0.2), "y": (-0.2, 0.2)},
                interpolation=1,
                border_mode=4,
                p=0.2,
            ),
            A.Equalize(p=0.2, mode="cv", by_channels=True),
            A.Solarize(p=0.2, threshold_range=(0.5, 0.5)),
        ],
        mean=mean,
        std=std,
    )


def build_test_transform(
    *,
    image_size: int = NATIVE_SIZE,
    mean: tuple[float, ...] = MEAN,
    std: tuple[float, ...] = STD,
):
    return transforms.Compose(
        [
            EnsurePILImage("cifar"),
            *_upscale(image_size),
            transforms.ToTensor(),
            ChannelAwareNormalize(mean, std),
        ]
    )


def build_train_transform_dino(
    *,
    image_size: int = 224,
    mean: tuple[float, ...] = MEAN,
    std: tuple[float, ...] = STD,
):
    return transforms.Compose(
        [
            EnsurePILImage("cifar"),
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            RandAugment(),
            transforms.ToTensor(),
            ChannelAwareNormalize(mean, std),
        ]
    )


def build_test_transform_dino(
    *,
    image_size: int = 224,
    mean: tuple[float, ...] = MEAN,
    std: tuple[float, ...] = STD,
):
    return transforms.Compose(
        [
            EnsurePILImage("cifar"),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            ChannelAwareNormalize(mean, std),
        ]
    )


SPATIAL_DIM = 2
TRAIN_POLICIES = {
    "baseline": TrainPolicySpec(build_baseline_transform),
    "baseline_cutout": TrainPolicySpec(build_baseline_cutout_transform),
    "autoaugment": TrainPolicySpec(build_autoaugment_transform),
    "randaugment": TrainPolicySpec(build_train_transform),
    "albumentations": TrainPolicySpec(build_album_augment_transform),
    "dino": TrainPolicySpec(build_train_transform_dino, {"image_size": 224}),
}
TEST_POLICIES = {
    "default": build_test_transform,
    "dino": build_test_transform_dino,
}
