"""Shared 3D policies (batchgeneratorsv2, nnU-Net style).

Assumptions and shared kwargs:

- Input is a channel-first float volume (C, X, Y, Z) that is already
  intensity-normalized (z-scored per channel, as nnU-Net does). Noise variances,
  brightness/contrast ranges and the zero padding of out-of-volume regions are
  tuned for z-scored data; the policies take no `mean`/`std`.
- `patch_size`: output shape. Train policies take a random crop of this size
  (volumes smaller than the patch are padded); the test policies take a center
  crop/pad. Without `patch_size`, train policies use 128^3 and
  `shared_default_3d` returns the volume unchanged.
- `mirror_axes`: spatial axes (0, 1, 2) that may be flipped. Mirroring swaps
  left and right; restrict it (e.g. `mirror_axes=[0, 1]`, or `[]`) when labels
  depend on laterality.
- `spacing` / `anisotropy_threshold` / `rotation_axes`: when the data is
  anisotropic (max/min of `spacing` above the threshold, or, without
  `spacing`, max/min of `patch_size` above it, as nnU-Net's
  do_dummy_2D_data_aug), rotations and scaling are restricted to the in-plane
  axes and low-resolution simulation leaves the low-resolution axis alone.
  `rotation_axes` sets the axes rotated around explicitly. For
  `generic_3d_dataset`, `spacing` defaults to the dataset's spacing
  (`glovita.datasets.generic_3d_dataset.dataset_spacing`).
- `padding_mode_image` / `padding_value_image`: how regions outside the volume
  are filled ("zeros", "constant" with `padding_value_image`, "border",
  "reflection"). A nonzero `padding_value_image` implies "constant".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from glovita.augmentation.policies.adapters import BatchgeneratorsTransformAdapter
from glovita.augmentation.policies.metadata import TrainPolicySpec

DEFAULT_PATCH_SIZE = (128, 128, 128)
ANISOTROPY_THRESHOLD = 3.0


def _as_tuple3(patch_size: Sequence[int] | None) -> tuple[int, int, int]:
    if patch_size is None:
        return DEFAULT_PATCH_SIZE
    patch_size = tuple(int(v) for v in patch_size)
    if len(patch_size) != 3:
        raise ValueError(
            f"Expected a 3D patch_size, got {patch_size!r}. 3D augmentation policies need "
            "data.augmentation.patch_size with three entries."
        )
    return patch_size


def _compose(transforms):
    from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms

    return BatchgeneratorsTransformAdapter(ComposeTransforms(transforms))


@dataclass(frozen=True)
class _Geometry:
    """Spatial augmentation settings shared by all 3D train policies."""

    patch_size: tuple[int, int, int]
    mirror_axes: tuple[int, ...]
    rotation_axes: tuple[int, ...]
    low_res_axis: int | None
    padding_mode_image: str
    padding_value_image: float


def _low_resolution_axis(
    patch_size: tuple[int, int, int],
    spacing: Sequence[float] | None,
    threshold: float,
) -> int | None:
    if spacing is not None:
        spacing = tuple(float(v) for v in spacing)
        if len(spacing) != 3:
            raise ValueError(f"Expected a 3D spacing, got {spacing!r}")
        if max(spacing) / min(spacing) > threshold:
            return int(np.argmax(spacing))
        return None
    if max(patch_size) / min(patch_size) > threshold:
        return int(np.argmin(patch_size))
    return None


def _geometry(
    *,
    patch_size,
    mirror_axes,
    rotation_axes,
    spacing,
    anisotropy_threshold,
    padding_mode_image,
    padding_value_image,
) -> _Geometry:
    patch_size = _as_tuple3(patch_size)
    low_res_axis = _low_resolution_axis(patch_size, spacing, anisotropy_threshold)
    if rotation_axes is None:
        # rotating around the low-resolution axis keeps the rotation in-plane
        rotation_axes = (0, 1, 2) if low_res_axis is None else (low_res_axis,)
    for name, axes in (("mirror_axes", mirror_axes or ()), ("rotation_axes", rotation_axes)):
        if any(int(axis) not in (0, 1, 2) for axis in axes):
            raise ValueError(f"{name} must contain spatial axes 0, 1 or 2, got {tuple(axes)!r}")
    if padding_value_image and padding_mode_image == "zeros":
        padding_mode_image = "constant"
    return _Geometry(
        patch_size=patch_size,
        mirror_axes=tuple(int(axis) for axis in (mirror_axes or ())),
        rotation_axes=tuple(int(axis) for axis in rotation_axes),
        low_res_axis=low_res_axis,
        padding_mode_image=padding_mode_image,
        padding_value_image=float(padding_value_image),
    )


class _AxisRestrictedRange:
    """Rotation-angle sampler that only rotates around `axes` (picklable for DataLoader workers)."""

    def __init__(self, value_range: tuple[float, float], axes: tuple[int, ...]) -> None:
        self.value_range = value_range
        self.axes = axes

    def __call__(self, image=None, dim=None, **kwargs):
        if dim is not None and dim not in self.axes:
            return 0.0
        return float(np.random.uniform(*self.value_range))


class _InPlaneScaling:
    """Isotropic in-plane scaling factor that leaves `fixed_axis` unscaled.

    SpatialTransform samples one factor per axis in axis order; the factor
    drawn for the first in-plane axis is reused for the second.
    """

    def __init__(self, value_range: tuple[float, float], fixed_axis: int) -> None:
        self.value_range = value_range
        self.fixed_axis = fixed_axis
        self._last = 1.0

    def __call__(self, image=None, dim=None, **kwargs):
        if dim == self.fixed_axis:
            return 1.0
        first_in_plane = min(axis for axis in (0, 1, 2) if axis != self.fixed_axis)
        if dim is None or dim == first_in_plane:
            self._last = float(np.random.uniform(*self.value_range))
        return self._last


def _brightnessadditive_localgamma_transform_scale(x, y):
    return np.exp(np.random.uniform(np.log(x[y] // 6), np.log(x[y])))


def _brightness_gradient_additive_max_strength(_x, _y):
    return np.random.uniform(-5, -1) if np.random.uniform() < 0.5 else np.random.uniform(1, 5)


def _tensor_mean(x) -> float:
    # np.mean fails on torch tensors (batchgeneratorsv2 passes the channel tensor)
    return float(x.float().mean())


def _local_gamma_gamma():
    return np.random.uniform(0.01, 0.8) if np.random.uniform() < 0.5 else np.random.uniform(1.5, 4)


def _spatial_transform(
    geometry: _Geometry,
    *,
    rotation_range,
    scaling_range,
    p_rotation,
    p_scaling,
    random_crop=True,
):
    from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform

    patch_size = geometry.patch_size
    rotation = rotation_range
    if p_rotation > 0 and tuple(geometry.rotation_axes) != (0, 1, 2):
        rotation = _AxisRestrictedRange(tuple(rotation_range), geometry.rotation_axes)
    scaling = scaling_range
    p_synchronize_scaling = 1
    if p_scaling > 0 and geometry.low_res_axis is not None:
        scaling = _InPlaneScaling(tuple(scaling_range), geometry.low_res_axis)
        p_synchronize_scaling = 0
    return SpatialTransform(
        patch_size,
        # random crops keep the patch inside the volume
        patch_center_dist_from_border=[p / 2 for p in patch_size] if random_crop else 0,
        random_crop=random_crop,
        p_elastic_deform=0.0,
        p_rotation=p_rotation,
        rotation=rotation,
        p_scaling=p_scaling,
        scaling=scaling,
        p_synchronize_scaling_across_axes=p_synchronize_scaling,
        bg_style_seg_sampling=False,
        padding_mode_image=geometry.padding_mode_image,
        padding_value_image=geometry.padding_value_image,
    )


def _low_resolution_transform(geometry: _Geometry, *, scale, apply_probability):
    from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
    from batchgeneratorsv2.transforms.utils.random import RandomTransform

    return RandomTransform(
        SimulateLowResolutionTransform(
            scale=scale,
            synchronize_channels=False,
            synchronize_axes=True,
            ignore_axes=None if geometry.low_res_axis is None else (geometry.low_res_axis,),
            allowed_channels=None,
            p_per_channel=0.5,
        ),
        apply_probability=apply_probability,
    )


def _mirror(geometry: _Geometry) -> list:
    from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform

    return [MirrorTransform(allowed_axes=geometry.mirror_axes)] if geometry.mirror_axes else []


def _center_crop_or_identity(patch_size, padding_mode_image, padding_value_image):
    if patch_size is None:
        return _compose([])
    geometry = _geometry(
        patch_size=patch_size,
        mirror_axes=(),
        rotation_axes=(0, 1, 2),
        spacing=None,
        anisotropy_threshold=float("inf"),
        padding_mode_image=padding_mode_image,
        padding_value_image=padding_value_image,
    )
    return _compose(
        [
            _spatial_transform(
                geometry,
                rotation_range=(0.0, 0.0),
                scaling_range=(1.0, 1.0),
                p_rotation=0.0,
                p_scaling=0.0,
                random_crop=False,
            )
        ]
    )


def build_level1_train_transform(
    *,
    patch_size: Sequence[int] | None = None,
    padding_mode_image: str = "zeros",
    padding_value_image: float = 0.0,
):
    """No augmentation: random crop/pad to `patch_size` when set, else the volume unchanged."""
    if patch_size is None:
        return _compose([])
    geometry = _geometry(
        patch_size=patch_size,
        mirror_axes=(),
        rotation_axes=(0, 1, 2),
        spacing=None,
        anisotropy_threshold=float("inf"),
        padding_mode_image=padding_mode_image,
        padding_value_image=padding_value_image,
    )
    return _compose(
        [
            _spatial_transform(
                geometry,
                rotation_range=(0.0, 0.0),
                scaling_range=(1.0, 1.0),
                p_rotation=0.0,
                p_scaling=0.0,
            )
        ]
    )


def build_test_transform(
    *,
    patch_size: Sequence[int] | None = None,
    padding_mode_image: str = "zeros",
    padding_value_image: float = 0.0,
):
    """Center crop/pad to `patch_size` when set, else the volume unchanged."""
    return _center_crop_or_identity(patch_size, padding_mode_image, padding_value_image)


def build_level2_train_transform(
    *,
    patch_size: Sequence[int] | None = None,
    mirror_axes: Sequence[int] | None = (0, 1, 2),
    rotation_axes: Sequence[int] | None = None,
    spacing: Sequence[float] | None = None,
    anisotropy_threshold: float = ANISOTROPY_THRESHOLD,
    padding_mode_image: str = "zeros",
    padding_value_image: float = 0.0,
):
    geometry = _geometry(
        patch_size=patch_size,
        mirror_axes=mirror_axes,
        rotation_axes=rotation_axes,
        spacing=spacing,
        anisotropy_threshold=anisotropy_threshold,
        padding_mode_image=padding_mode_image,
        padding_value_image=padding_value_image,
    )
    transforms = [
        _spatial_transform(
            geometry,
            rotation_range=(-0.15, 0.15),
            scaling_range=(0.95, 1.05),
            p_rotation=0.2,
            p_scaling=0.15,
        )
    ]
    transforms.extend(_mirror(geometry))
    return _compose(transforms)


def build_level3_train_transform(
    *,
    patch_size: Sequence[int] | None = None,
    mirror_axes: Sequence[int] | None = (0, 1, 2),
    rotation_axes: Sequence[int] | None = None,
    spacing: Sequence[float] | None = None,
    anisotropy_threshold: float = ANISOTROPY_THRESHOLD,
    padding_mode_image: str = "zeros",
    padding_value_image: float = 0.0,
):
    from batchgeneratorsv2.transforms.intensity.contrast import BGContrast, ContrastTransform
    from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
    from batchgeneratorsv2.transforms.utils.random import RandomTransform

    geometry = _geometry(
        patch_size=patch_size,
        mirror_axes=mirror_axes,
        rotation_axes=rotation_axes,
        spacing=spacing,
        anisotropy_threshold=anisotropy_threshold,
        padding_mode_image=padding_mode_image,
        padding_value_image=padding_value_image,
    )
    transforms = [
        _spatial_transform(
            geometry,
            rotation_range=(-0.25, 0.25),
            scaling_range=(0.9, 1.1),
            p_rotation=0.25,
            p_scaling=0.2,
        ),
        RandomTransform(
            GaussianNoiseTransform(noise_variance=(0, 0.05), p_per_channel=1, synchronize_channels=True),
            apply_probability=0.1,
        ),
        RandomTransform(
            ContrastTransform(
                contrast_range=BGContrast((0.85, 1.15)),
                preserve_range=True,
                synchronize_channels=False,
                p_per_channel=1,
            ),
            apply_probability=0.1,
        ),
    ]
    transforms.extend(_mirror(geometry))
    return _compose(transforms)


def build_level4_train_transform(
    *,
    patch_size: Sequence[int] | None = None,
    mirror_axes: Sequence[int] | None = (0, 1, 2),
    rotation_axes: Sequence[int] | None = None,
    spacing: Sequence[float] | None = None,
    anisotropy_threshold: float = ANISOTROPY_THRESHOLD,
    padding_mode_image: str = "zeros",
    padding_value_image: float = 0.0,
):
    from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
    from batchgeneratorsv2.transforms.intensity.contrast import BGContrast, ContrastTransform
    from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
    from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
    from batchgeneratorsv2.transforms.utils.random import RandomTransform

    geometry = _geometry(
        patch_size=patch_size,
        mirror_axes=mirror_axes,
        rotation_axes=rotation_axes,
        spacing=spacing,
        anisotropy_threshold=anisotropy_threshold,
        padding_mode_image=padding_mode_image,
        padding_value_image=padding_value_image,
    )
    transforms = [
        _spatial_transform(
            geometry,
            rotation_range=(-0.35, 0.35),
            scaling_range=(0.8, 1.2),
            p_rotation=0.3,
            p_scaling=0.25,
        ),
        RandomTransform(
            GaussianNoiseTransform(noise_variance=(0, 0.08), p_per_channel=1, synchronize_channels=True),
            apply_probability=0.12,
        ),
        RandomTransform(
            GaussianBlurTransform(
                blur_sigma=(0.5, 1.0),
                synchronize_channels=False,
                synchronize_axes=False,
                p_per_channel=0.5,
                benchmark=True,
            ),
            apply_probability=0.15,
        ),
        RandomTransform(
            MultiplicativeBrightnessTransform(
                multiplier_range=BGContrast((0.8, 1.2)),
                synchronize_channels=False,
                p_per_channel=1,
            ),
            apply_probability=0.15,
        ),
        RandomTransform(
            ContrastTransform(
                contrast_range=BGContrast((0.8, 1.2)),
                preserve_range=True,
                synchronize_channels=False,
                p_per_channel=1,
            ),
            apply_probability=0.15,
        ),
        _low_resolution_transform(geometry, scale=(0.6, 1.0), apply_probability=0.2),
    ]
    transforms.extend(_mirror(geometry))
    return _compose(transforms)


def build_default_nnunet_train_transform(
    *,
    patch_size: Sequence[int] | None = None,
    mirror_axes: Sequence[int] | None = (0, 1, 2),
    rotation_axes: Sequence[int] | None = None,
    spacing: Sequence[float] | None = None,
    anisotropy_threshold: float = ANISOTROPY_THRESHOLD,
    padding_mode_image: str = "zeros",
    padding_value_image: float = 0.0,
):
    from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
    from batchgeneratorsv2.transforms.intensity.contrast import BGContrast, ContrastTransform
    from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
    from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
    from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
    from batchgeneratorsv2.transforms.utils.random import RandomTransform

    geometry = _geometry(
        patch_size=patch_size,
        mirror_axes=mirror_axes,
        rotation_axes=rotation_axes,
        spacing=spacing,
        anisotropy_threshold=anisotropy_threshold,
        padding_mode_image=padding_mode_image,
        padding_value_image=padding_value_image,
    )
    transforms = [
        _spatial_transform(
            geometry,
            rotation_range=(-0.5, 0.5),
            scaling_range=(0.7, 1.4),
            p_rotation=0.35,
            p_scaling=0.3,
        ),
        RandomTransform(
            GaussianNoiseTransform(noise_variance=(0, 0.1), p_per_channel=1, synchronize_channels=True),
            apply_probability=0.15,
        ),
        RandomTransform(
            GaussianBlurTransform(
                blur_sigma=(0.5, 1.2),
                synchronize_channels=False,
                synchronize_axes=False,
                p_per_channel=0.5,
                benchmark=True,
            ),
            apply_probability=0.2,
        ),
        RandomTransform(
            MultiplicativeBrightnessTransform(
                multiplier_range=BGContrast((0.75, 1.25)),
                synchronize_channels=False,
                p_per_channel=1,
            ),
            apply_probability=0.15,
        ),
        RandomTransform(
            ContrastTransform(
                contrast_range=BGContrast((0.75, 1.25)),
                preserve_range=True,
                synchronize_channels=False,
                p_per_channel=1,
            ),
            apply_probability=0.15,
        ),
        _low_resolution_transform(geometry, scale=(0.5, 1.0), apply_probability=0.25),
        RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=0,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1,
            ),
            apply_probability=0.25,
        ),
        RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=1,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1,
            ),
            apply_probability=0.1,
        ),
    ]
    transforms.extend(_mirror(geometry))
    return _compose(transforms)


def build_default_nnunet_da5_train_transform(
    *,
    patch_size: Sequence[int] | None = None,
    mirror_axes: Sequence[int] | None = (0, 1, 2),
    rotation_axes: Sequence[int] | None = None,
    spacing: Sequence[float] | None = None,
    anisotropy_threshold: float = ANISOTROPY_THRESHOLD,
    padding_mode_image: str = "zeros",
    padding_value_image: float = 0.0,
):
    from batchgeneratorsv2.transforms.intensity.brightness import BrightnessAdditiveTransform
    from batchgeneratorsv2.transforms.intensity.contrast import BGContrast, ContrastTransform
    from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
    from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
    from batchgeneratorsv2.transforms.local.brightness_gradient import (
        BrightnessGradientAdditiveTransform,
    )
    from batchgeneratorsv2.transforms.local.local_gamma import LocalGammaTransform
    from batchgeneratorsv2.transforms.noise.blank_rectangle import BlankRectangleTransform
    from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
    from batchgeneratorsv2.transforms.noise.median_filter import MedianFilterTransform
    from batchgeneratorsv2.transforms.noise.sharpen import SharpeningTransform
    from batchgeneratorsv2.transforms.spatial.rot90 import Rot90Transform
    from batchgeneratorsv2.transforms.spatial.transpose import TransposeAxesTransform
    from batchgeneratorsv2.transforms.utils.random import OneOfTransform, RandomTransform

    geometry = _geometry(
        patch_size=patch_size,
        mirror_axes=mirror_axes,
        rotation_axes=rotation_axes,
        spacing=spacing,
        anisotropy_threshold=anisotropy_threshold,
        padding_mode_image=padding_mode_image,
        padding_value_image=padding_value_image,
    )
    patch_size = geometry.patch_size
    matching_axes = np.array([sum(i == j for j in patch_size) for i in patch_size])
    valid_axes = list(np.where(matching_axes == np.max(matching_axes))[0])
    transforms = [
        _spatial_transform(
            geometry,
            rotation_range=(-0.5, 0.5),
            scaling_range=(0.7, 1.43),
            p_rotation=0.4,
            p_scaling=0.2,
        ),
    ]
    if np.any(matching_axes > 1):
        transforms.extend(
            [
                RandomTransform(
                    Rot90Transform(
                        num_axis_combinations=1,
                        num_rot_per_combination=(0, 1, 2, 3),
                        allowed_axes=set(valid_axes),
                    ),
                    apply_probability=0.5,
                ),
                RandomTransform(
                    TransposeAxesTransform(allowed_axes=set(valid_axes)),
                    apply_probability=0.5,
                ),
            ]
        )
    transforms.extend(
        [
            OneOfTransform(
                [
                    RandomTransform(
                        MedianFilterTransform((2, 8), p_same_for_each_channel=0, p_per_channel=0.5),
                        apply_probability=0.2,
                    ),
                    RandomTransform(
                        GaussianBlurTransform(
                            (0.3, 1.5),
                            synchronize_channels=False,
                            synchronize_axes=True,
                            p_per_channel=0.5,
                        ),
                        apply_probability=0.2,
                    ),
                ]
            ),
            RandomTransform(
                GaussianNoiseTransform(noise_variance=(0, 0.1), p_per_channel=1, synchronize_channels=True),
                apply_probability=0.1,
            ),
            RandomTransform(
                BrightnessAdditiveTransform(mu=0, sigma=0.5, synchronize_channels=False, p_per_channel=0.5),
                apply_probability=0.1,
            ),
            OneOfTransform(
                [
                    RandomTransform(
                        ContrastTransform(
                            contrast_range=BGContrast((0.5, 2)),
                            preserve_range=True,
                            synchronize_channels=False,
                            p_per_channel=0.5,
                        ),
                        apply_probability=0.2,
                    ),
                    RandomTransform(
                        ContrastTransform(
                            contrast_range=BGContrast((0.5, 2)),
                            preserve_range=False,
                            synchronize_channels=False,
                            p_per_channel=0.5,
                        ),
                        apply_probability=0.2,
                    ),
                ]
            ),
            _low_resolution_transform(geometry, scale=(0.25, 1.0), apply_probability=0.15),
            RandomTransform(
                GammaTransform(
                    gamma=BGContrast((0.7, 1.5)),
                    p_invert_image=1,
                    synchronize_channels=False,
                    p_per_channel=1,
                    p_retain_stats=1,
                ),
                apply_probability=0.1,
            ),
            RandomTransform(
                GammaTransform(
                    gamma=BGContrast((0.7, 1.5)),
                    p_invert_image=1,
                    synchronize_channels=False,
                    p_per_channel=1,
                    p_retain_stats=1,
                ),
                apply_probability=0.1,
            ),
        ]
    )
    transforms.extend(_mirror(geometry))
    transforms.extend(
        [
            RandomTransform(
                BlankRectangleTransform(
                    rectangle_size=[[max(1, p // 10), p // 3] for p in patch_size],
                    rectangle_value=_tensor_mean,
                    num_rectangles=(1, 5),
                    force_square=False,
                    p_per_channel=0.5,
                ),
                apply_probability=0.4,
            ),
            RandomTransform(
                BrightnessGradientAdditiveTransform(
                    scale=_brightnessadditive_localgamma_transform_scale,
                    loc=(-0.5, 1.5),
                    max_strength=_brightness_gradient_additive_max_strength,
                    mean_centered=False,
                    same_for_all_channels=False,
                    p_per_channel=0.5,
                ),
                apply_probability=0.3,
            ),
            RandomTransform(
                LocalGammaTransform(
                    scale=_brightnessadditive_localgamma_transform_scale,
                    loc=(-0.5, 1.5),
                    gamma=_local_gamma_gamma,
                    same_for_all_channels=False,
                    p_per_channel=0.5,
                ),
                apply_probability=0.3,
            ),
            RandomTransform(
                SharpeningTransform(
                    strength=(0.1, 1.0),
                    p_same_for_each_channel=0,
                    p_per_channel=0.5,
                ),
                apply_probability=0.2,
            ),
        ]
    )
    return _compose(transforms)


def build_default_nnfoundation_train_transform(
    *,
    patch_size: Sequence[int] | None = None,
    mirror_axes: Sequence[int] | None = (0, 1, 2),
    rotation_axes: Sequence[int] | None = None,
    spacing: Sequence[float] | None = None,
    anisotropy_threshold: float = ANISOTROPY_THRESHOLD,
    padding_mode_image: str = "zeros",
    padding_value_image: float = 0.0,
):
    """Fine-tuning augmentation used for the nnFoundation benchmark (random crop + nnU-Net style DA)."""
    from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
    from batchgeneratorsv2.transforms.intensity.contrast import BGContrast, ContrastTransform
    from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
    from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
    from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
    from batchgeneratorsv2.transforms.utils.random import RandomTransform

    geometry = _geometry(
        patch_size=patch_size,
        mirror_axes=mirror_axes,
        rotation_axes=rotation_axes,
        spacing=spacing,
        anisotropy_threshold=anisotropy_threshold,
        padding_mode_image=padding_mode_image,
        padding_value_image=padding_value_image,
    )
    transforms = [
        _spatial_transform(
            geometry,
            rotation_range=(-0.523599, 0.523599),
            scaling_range=(0.7, 1.4),
            p_rotation=0.2,
            p_scaling=0.2,
        ),
        RandomTransform(
            GaussianNoiseTransform(noise_variance=(0, 0.1), p_per_channel=1, synchronize_channels=True),
            apply_probability=0.1,
        ),
        RandomTransform(
            GaussianBlurTransform(
                blur_sigma=(0.5, 1.0),
                synchronize_channels=False,
                synchronize_axes=False,
                p_per_channel=0.5,
                benchmark=True,
            ),
            apply_probability=0.2,
        ),
        RandomTransform(
            MultiplicativeBrightnessTransform(
                multiplier_range=BGContrast((0.75, 1.25)),
                synchronize_channels=False,
                p_per_channel=1,
            ),
            apply_probability=0.15,
        ),
        RandomTransform(
            ContrastTransform(
                contrast_range=BGContrast((0.75, 1.25)),
                preserve_range=True,
                synchronize_channels=False,
                p_per_channel=1,
            ),
            apply_probability=0.15,
        ),
        _low_resolution_transform(geometry, scale=(0.5, 1.0), apply_probability=0.25),
        RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=1,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1,
            ),
            apply_probability=0.1,
        ),
        RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=0,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1,
            ),
            apply_probability=0.3,
        ),
    ]
    transforms.extend(_mirror(geometry))
    return _compose(transforms)


def build_nnfoundation_test_transform(
    *,
    patch_size: Sequence[int] | None = None,
    padding_mode_image: str = "zeros",
    padding_value_image: float = 0.0,
):
    """Center crop / pad to `patch_size` (128^3 when unset) without further augmentation."""
    return _center_crop_or_identity(_as_tuple3(patch_size), padding_mode_image, padding_value_image)


TRAIN_POLICIES: dict[str, TrainPolicySpec] = {
    "default_3d_1": TrainPolicySpec(build_level1_train_transform),
    "default_3d_2": TrainPolicySpec(build_level2_train_transform),
    "default_3d_3": TrainPolicySpec(build_level3_train_transform),
    "default_3d_4": TrainPolicySpec(build_level4_train_transform),
    "default_nnunet": TrainPolicySpec(build_default_nnunet_train_transform),
    "default_nnunet_DA5": TrainPolicySpec(build_default_nnunet_da5_train_transform),
    "default_nnfoundation": TrainPolicySpec(build_default_nnfoundation_train_transform),
}

TEST_POLICIES: dict[str, object] = {
    "shared_default_3d": build_test_transform,
    "default_nnfoundation": build_nnfoundation_test_transform,
}
