"""Channel- and dtype-aware normalization for 2D policies.

2D policies take `mean`/`std` tuples that usually come from an RGB encoder
(ImageNet statistics), while images may be grayscale, RGB or multi-channel.
The statistics are fitted to the actual channel count of each image:

- one value per channel: used as is
- a single value: used for every channel
- any other count (e.g. RGB statistics on a 1-channel or a 4+-channel image):
  the average of the given values is used for every channel

Pixel scale: statistics refer to [0, 1] intensities. uint8 images are divided
by 255 and other unsigned integer images (e.g. uint16) by their dtype maximum.
Float and signed integer images (arrays or CHW tensors) are taken to be on the
8-bit scale 0..255, the convention of glovita's native image loading
(`channels="native"`), and are divided by 255. Before an albumentations
pipeline runs, non-uint8 images are converted to float32 in [0, 1], the float
convention of albumentations.
"""
from __future__ import annotations

import numpy as np
import torch


def fit_stats_to_channels(stats, num_channels: int) -> tuple[float, ...]:
    stats = tuple(float(value) for value in (stats if isinstance(stats, (tuple, list)) else (stats,)))
    if len(stats) == num_channels:
        return stats
    if len(stats) == 1:
        return stats * num_channels
    return (sum(stats) / len(stats),) * num_channels


def to_unit_float(image: np.ndarray) -> np.ndarray:
    """Return `image` as float32 in [0, 1] (see the module docstring for the scale convention)."""
    if image.dtype == np.bool_:
        return image.astype(np.float32)
    if np.issubdtype(image.dtype, np.unsignedinteger):
        return image.astype(np.float32) / float(np.iinfo(image.dtype).max)
    return image.astype(np.float32) / 255.0


def to_albumentations_input(image: np.ndarray) -> np.ndarray:
    """uint8 images stay as they are; everything else becomes float32 in [0, 1]."""
    if image.dtype == np.uint8:
        return image
    return to_unit_float(image)


def to_hwc_array(image) -> np.ndarray:
    """Convert PIL images, HWC/HW arrays and CHW tensors to an HW or HWC numpy array."""
    if isinstance(image, torch.Tensor):
        array = image.detach().cpu().numpy()
        if array.ndim == 3:
            array = np.moveaxis(array, 0, -1)
        return np.ascontiguousarray(array)
    return np.asarray(image)


def normalize_hwc_to_tensor(image: np.ndarray, mean, std) -> torch.Tensor:
    """Normalize an HW/HWC array per channel and return a float32 CHW tensor.

    Expects the output of an albumentations pipeline: uint8 (0..255) or float in [0, 1].
    """
    array = np.asarray(image)
    array = array.astype(np.float32) / 255.0 if array.dtype == np.uint8 else array.astype(np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    channels = array.shape[-1]
    mean_c = np.asarray(fit_stats_to_channels(mean, channels), dtype=np.float32)
    std_c = np.asarray(fit_stats_to_channels(std, channels), dtype=np.float32)
    array = (array - mean_c) / std_c
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))


class ChannelAwareNormalize:
    """`torchvision.transforms.Normalize` that fits mean/std to the tensor's channel count."""

    def __init__(self, mean, std) -> None:
        self.mean = tuple(mean) if isinstance(mean, (tuple, list)) else (mean,)
        self.std = tuple(std) if isinstance(std, (tuple, list)) else (std,)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        channels = tensor.shape[-3] if tensor.ndim >= 3 else 1
        mean = torch.tensor(fit_stats_to_channels(self.mean, channels), dtype=tensor.dtype).view(-1, 1, 1)
        std = torch.tensor(fit_stats_to_channels(self.std, channels), dtype=tensor.dtype).view(-1, 1, 1)
        return (tensor - mean) / std

    def __repr__(self) -> str:
        return f"{type(self).__name__}(mean={self.mean}, std={self.std})"


def to_unit_tensor(image, policy_name: str = "this policy") -> torch.Tensor:
    """PIL images, HW/HWC arrays and HW/CHW tensors of any channel count -> float32 CHW tensor in [0, 1].

    Scale as `to_unit_float`: uint8 / 255, other unsigned integers / their dtype maximum, bool as 0/1; float and
    signed integer images are on the 8-bit scale 0..255 (glovita's native loading with intensity "dtype" or
    "minmax", which keeps 16-bit precision as float) and must lie in it.
    """
    from PIL import Image

    if isinstance(image, Image.Image):
        if image.mode in ("P", "PA", "CMYK", "YCbCr", "LAB", "HSV"):
            image = image.convert("RGBA" if "A" in image.mode or "transparency" in image.info else "RGB")
        array = np.array(image)
        if image.mode.startswith("I;16"):
            array = array.astype(np.uint16)
        tensor = torch.from_numpy(np.ascontiguousarray(array if array.ndim == 2 else np.moveaxis(array, -1, 0)))
    elif isinstance(image, torch.Tensor):
        tensor = image.detach().cpu()
    else:
        array = np.asarray(image)
        array = np.array(array if array.ndim == 2 else np.moveaxis(array, -1, 0), copy=True)
        tensor = torch.from_numpy(array)
    if tensor.ndim == 2:
        tensor = tensor[None]
    if tensor.ndim != 3:
        raise ValueError(f"Augmentation policy {policy_name!r} expects an HW/HWC array or a CHW tensor, got shape {tuple(tensor.shape)}.")
    if tensor.dtype == torch.bool:
        return tensor.float()
    if tensor.dtype == torch.uint8:
        return tensor.float() / 255.0
    if not tensor.is_floating_point() and not tensor.is_signed():  # uint16 / uint32 / uint64
        maximum = float(torch.iinfo(tensor.dtype).max)
        return (tensor.to(torch.float64) / maximum).float()
    tensor = tensor.float()
    if tensor.numel():
        low, high = float(tensor.min()), float(tensor.max())
        if low < 0 or high > 255:
            raise ValueError(
                f"Augmentation policy {policy_name!r} expects float / signed images on the 0..255 scale, got values in "
                f"[{low}, {high}]. Load images with intensity='dtype' or 'minmax', or use an albumentations-based "
                "policy (default_2d_1 .. default_2d_5)."
            )
    return tensor / 255.0


class EnsureUnitTensor:
    """First step of the tensor policies (RandAugment, AutoAugment, CIFAR and ImageNet policies): see `to_unit_tensor`."""

    def __init__(self, policy_name: str = "this policy") -> None:
        self.policy_name = policy_name

    def __call__(self, image) -> torch.Tensor:
        return to_unit_tensor(image, self.policy_name)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.policy_name!r})"


class EnsurePILImage:
    """First step of timm's PIL-based `timm_randaugment` policy.

    PIL images pass through. 1- or 3-channel HW/HWC arrays and CHW tensors with
    values in [0, 255] (glovita's native loading with intensity "dtype" or
    "minmax") are rounded to an 8-bit grayscale or RGB PIL image. Anything else
    (other channel counts, values outside [0, 255]) raises a ValueError: use an
    albumentations-based policy (`default_2d_1` .. `default_2d_5`) for such input.
    """

    def __init__(self, policy_name: str = "this policy") -> None:
        self.policy_name = policy_name

    def __call__(self, image):
        from PIL import Image

        if isinstance(image, Image.Image):
            return image
        array = to_hwc_array(image)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] != 3):
            raise ValueError(
                f"Augmentation policy {self.policy_name!r} works on 8-bit grayscale or RGB images, got an "
                f"array of shape {array.shape}. Use an albumentations-based policy (default_2d_1 .. default_2d_5) "
                "for multi-channel input."
            )
        if array.dtype != np.uint8:
            low, high = (float(array.min()), float(array.max())) if array.size else (0.0, 0.0)
            if low < 0 or high > 255:
                raise ValueError(
                    f"Augmentation policy {self.policy_name!r} works on 8-bit images, got values in "
                    f"[{low}, {high}]. Use intensity='dtype' or 'minmax', or an albumentations-based policy "
                    "(default_2d_1 .. default_2d_5)."
                )
            array = np.rint(array).astype(np.uint8)
        return Image.fromarray(np.ascontiguousarray(array), mode="L" if array.ndim == 2 else "RGB")

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.policy_name!r})"
