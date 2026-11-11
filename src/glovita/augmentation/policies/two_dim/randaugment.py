"""RandAugment and AutoAugment (ImageNet, CIFAR-10, SVHN policies) as float tensor ops.

Adapted from https://github.com/jizongFox/pytorch-randaugment (PIL ops) to tensors, so the policies take
grayscale, RGB and multi-channel images of any bit depth. Every op works on float32 (..., C, H, W) tensors in
[0, 1] (see `EnsureUnitTensor` in `two_dim.normalization` for the conversion from PIL images, arrays and
tensors) and keeps full float precision, e.g. of 16-bit data. Op magnitudes, probabilities and the random
draws (python `random` / numpy) are those of the PIL implementation; the ops follow PIL's definitions:

- shearX/Y (bilinear; PIL used bicubic, which torch has no tensor affine for), translateX/Y (nearest),
  rotate (nearest, gray fill) as affine maps with PIL's centres;
- brightness, contrast, sharpness, color: blends with PIL's degenerate images (black; mean luma; 3x3 smooth
  filter with borders kept; luma gray). Luma uses ITU-R 601 weights for RGB; contrast uses the mean over all
  channels for other channel counts, and color (saturation, an RGB concept) leaves non-RGB images unchanged;
- posterize / solarize on the 8-bit scale (x * 255), so 8-bit inputs match PIL; posterize to 8 bits is the
  identity;
- autocontrast: per-channel min-max stretch; equalize: PIL's per-channel 256-bin lookup table, interpolated
  between bins so values between the 8-bit levels keep their precision;
- invert: 1 - x; cutout: a square of the fill colour.

Fill colours are given on the 0..255 scale (RGB) and fitted to the channel count like normalisation
statistics (one value per channel, else their mean for every channel).
"""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as TF

from glovita.augmentation.policies.two_dim.normalization import fit_stats_to_channels, to_unit_tensor

_LUMA = (0.299, 0.587, 0.114)  # PIL's convert("L") weights (ITU-R 601-2)
_SMOOTH = torch.tensor([[1.0, 1.0, 1.0], [1.0, 5.0, 1.0], [1.0, 1.0, 1.0]]) / 13.0  # PIL ImageFilter.SMOOTH


def _as_tensor(img) -> torch.Tensor:
    """Float [0, 1] tensors pass; anything else (PIL images, arrays, integer tensors) is converted."""
    if isinstance(img, torch.Tensor) and img.is_floating_point():
        return img
    return to_unit_tensor(img)


def _fill(fillcolor, channels: int) -> list[float]:
    values = fillcolor if isinstance(fillcolor, (tuple, list)) else (fillcolor,)
    return [v / 255.0 for v in fit_stats_to_channels(values, channels)]


def _blend(degenerate: torch.Tensor, img: torch.Tensor, factor: float) -> torch.Tensor:
    return (degenerate + factor * (img - degenerate)).clamp_(0.0, 1.0)


def _luma(img: torch.Tensor) -> torch.Tensor:
    weights = torch.tensor(_LUMA, dtype=img.dtype, device=img.device).view(3, 1, 1)
    return (img * weights).sum(dim=-3, keepdim=True)


def shear(img: torch.Tensor, magnitude: float, axis: int, fillcolor) -> torch.Tensor:
    angle = math.degrees(math.atan(magnitude))
    shear_xy = [angle, 0.0] if axis == 0 else [0.0, angle]
    return TF.affine(img, angle=0.0, translate=[0, 0], scale=1.0, shear=shear_xy, interpolation=InterpolationMode.BILINEAR,
                     fill=_fill(fillcolor, img.shape[-3]), center=[0, 0]).clamp_(0.0, 1.0)


def translate(img: torch.Tensor, pixels: float, axis: int, fillcolor) -> torch.Tensor:
    offset = [int(round(pixels)), 0] if axis == 0 else [0, int(round(pixels))]
    return TF.affine(img, angle=0.0, translate=offset, scale=1.0, shear=[0.0, 0.0], interpolation=InterpolationMode.NEAREST,
                     fill=_fill(fillcolor, img.shape[-3]))


def rotate(img: torch.Tensor, degrees: float, fill=128) -> torch.Tensor:
    return TF.rotate(img, float(degrees), interpolation=InterpolationMode.NEAREST, fill=_fill(fill, img.shape[-3]))


def brightness(img: torch.Tensor, factor: float) -> torch.Tensor:
    return _blend(torch.zeros_like(img), img, factor)


def contrast(img: torch.Tensor, factor: float) -> torch.Tensor:
    gray = _luma(img) if img.shape[-3] == 3 else img
    return _blend(gray.mean(dim=(-3, -2, -1), keepdim=True).expand_as(img), img, factor)


def color(img: torch.Tensor, factor: float) -> torch.Tensor:
    if img.shape[-3] != 3:
        return img  # saturation is defined for RGB only
    return _blend(_luma(img).expand_as(img), img, factor)


def sharpness(img: torch.Tensor, factor: float) -> torch.Tensor:
    if img.shape[-2] <= 2 or img.shape[-1] <= 2:
        return img
    shape = img.shape
    flat = img.reshape(-1, 1, shape[-2], shape[-1])
    smooth = F.conv2d(flat, _SMOOTH.to(img).view(1, 1, 3, 3))
    degenerate = flat.clone()
    degenerate[..., 1:-1, 1:-1] = smooth  # PIL keeps the border pixels
    return _blend(degenerate.reshape(shape), img, factor)


def posterize(img: torch.Tensor, bits: int) -> torch.Tensor:
    bits = int(bits)
    if bits >= 8:
        return img
    step = 2 ** (8 - bits)
    return torch.floor(img * 255.0 / step + 1e-4) * step / 255.0


def solarize(img: torch.Tensor, threshold: float) -> torch.Tensor:
    return torch.where(img * 255.0 + 1e-4 >= threshold, 1.0 - img, img)


def autocontrast(img: torch.Tensor) -> torch.Tensor:
    low = img.amin(dim=(-2, -1), keepdim=True)
    high = img.amax(dim=(-2, -1), keepdim=True)
    span = high - low
    return torch.where(span > 0, (img - low) / span.clamp_min(1e-12), img)


def equalize(img: torch.Tensor) -> torch.Tensor:
    """PIL's histogram equalization per channel, with the lookup table interpolated between the 8-bit levels."""
    shape = img.shape
    flat = img.reshape(-1, shape[-2] * shape[-1])
    values = flat * 255.0
    index = torch.floor(values + 1e-4).clamp_(0, 255).long()
    frac = (values - index).clamp_(0.0, 1.0)
    out = torch.empty_like(flat)
    for row in range(flat.shape[0]):
        hist = torch.bincount(index[row], minlength=256)
        nonzero = hist[hist > 0]
        step = int((nonzero.sum() - nonzero[-1]).item()) // 255 if len(nonzero) > 1 else 0
        if step == 0:
            out[row] = flat[row]
            continue
        before = torch.cumsum(hist, 0) - hist  # pixels below each level
        lut = torch.clamp((step // 2 + before) // step, max=255).to(flat.dtype)
        lut_next = torch.cat([lut[1:], lut[-1:]])
        out[row] = (lut[index[row]] + frac[row] * (lut_next[index[row]] - lut[index[row]])) / 255.0
    return out.reshape(shape)


def invert(img: torch.Tensor) -> torch.Tensor:
    return 1.0 - img


class Cutout:
    """Cut a `size` x `size` square at a random position and fill it with a constant colour (0..255 RGB scale).

    Any channel count; a size of 1 cuts a small square instead of failing, a size of 0 disables the cutout.
    """

    def __init__(self, size=16, fillcolor=(125, 122, 113)) -> None:
        self.size = size
        self.fillcolor = fillcolor

    @staticmethod
    def _cutout_box(img_width, img_height, size):
        half = max(1, int(size) // 2)
        x = np.random.randint(low=0, high=img_width)
        y = np.random.randint(low=0, high=img_height)
        left, upper = max(0, x - half), max(0, y - half)
        right, lower = min(img_width, x + half), min(img_height, y + half)
        return left, upper, max(right, left + 1), max(lower, upper + 1)

    def __call__(self, img):
        img = _as_tensor(img).clone()
        if int(self.size) <= 0:
            return img
        left, upper, right, lower = self._cutout_box(img.shape[-1], img.shape[-2], self.size)
        fill = torch.tensor(_fill(self.fillcolor, img.shape[-3]), dtype=img.dtype).view(-1, 1, 1)
        img[..., upper:lower, left:right] = fill
        return img

    def __repr__(self):
        return f"{type(self).__name__}(size={self.size}, fillcolor={self.fillcolor})"


class ImageNetPolicy(object):
    """Randomly choose one of the best 24 Sub-policies on ImageNet.

    Example:
    >>> policy = ImageNetPolicy()
    >>> transformed = policy(image)

    Example as a PyTorch Transform:
    >>> transform=transforms.Compose([
    >>>     EnsureUnitTensor(), transforms.v2.Resize(256),
    >>>     ImageNetPolicy(),
    >>>     ChannelAwareNormalize(mean, std)])
    """

    def __init__(self, fillcolor=(128, 128, 128)):
        """
        Auto augment from https://arxiv.org/pdf/1805.09501.pdf
        :param fillcolor:
        """

        self.policies = [
            SubPolicy(0.4, "posterize", 8, 0.6, "rotate", 9, fillcolor),
            SubPolicy(0.6, "solarize", 5, 0.6, "autocontrast", 5, fillcolor),
            SubPolicy(0.8, "equalize", 8, 0.6, "equalize", 3, fillcolor),
            SubPolicy(0.6, "posterize", 7, 0.6, "posterize", 6, fillcolor),
            SubPolicy(0.4, "equalize", 7, 0.2, "solarize", 4, fillcolor),
            SubPolicy(0.4, "equalize", 4, 0.8, "rotate", 8, fillcolor),
            SubPolicy(0.6, "solarize", 3, 0.6, "equalize", 7, fillcolor),
            SubPolicy(0.8, "posterize", 5, 1.0, "equalize", 2, fillcolor),
            SubPolicy(0.2, "rotate", 3, 0.6, "solarize", 8, fillcolor),
            SubPolicy(0.6, "equalize", 8, 0.4, "posterize", 6, fillcolor),
            SubPolicy(0.8, "rotate", 8, 0.4, "color", 0, fillcolor),
            SubPolicy(0.4, "rotate", 9, 0.6, "equalize", 2, fillcolor),
            SubPolicy(0.0, "equalize", 7, 0.8, "equalize", 8, fillcolor),
            SubPolicy(0.6, "invert", 4, 1.0, "equalize", 8, fillcolor),
            SubPolicy(0.6, "color", 4, 1.0, "contrast", 8, fillcolor),
            SubPolicy(0.8, "rotate", 8, 1.0, "color", 2, fillcolor),
            SubPolicy(0.8, "color", 8, 0.8, "solarize", 7, fillcolor),
            SubPolicy(0.4, "sharpness", 7, 0.6, "invert", 8, fillcolor),
            SubPolicy(0.6, "shearX", 5, 1.0, "equalize", 9, fillcolor),
            SubPolicy(0.4, "color", 0, 0.6, "equalize", 3, fillcolor),
            SubPolicy(0.4, "equalize", 7, 0.2, "solarize", 4, fillcolor),
            SubPolicy(0.6, "solarize", 5, 0.6, "autocontrast", 5, fillcolor),
            SubPolicy(0.6, "invert", 4, 1.0, "equalize", 8, fillcolor),
            SubPolicy(0.6, "color", 4, 1.0, "contrast", 8, fillcolor),
            SubPolicy(0.8, "equalize", 8, 0.6, "equalize", 3, fillcolor),
        ]

    def __call__(self, img):
        policy_idx = random.randint(0, len(self.policies) - 1)
        return self.policies[policy_idx](img)

    def __repr__(self):
        return "AutoAugment ImageNet Policy"


class CIFAR10PolicyAll(object):
    """Randomly choose one of the best 25 Sub-policies on CIFAR10.

    Example:
    >>> policy = CIFAR10Policy()
    >>> transformed = policy(image)

    Example as a PyTorch Transform:
    >>> transform=transforms.Compose([
    >>>     EnsureUnitTensor(), transforms.v2.Resize(256),
    >>>     CIFAR10Policy(),
    >>>     ChannelAwareNormalize(mean, std)])
    """

    def __init__(self, fillcolor=(128, 128, 128)):
        self.policies = [
            SubPolicy(0.1, "Invert", 7, 0.2, "Contrast", 6, fillcolor),
            SubPolicy(0.7, "Rotate", 2, 0.3, "TranslateX", 9, fillcolor),
            SubPolicy(0.8, "Sharpness", 1, 0.9, "Sharpness", 3, fillcolor),
            SubPolicy(0.5, "ShearY", 8, 0.7, "TranslateY", 9, fillcolor),
            SubPolicy(0.5, "AutoContrast", 8, 0.9, "Equalize", 2, fillcolor),
            SubPolicy(0.4, "Solarize", 5, 0.9, "AutoContrast", 3, fillcolor),
            SubPolicy(0.9, "TranslateY", 9, 0.7, "TranslateY", 9, fillcolor),
            SubPolicy(0.9, "AutoContrast", 2, 0.8, "Solarize", 3, fillcolor),
            SubPolicy(0.8, "Equalize", 8, 0.1, "Invert", 3, fillcolor),
            SubPolicy(0.7, "TranslateY", 9, 0.9, "AutoContrast", 1, fillcolor),
            SubPolicy(0.4, "Solarize", 5, 0.0, "AutoContrast", 2, fillcolor),
            SubPolicy(0.7, "TranslateY", 9, 0.7, "TranslateY", 9, fillcolor),
            SubPolicy(0.9, "AutoContrast", 0, 0.4, "Solarize", 3, fillcolor),
            SubPolicy(0.7, "Equalize", 5, 0.1, "Invert", 3, fillcolor),
            SubPolicy(0.7, "TranslateY", 9, 0.7, "TranslateY", 9, fillcolor),
            SubPolicy(0.4, "Solarize", 5, 0.9, "AutoContrast", 1, fillcolor),
            SubPolicy(0.8, "TranslateY", 9, 0.9, "TranslateY", 9, fillcolor),
            SubPolicy(0.8, "AutoContrast", 0, 0.7, "TranslateY", 9, fillcolor),
            SubPolicy(0.2, "TranslateY", 7, 0.9, "Color", 6, fillcolor),
            SubPolicy(0.7, "Equalize", 6, 0.4, "Color", 9, fillcolor),
            SubPolicy(0.2, "ShearY", 7, 0.3, "Posterize", 7, fillcolor),
            SubPolicy(0.4, "Color", 3, 0.6, "Brightness", 7, fillcolor),
            SubPolicy(0.3, "Sharpness", 9, 0.7, "Brightness", 9, fillcolor),
            SubPolicy(0.6, "Equalize", 5, 0.5, "Equalize", 1, fillcolor),
            SubPolicy(0.6, "Contrast", 7, 0.6, "Sharpness", 5, fillcolor),
            SubPolicy(0.3, "Brightness", 7, 0.5, "AutoContrast", 8, fillcolor),
            SubPolicy(0.9, "AutoContrast", 4, 0.5, "AutoContrast", 6, fillcolor),
            SubPolicy(0.3, "Solarize", 5, 0.6, "Equalize", 5, fillcolor),
            SubPolicy(0.2, "TranslateY", 4, 0.3, "Sharpness", 3, fillcolor),
            SubPolicy(0.0, "Brightness", 8, 0.8, "Color", 8, fillcolor),
            SubPolicy(0.2, "Solarize", 6, 0.8, "Color", 6, fillcolor),
            SubPolicy(0.2, "Solarize", 6, 0.8, "AutoContrast", 1, fillcolor),
            SubPolicy(0.4, "Solarize", 1, 0.6, "Equalize", 5, fillcolor),
            SubPolicy(0.0, "Brightness", 0, 0.5, "Solarize", 2, fillcolor),
            SubPolicy(0.9, "AutoContrast", 5, 0.5, "Brightness", 3, fillcolor),
            SubPolicy(0.7, "Contrast", 5, 0.0, "Brightness", 2, fillcolor),
            SubPolicy(0.2, "Solarize", 8, 0.1, "Solarize", 5, fillcolor),
            SubPolicy(0.5, "Contrast", 1, 0.2, "TranslateY", 9, fillcolor),
            SubPolicy(0.6, "AutoContrast", 5, 0.0, "TranslateY", 9, fillcolor),
            SubPolicy(0.9, "AutoContrast", 4, 0.8, "Equalize", 4, fillcolor),
            SubPolicy(0.0, "Brightness", 7, 0.4, "Equalize", 7, fillcolor),
            SubPolicy(0.2, "Solarize", 5, 0.7, "Equalize", 5, fillcolor),
            SubPolicy(0.6, "Equalize", 8, 0.6, "Color", 2, fillcolor),
            SubPolicy(0.3, "Color", 7, 0.2, "Color", 4, fillcolor),
            SubPolicy(0.5, "AutoContrast", 2, 0.7, "Solarize", 2, fillcolor),
            SubPolicy(0.2, "AutoContrast", 0, 0.1, "Equalize", 0, fillcolor),
            SubPolicy(0.6, "ShearY", 5, 0.6, "Equalize", 5, fillcolor),
            SubPolicy(0.9, "Brightness", 3, 0.4, "AutoContrast", 1, fillcolor),
            SubPolicy(0.8, "Equalize", 8, 0.7, "Equalize", 7, fillcolor),
            SubPolicy(0.7, "Equalize", 7, 0.5, "Solarize", 0, fillcolor),
            SubPolicy(0.8, "Equalize", 4, 0.8, "TranslateY", 9, fillcolor),
            SubPolicy(0.8, "TranslateY", 9, 0.6, "TranslateY", 9, fillcolor),
            SubPolicy(0.9, "TranslateY", 0, 0.5, "TranslateY", 9, fillcolor),
            SubPolicy(0.5, "AutoContrast", 3, 0.3, "Solarize", 4, fillcolor),
            SubPolicy(0.5, "Solarize", 3, 0.4, "Equalize", 4, fillcolor),
            SubPolicy(0.7, "Color", 7, 0.5, "TranslateX", 8, fillcolor),
            SubPolicy(0.3, "Equalize", 7, 0.4, "AutoContrast", 8, fillcolor),
            SubPolicy(0.4, "TranslateY", 3, 0.2, "Sharpness", 6, fillcolor),
            SubPolicy(0.9, "Brightness", 6, 0.2, "Color", 8, fillcolor),
            SubPolicy(0.5, "Solarize", 2, 0.0, "Invert", 3, fillcolor),
            SubPolicy(0.1, "AutoContrast", 5, 0.0, "Brightness", 0, fillcolor),
            SubPolicy(0.2, "Cutout", 4, 0.1, "Equalize", 1, fillcolor),
            SubPolicy(0.7, "Equalize", 7, 0.6, "AutoContrast", 4, fillcolor),
            SubPolicy(0.1, "Color", 8, 0.2, "ShearY", 3, fillcolor),
            SubPolicy(0.4, "ShearY", 2, 0.7, "Rotate", 0, fillcolor),
            SubPolicy(0.1, "ShearY", 3, 0.9, "AutoContrast", 5, fillcolor),
            SubPolicy(0.3, "TranslateY", 6, 0.3, "Cutout", 3, fillcolor),
            SubPolicy(0.5, "Equalize", 0, 0.6, "Solarize", 6, fillcolor),
            SubPolicy(0.3, "AutoContrast", 5, 0.2, "Rotate", 7, fillcolor),
            SubPolicy(0.8, "Equalize", 2, 0.4, "Invert", 0, fillcolor),
            SubPolicy(0.9, "Equalize", 5, 0.7, "Color", 0, fillcolor),
            SubPolicy(0.1, "Equalize", 1, 0.1, "ShearY", 3, fillcolor),
            SubPolicy(0.7, "AutoContrast", 3, 0.7, "Equalize", 0, fillcolor),
            SubPolicy(0.5, "Brightness", 1, 0.1, "Contrast", 7, fillcolor),
            SubPolicy(0.1, "Contrast", 4, 0.6, "Solarize", 5, fillcolor),
            SubPolicy(0.2, "Solarize", 3, 0.0, "ShearX", 0, fillcolor),
            SubPolicy(0.3, "TranslateX", 0, 0.6, "TranslateX", 0, fillcolor),
            SubPolicy(0.5, "Equalize", 9, 0.6, "TranslateY", 7, fillcolor),
            SubPolicy(0.1, "ShearX", 0, 0.5, "Sharpness", 1, fillcolor),
            SubPolicy(0.8, "Equalize", 6, 0.3, "Invert", 6, fillcolor),
            SubPolicy(0.3, "AutoContrast", 9, 0.5, "Cutout", 3, fillcolor),
            SubPolicy(0.4, "ShearX", 4, 0.9, "AutoContrast", 2, fillcolor),
            SubPolicy(0.0, "ShearX", 3, 0.0, "Posterize", 3, fillcolor),
            SubPolicy(0.4, "Solarize", 3, 0.2, "Color", 4, fillcolor),
            SubPolicy(0.1, "Equalize", 4, 0.7, "Equalize", 6, fillcolor),
            SubPolicy(0.3, "Equalize", 8, 0.4, "AutoContrast", 3, fillcolor),
            SubPolicy(0.6, "Solarize", 4, 0.7, "AutoContrast", 6, fillcolor),
            SubPolicy(0.2, "AutoContrast", 9, 0.4, "Brightness", 8, fillcolor),
            SubPolicy(0.1, "Equalize", 0, 0.0, "Equalize", 6, fillcolor),
            SubPolicy(0.8, "Equalize", 4, 0.0, "Equalize", 4, fillcolor),
            SubPolicy(0.5, "Equalize", 5, 0.1, "AutoContrast", 2, fillcolor),
            SubPolicy(0.5, "Solarize", 5, 0.9, "AutoContrast", 5, fillcolor),
            SubPolicy(0.6, "AutoContrast", 1, 0.7, "AutoContrast", 8, fillcolor),
            SubPolicy(0.2, "Equalize", 0, 0.1, "AutoContrast", 2, fillcolor),
            SubPolicy(0.6, "Equalize", 9, 0.4, "Equalize", 4, fillcolor),
        ]

    def __call__(self, img):
        policy_idx = random.randint(0, len(self.policies) - 1)
        return self.policies[policy_idx](img)

    def __repr__(self):
        return "AutoAugment CIFAR10 Policy"


class CIFAR10Policy(object):
    """Randomly choose one of the best 25 Sub-policies on CIFAR10.

    Example:
    >>> policy = CIFAR10Policy()
    >>> transformed = policy(image)

    Example as a PyTorch Transform:
    >>> transform=transforms.Compose([
    >>>     EnsureUnitTensor(), transforms.v2.Resize(256),
    >>>     CIFAR10Policy(),
    >>>     ChannelAwareNormalize(mean, std)])
    """

    def __init__(self, fillcolor=(128, 128, 128)):
        """
        Auto augment from https://arxiv.org/pdf/1805.09501.pdf
        :param fillcolor:
        """

        self.policies = [
            SubPolicy(0.1, "invert", 7, 0.2, "contrast", 6, fillcolor),
            SubPolicy(0.7, "rotate", 2, 0.3, "translateX", 9, fillcolor),
            SubPolicy(0.8, "sharpness", 1, 0.9, "sharpness", 3, fillcolor),
            SubPolicy(0.5, "shearY", 8, 0.7, "translateY", 9, fillcolor),
            SubPolicy(0.5, "autocontrast", 8, 0.9, "equalize", 2, fillcolor),
            SubPolicy(0.2, "shearY", 7, 0.3, "posterize", 7, fillcolor),
            SubPolicy(0.4, "color", 3, 0.6, "brightness", 7, fillcolor),
            SubPolicy(0.3, "sharpness", 9, 0.7, "brightness", 9, fillcolor),
            SubPolicy(0.6, "equalize", 5, 0.5, "equalize", 1, fillcolor),
            SubPolicy(0.6, "contrast", 7, 0.6, "sharpness", 5, fillcolor),
            SubPolicy(0.7, "color", 7, 0.5, "translateX", 8, fillcolor),
            SubPolicy(0.3, "equalize", 7, 0.4, "autocontrast", 8, fillcolor),
            SubPolicy(0.4, "translateY", 3, 0.2, "sharpness", 6, fillcolor),
            SubPolicy(0.9, "brightness", 6, 0.2, "color", 8, fillcolor),
            SubPolicy(0.5, "solarize", 2, 0.0, "invert", 3, fillcolor),
            SubPolicy(0.2, "equalize", 0, 0.6, "autocontrast", 0, fillcolor),
            SubPolicy(0.2, "equalize", 8, 0.8, "equalize", 4, fillcolor),
            SubPolicy(0.9, "color", 9, 0.6, "equalize", 6, fillcolor),
            SubPolicy(0.8, "autocontrast", 4, 0.2, "solarize", 8, fillcolor),
            SubPolicy(0.1, "brightness", 3, 0.7, "color", 0, fillcolor),
            SubPolicy(0.4, "solarize", 5, 0.9, "autocontrast", 3, fillcolor),
            SubPolicy(0.9, "translateY", 9, 0.7, "translateY", 9, fillcolor),
            SubPolicy(0.9, "autocontrast", 2, 0.8, "solarize", 3, fillcolor),
            SubPolicy(0.8, "equalize", 8, 0.1, "invert", 3, fillcolor),
            SubPolicy(0.7, "translateY", 9, 0.9, "autocontrast", 1, fillcolor),
        ]

    def __call__(self, img):
        policy_idx = random.randint(0, len(self.policies) - 1)
        return self.policies[policy_idx](img)

    def __repr__(self):
        return "AutoAugment CIFAR10 Policy"


class SVHNPolicy(object):
    """Randomly choose one of the best 25 Sub-policies on SVHN.

    Example:
    >>> policy = SVHNPolicy()
    >>> transformed = policy(image)

    Example as a PyTorch Transform:
    >>> transform=transforms.Compose([
    >>>     EnsureUnitTensor(), transforms.v2.Resize(256),
    >>>     SVHNPolicy(),
    >>>     ChannelAwareNormalize(mean, std)])
    """

    def __init__(self, fillcolor=(128, 128, 128)):
        """
        Auto augment from https://arxiv.org/pdf/1805.09501.pdf
        :param fillcolor:
        """
        self.policies = [
            SubPolicy(0.9, "shearX", 4, 0.2, "invert", 3, fillcolor),
            SubPolicy(0.9, "shearY", 8, 0.7, "invert", 5, fillcolor),
            SubPolicy(0.6, "equalize", 5, 0.6, "solarize", 6, fillcolor),
            SubPolicy(0.9, "invert", 3, 0.6, "equalize", 3, fillcolor),
            SubPolicy(0.6, "equalize", 1, 0.9, "rotate", 3, fillcolor),
            SubPolicy(0.9, "shearX", 4, 0.8, "autocontrast", 3, fillcolor),
            SubPolicy(0.9, "shearY", 8, 0.4, "invert", 5, fillcolor),
            SubPolicy(0.9, "shearY", 5, 0.2, "solarize", 6, fillcolor),
            SubPolicy(0.9, "invert", 6, 0.8, "autocontrast", 1, fillcolor),
            SubPolicy(0.6, "equalize", 3, 0.9, "rotate", 3, fillcolor),
            SubPolicy(0.9, "shearX", 4, 0.3, "solarize", 3, fillcolor),
            SubPolicy(0.8, "shearY", 8, 0.7, "invert", 4, fillcolor),
            SubPolicy(0.9, "equalize", 5, 0.6, "translateY", 6, fillcolor),
            SubPolicy(0.9, "invert", 4, 0.6, "equalize", 7, fillcolor),
            SubPolicy(0.3, "contrast", 3, 0.8, "rotate", 4, fillcolor),
            SubPolicy(0.8, "invert", 5, 0.0, "translateY", 2, fillcolor),
            SubPolicy(0.7, "shearY", 6, 0.4, "solarize", 8, fillcolor),
            SubPolicy(0.6, "invert", 4, 0.8, "rotate", 4, fillcolor),
            SubPolicy(0.3, "shearY", 7, 0.9, "translateX", 3, fillcolor),
            SubPolicy(0.1, "shearX", 6, 0.6, "invert", 5, fillcolor),
            SubPolicy(0.7, "solarize", 2, 0.6, "translateY", 7, fillcolor),
            SubPolicy(0.8, "shearY", 4, 0.8, "invert", 8, fillcolor),
            SubPolicy(0.7, "shearX", 9, 0.8, "translateY", 3, fillcolor),
            SubPolicy(0.8, "shearY", 5, 0.7, "autocontrast", 3, fillcolor),
            SubPolicy(0.7, "shearX", 2, 0.1, "invert", 5, fillcolor),
        ]

    def __call__(self, img):
        policy_idx = random.randint(0, len(self.policies) - 1)
        return self.policies[policy_idx](img)

    def __repr__(self):
        return "AutoAugment SVHN Policy"


class SubPolicy(object):
    def __init__(
        self,
        p1,
        operation1,
        magnitude_idx1,
        p2,
        operation2,
        magnitude_idx2,
        fillcolor=(128, 128, 128),
    ):
        ranges = {
            "shearx": np.linspace(0, 0.3, 10),
            "sheary": np.linspace(0, 0.3, 10),
            "translatex": np.linspace(0, 150 / 331, 10),
            "translatey": np.linspace(0, 150 / 331, 10),
            "rotate": np.linspace(0, 30, 10),
            "color": np.linspace(0.0, 0.9, 10),
            "posterize": np.round(np.linspace(8, 4, 10), 0).astype(int),
            "solarize": np.linspace(256, 0, 10),
            "contrast": np.linspace(0.0, 0.9, 10),
            "sharpness": np.linspace(0.0, 0.9, 10),
            "brightness": np.linspace(0.0, 0.9, 10),
            "autocontrast": [0] * 10,
            "equalize": [0] * 10,
            "invert": [0] * 10,
            "cutout": np.round(np.linspace(0, 20, 10), 0).astype(int),
        }

        func = {
            "shearx": lambda img, magnitude: shear(img, magnitude * random.choice([-1, 1]), 0, fillcolor),
            "sheary": lambda img, magnitude: shear(img, magnitude * random.choice([-1, 1]), 1, fillcolor),
            "translatex": lambda img, magnitude: translate(
                img, magnitude * img.shape[-1] * random.choice([-1, 1]), 0, fillcolor
            ),
            "translatey": lambda img, magnitude: translate(
                img, magnitude * img.shape[-2] * random.choice([-1, 1]), 1, fillcolor
            ),
            "rotate": lambda img, magnitude: rotate(img, magnitude),
            "color": lambda img, magnitude: color(img, 1 + magnitude * random.choice([-1, 1])),
            "posterize": lambda img, magnitude: posterize(img, magnitude),
            "solarize": lambda img, magnitude: solarize(img, magnitude),
            "contrast": lambda img, magnitude: contrast(img, 1 + magnitude * random.choice([-1, 1])),
            "sharpness": lambda img, magnitude: sharpness(img, 1 + magnitude * random.choice([-1, 1])),
            "brightness": lambda img, magnitude: brightness(img, 1 + magnitude * random.choice([-1, 1])),
            "autocontrast": lambda img, magnitude: autocontrast(img),
            "equalize": lambda img, magnitude: equalize(img),
            "invert": lambda img, magnitude: invert(img),
            "cutout": lambda img, magnitude: Cutout(magnitude)(img),
        }

        self.p1 = p1
        self._operation1_name = operation1
        self.operation1 = func[operation1.lower()]
        self.magnitude1 = ranges[operation1.lower()][magnitude_idx1]
        self.p2 = p2
        self._operation2_name = operation2
        self.operation2 = func[operation2.lower()]
        self.magnitude2 = ranges[operation2.lower()][magnitude_idx2]

    def __call__(self, img):
        img = _as_tensor(img)
        if random.random() < self.p1:
            img = self.operation1(img, self.magnitude1)
        if random.random() < self.p2:
            img = self.operation2(img, self.magnitude2)
        return img

    def __repr__(self):
        return (
            f"{self._operation1_name} with p:{self.p1} and magnitude:{self.magnitude1} \t"
            f"{self._operation2_name} with p:{self.p2} and magnitude:{self.magnitude2} \n"
        )


class RandAugment:
    """
    # randaugment is adaptived from UDA tensorflow implementation:
    # https://github.com/jizongFox/uda
    """

    @classmethod
    def get_trans_list(cls):
        trans_list = [
            "Invert",
            "Cutout",
            "Sharpness",
            "AutoContrast",
            "Posterize",
            "ShearX",
            "TranslateX",
            "TranslateY",
            "ShearY",
            "Rotate",
            "Equalize",
            "Contrast",
            "Color",
            "Solarize",
            "Brightness",
        ]
        return trans_list

    @classmethod
    def get_rand_policies(cls):
        op_list = []
        for trans in cls.get_trans_list():
            for magnitude in range(1, 10):
                op_list += [(0.5, trans, magnitude)]
        policies = []
        for op_1 in op_list:
            for op_2 in op_list:
                policies += [[op_1, op_2]]
        return policies

    def __init__(self) -> None:
        super().__init__()
        self._policies = self.get_rand_policies()

    def __call__(self, img):
        randomly_chosen_policy = self._policies[random.randint(0, len(self._policies) - 1)]
        policy = SubPolicy(*randomly_chosen_policy[0], *randomly_chosen_policy[1])
        return policy(img)

    def __repr__(self):
        return "Random Augment Policy"
