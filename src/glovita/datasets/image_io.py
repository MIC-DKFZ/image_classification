"""2D image loading that keeps bit depth and channels when asked to.

``channels="rgb"`` (default) returns a PIL RGB uint8 image, which is what the 2D
augmentation policies expect. 8-bit images go through ``PIL.Image.convert("RGB")``
exactly as before; images with a higher bit depth or float pixels are first
rescaled to [0, 255] (``intensity``, never clipped) and then quantised, and one
channel is repeated three times. Images with more than three channels raise an
error in this mode instead of silently losing channels.

``channels="native"`` returns a float32 ``(H, W, C)`` numpy array with the stored
channels (C >= 1, alpha included). Palette images are expanded to RGB(A).

``intensity`` decides how pixel values are mapped:

- ``"dtype"``: integer images are scaled from their dtype range to [0, 255]
  (uint8 unchanged, uint16 / 65535 * 255, signed types from [min, max]); float
  images are kept as they are.
- ``"minmax"``: each image is min-max scaled to [0, 255] over all its pixels.
- ``"raw"``: the stored values as float32 (``channels="native"`` only).

Keeping [0, 255] as the default range means ``A.Normalize`` (``max_pixel_value=255``)
treats 8- and 16-bit images alike. TIFF files are read with ``tifffile``, which
supports any number of channels and float data; other formats with PIL.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image

ChannelMode = Literal["rgb", "native"]
IntensityMode = Literal["dtype", "minmax", "raw"]

_TIFF_SUFFIXES = {".tif", ".tiff"}
# PIL modes holding 8 bits per channel; .convert("RGB") is lossless enough for these (the previous behaviour)
_EIGHT_BIT_MODES = {"1", "L", "LA", "La", "P", "PA", "RGB", "RGBA", "RGBa", "RGBX", "CMYK", "YCbCr", "LAB", "HSV"}


def validate_image_modes(channels: str, intensity: str) -> None:
    if channels not in ("rgb", "native"):
        raise ValueError(f"channels must be 'rgb' or 'native', got {channels!r}.")
    if intensity not in ("dtype", "minmax", "raw"):
        raise ValueError(f"intensity must be 'dtype', 'minmax' or 'raw', got {intensity!r}.")
    if intensity == "raw" and channels != "native":
        raise ValueError("intensity='raw' keeps values outside [0, 255] and needs channels='native'.")


def _read_tiff(path: Path) -> np.ndarray:
    import tifffile

    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        array = series.asarray()
        axes = series.axes
    # drop singleton axes, then move every non-spatial axis (samples, channels, pages) to the end
    keep = [i for i, size in enumerate(array.shape) if size > 1 or axes[i] in "YX"]
    array = array.reshape([array.shape[i] for i in keep])
    axes = "".join(axes[i] for i in keep)
    if "Y" not in axes or "X" not in axes:
        raise ValueError(f"{path}: TIFF axes {series.axes!r} have no Y/X plane.")
    other = [i for i, axis in enumerate(axes) if axis not in "YX"]
    if len(other) > 1:
        raise ValueError(f"{path}: TIFF with axes {series.axes!r} is not a single 2D (multi-channel) image.")
    array = np.transpose(array, [axes.index("Y"), axes.index("X"), *other])
    return array


def _read_pil(image: Image.Image) -> np.ndarray:
    if image.mode in ("P", "PA"):
        image = image.convert("RGBA" if image.mode == "PA" or "transparency" in image.info else "RGB")
    elif image.mode == "1":
        image = image.convert("L")
    elif image.mode in ("CMYK", "YCbCr", "LAB", "HSV"):
        image = image.convert("RGB")
    array = np.asarray(image)
    if array.dtype.byteorder not in ("=", "|"):
        array = array.astype(array.dtype.newbyteorder("="))
    return array


def read_image_array(path: str | Path) -> np.ndarray:
    """Read an image with its stored dtype and channels as ``(H, W, C)``."""
    path = Path(path)
    if path.suffix.lower() in _TIFF_SUFFIXES:
        array = _read_tiff(path)
    else:
        with Image.open(path) as image:
            array = _read_pil(image)
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim != 3:
        raise ValueError(f"{path}: expected a 2D image with optional channels, got shape {array.shape}.")
    return array


def scale_intensity(array: np.ndarray, intensity: str) -> np.ndarray:
    """Map pixel values to float32 according to ``intensity`` (see module docstring)."""
    if intensity == "raw":
        return array.astype(np.float32)
    if intensity == "minmax":
        array = array.astype(np.float64)
        low, high = float(array.min()), float(array.max())
        if high <= low:
            return np.zeros(array.shape, dtype=np.float32)
        return ((array - low) * (255.0 / (high - low))).astype(np.float32)
    if array.dtype == np.bool_:
        return array.astype(np.float32) * 255.0
    if array.dtype == np.uint8:
        return array.astype(np.float32)
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        low, high = float(info.min), float(info.max)
        if array.dtype == np.int32 and array.size and array.min() >= 0 and array.max() <= 65535:
            low, high = 0.0, 65535.0  # PIL opens 16-bit greyscale PNGs as int32 mode "I"
        return ((array.astype(np.float64) - low) * (255.0 / (high - low))).astype(np.float32)
    return array.astype(np.float32)


def load_image(path: str | Path, channels: str = "rgb", intensity: str = "dtype"):
    """Load one 2D image: a PIL RGB image (``channels="rgb"``) or a float32 HWC array (``"native"``)."""
    path = Path(path)
    if channels == "rgb":
        try:
            with Image.open(path) as image:
                if image.mode in _EIGHT_BIT_MODES and intensity != "minmax":
                    return image.convert("RGB")
        except Exception:
            if path.suffix.lower() not in _TIFF_SUFFIXES:
                raise
        array = read_image_array(path)
        if array.shape[-1] == 2:  # grey + alpha
            array = array[..., :1]
        if array.shape[-1] not in (1, 3):
            raise ValueError(
                f"{path} has {array.shape[-1]} channels; channels='rgb' would drop some. "
                "Set channels='native' (data.channels or dataset_kwargs.channels) to keep them."
            )
        scaled = np.clip(np.rint(scale_intensity(array, intensity if intensity != "raw" else "dtype")), 0, 255)
        if not np.issubdtype(array.dtype, np.integer) and intensity == "dtype" and (array.min() < 0 or array.max() > 255):
            raise ValueError(
                f"{path} holds float values in [{float(array.min())}, {float(array.max())}], outside [0, 255]; "
                "use intensity='minmax' or channels='native'."
            )
        scaled = scaled.astype(np.uint8)
        if scaled.shape[-1] == 1:
            scaled = np.repeat(scaled, 3, axis=-1)
        return Image.fromarray(scaled, mode="RGB")
    array = read_image_array(path)
    return np.ascontiguousarray(scale_intensity(array, intensity))


def image_to_tensor(image) -> torch.Tensor:
    """Fallback without a transform: PIL image or HWC array -> float ``(C, H, W)`` tensor (values unchanged)."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[..., None]
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).permute(2, 0, 1).contiguous()
