"""Readers for the images and masks that explanations are drawn on and compared with.

A reader serves one directory of per-case files (`<directory>/<case_id><suffix>`; case ids may contain
sub-directories). All readers share one interface, in the image grid of the case (spatial axes as stored,
channel first):

    exists(case_id)                       is there a file for the case
    shape(case_id)                        spatial shape at full resolution (level 0 of a slide pyramid)
    read(case_id, region=None)            first channel, of the whole image or of `region` (slices; ints drop an axis)
    read_channels(case_id, region=None)   all channels, (C, *spatial)
    downsampled(case_id, max_size, channels=False)
                                          the image (or its first channel) with at most `max_size` voxels/pixels and
                                          the scale per axis (downsampled / full shape); slides use a pyramid level
    level_downsamples(case_id)            downsample factor (level-0 pixels per level pixel) of every pyramid level
    read_region(case_id, start, size, level=0, fill=0)
                                          all channels (C, *size) of the box at level-0 `start` with `size` pixels of
                                          pyramid `level` (parts outside the image are `fill`)

Formats:

- `blosc2`: channel-first .b2nd arrays (C, *spatial) as written by the generic 3D dataset pipeline;
- `image`: 2D .png/.jpg/.jpeg/.bmp files (Pillow; palette masks give their label indices);
- `nifti`: .nii/.nii.gz (nibabel); arrays are returned in reversed axis order (z, y, x), the order of
  SimpleITK and nnU-Net, with a 4th (channel) axis first;
- `slide`: whole-slide images and other (pyramidal) TIFFs: .svs/.ndpi/.scn/.bif/.mrxs/.tif/.tiff (OpenSlide or
  TiffSlide if installed, else tifffile, which reads TIFF-based formats only and whole pyramid levels).

New formats implement the same methods and are registered in READERS.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _subsample(array: np.ndarray, max_size: int, spatial_axes: tuple[int, ...]) -> tuple[np.ndarray, tuple[float, ...]]:
    """Every k-th voxel along the spatial axes (the same k everywhere) so that at most `max_size` voxels remain."""
    spatial = [array.shape[a] for a in spatial_axes]
    step = 1
    while int(np.prod([-(-s // step) for s in spatial])) > max_size:
        step += 1
    if step == 1:
        return array, (1.0,) * len(spatial)
    index = [slice(None)] * array.ndim
    for a in spatial_axes:
        index[a] = slice(None, None, step)
    small = array[tuple(index)]
    return small, tuple(small.shape[a] / s for a, s in zip(spatial_axes, spatial))


class _FileReader:
    suffixes: tuple[str, ...] = ()

    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def path(self, case_id: str) -> Path | None:
        for suffix in self.suffixes:
            path = self.directory / f"{case_id}{suffix}"
            if path.exists():
                return path
        return None

    def exists(self, case_id: str) -> bool:
        return self.path(case_id) is not None

    def _array(self, case_id: str):
        """The image as a channel-first array or a lazily sliced array-like (C, *spatial)."""
        raise NotImplementedError

    def shape(self, case_id: str) -> tuple[int, ...]:
        return tuple(int(s) for s in self._array(case_id).shape[1:])

    def read(self, case_id: str, region: tuple | None = None) -> np.ndarray:
        return np.asarray(self._array(case_id)[(0, *(region or ()))])

    def read_channels(self, case_id: str, region: tuple | None = None) -> np.ndarray:
        return np.asarray(self._array(case_id)[(slice(None), *(region or ()))])

    def downsampled(self, case_id: str, max_size: int, channels: bool = False) -> tuple[np.ndarray, tuple[float, ...]]:
        array = self.read_channels(case_id) if channels else self.read(case_id)
        axes = tuple(range(1, array.ndim)) if channels else tuple(range(array.ndim))
        return _subsample(array, max_size, axes)

    def level_downsamples(self, case_id: str) -> list[float]:
        return [1.0]

    def read_region(self, case_id: str, start, size, level: int = 0, fill: float = 0) -> np.ndarray:
        if level != 0:
            raise ValueError(f"{type(self).__name__} has no pyramid levels (level {level} requested)")
        array = self._array(case_id)
        shape = array.shape[1:]
        src = tuple(slice(min(max(int(a), 0), n), min(max(int(a) + int(b), 0), n)) for a, b, n in zip(start, size, shape))
        region = np.asarray(array[(slice(None), *src)])
        return _pad_region(region, start, size, src, fill)


def _pad_region(region: np.ndarray, start, size, src: tuple, fill: float) -> np.ndarray:
    """Place `region` (C, *read) read at the clipped slices `src` into a (C, *size) array filled with `fill`."""
    if tuple(region.shape[1:]) == tuple(int(b) for b in size):
        return region
    out = np.full((region.shape[0], *[int(b) for b in size]), fill, dtype=region.dtype)
    dst = tuple(slice(sl.start - int(a), sl.start - int(a) + n) for sl, a, n in zip(src, start, region.shape[1:]))
    out[(slice(None), *dst)] = region
    return out


class Blosc2Reader(_FileReader):
    """Channel-first .b2nd arrays (C, *spatial) as written by the generic 3D dataset pipeline."""

    suffixes = (".b2nd",)

    def _array(self, case_id: str):
        from glovita.datasets.blosc2io import Blosc2IO

        # memory-mapped with read-ahead; a single reader, so a few decompression threads pay off
        return Blosc2IO.open(self.path(case_id), num_threads=4)


class ImageReader(_FileReader):
    """2D images (.png, .jpg, ...) via Pillow: (C, H, W); palette images (label masks) give their indices."""

    suffixes = (".png", ".jpg", ".jpeg", ".bmp", ".PNG", ".JPG", ".JPEG")

    def _array(self, case_id: str):
        from PIL import Image

        with Image.open(self.path(case_id)) as image:
            array = np.asarray(image if image.mode in ("L", "P", "I", "I;16", "F", "1") else image.convert("RGB"))
        return array[None] if array.ndim == 2 else np.moveaxis(array, -1, 0)


class NiftiReader(_FileReader):
    """NIfTI volumes via nibabel, in reversed axis order (z, y, x) like SimpleITK / nnU-Net; 4D files: channel first."""

    suffixes = (".nii.gz", ".nii")

    def _array(self, case_id: str):
        import nibabel

        data = np.asanyarray(nibabel.load(str(self.path(case_id))).dataobj)
        if data.ndim == 4:  # (x, y, z, c) -> (c, z, y, x)
            return np.transpose(data, (3, 2, 1, 0))
        return np.transpose(data)[None]


class SlideReader(_FileReader):
    """Whole-slide images and (pyramidal) TIFFs, read through OpenSlide, TiffSlide or tifffile.

    `shape` is level 0 (H, W); `downsampled` reads the pyramid level that fits `max_size` pixels, so
    gigapixel slides are never loaded at full resolution. Region reads at level 0 use OpenSlide/TiffSlide
    when available; with tifffile they read the whole level 0 page (fine for small images only).
    """

    suffixes = (".svs", ".ndpi", ".scn", ".bif", ".mrxs", ".vms", ".vmu", ".svslide", ".tif", ".tiff")

    def _slide(self, case_id: str):
        cached = getattr(self, "_slide_cache", None)
        if cached is not None and cached[0] == case_id:
            return cached[1]
        slide = self._open_slide(case_id)
        self._slide_cache = (case_id, slide)  # one case at a time (tile reads open it once)
        return slide

    def _open_slide(self, case_id: str):
        path = str(self.path(case_id))
        for module in ("openslide", "tiffslide"):
            try:
                backend = __import__(module)
            except ImportError:
                continue
            try:
                return backend.open_slide(path) if module == "openslide" else backend.TiffSlide(path)
            except Exception:  # not a slide this backend can read (e.g. a plain TIFF for OpenSlide)
                continue
        return None

    def _tiff_levels(self, case_id: str) -> list:
        import tifffile

        tif = tifffile.TiffFile(str(self.path(case_id)))
        series = tif.series[0]
        return list(getattr(series, "levels", None) or [series])

    @staticmethod
    def _channel_first(array: np.ndarray) -> np.ndarray:
        if array.ndim == 2:
            return array[None]
        if array.shape[-1] <= 4 and array.shape[0] > 4:  # (H, W, C)
            array = np.moveaxis(array, -1, 0)
        return array[:3] if array.shape[0] == 4 else array  # drop alpha

    @staticmethod
    def _spatial(shape: tuple[int, ...]) -> tuple[int, int]:
        if len(shape) == 2:
            return int(shape[0]), int(shape[1])
        if shape[-1] <= 4 and shape[0] > 4:
            return int(shape[0]), int(shape[1])
        return int(shape[-2]), int(shape[-1])

    def shape(self, case_id: str) -> tuple[int, ...]:
        slide = self._slide(case_id)
        if slide is not None:
            width, height = slide.dimensions
            return int(height), int(width)
        return self._spatial(tuple(self._tiff_levels(case_id)[0].shape))

    def read_channels(self, case_id: str, region: tuple | None = None) -> np.ndarray:
        slide = self._slide(case_id)
        if slide is not None and region is not None and all(isinstance(r, slice) for r in region):
            height, width = self.shape(case_id)
            rows, cols = (r.indices(n) for r, n in zip(region, (height, width)))
            image = slide.read_region((cols[0], rows[0]), 0, (cols[1] - cols[0], rows[1] - rows[0]))
            return self._channel_first(np.asarray(image.convert("RGB")))
        if slide is not None:
            width, height = slide.dimensions
            array = self._channel_first(np.asarray(slide.read_region((0, 0), 0, (width, height)).convert("RGB")))
        else:
            array = self._channel_first(np.asarray(self._tiff_levels(case_id)[0].asarray()))
        return array[(slice(None), *(region or ()))]

    def read(self, case_id: str, region: tuple | None = None) -> np.ndarray:
        return self.read_channels(case_id, region)[0]

    def level_downsamples(self, case_id: str) -> list[float]:
        slide = self._slide(case_id)
        if slide is not None:
            return [float(d) for d in slide.level_downsamples]
        full = self._spatial(tuple(self._tiff_levels(case_id)[0].shape))
        return [full[0] / self._spatial(tuple(level.shape))[0] for level in self._tiff_levels(case_id)]

    def read_region(self, case_id: str, start, size, level: int = 0, fill: float = 0) -> np.ndarray:
        """(C, h, w) of pyramid `level` at level-0 `start` (row, column); with tifffile the level is read whole once per case."""
        slide = self._slide(case_id)
        size = tuple(int(b) for b in size)
        if slide is not None:
            image = np.asarray(slide.read_region((int(start[1]), int(start[0])), int(level), (size[1], size[0])))
            if image.ndim == 3 and image.shape[-1] == 4:  # outside the slide: transparent
                outside = image[..., 3] == 0
                image = image[..., :3].copy()
                image[outside] = fill
            return self._channel_first(image) if image.ndim == 3 else image[None]
        key = (case_id, int(level))
        if getattr(self, "_level_cache", (None, None))[0] != key:
            levels = self._tiff_levels(case_id)
            self._level_cache = (key, self._channel_first(np.asarray(levels[int(level)].asarray())))
        array = self._level_cache[1]
        factor = self.level_downsamples(case_id)[int(level)]
        origin = [int(round(int(a) / factor)) for a in start]
        src = tuple(slice(min(max(a, 0), n), min(max(a + b, 0), n)) for a, b, n in zip(origin, size, array.shape[1:]))
        return _pad_region(array[(slice(None), *src)], origin, size, src, fill)

    def downsampled(self, case_id: str, max_size: int, channels: bool = False) -> tuple[np.ndarray, tuple[float, ...]]:
        full = self.shape(case_id)
        slide = self._slide(case_id)
        if slide is not None:
            sizes = [(int(h), int(w)) for w, h in slide.level_dimensions]
            level = next((i for i, (h, w) in enumerate(sizes) if h * w <= max_size), len(sizes) - 1)
            height, width = sizes[level]
            array = self._channel_first(np.asarray(slide.read_region((0, 0), level, (width, height)).convert("RGB")))
        else:
            levels = self._tiff_levels(case_id)
            sizes = [self._spatial(tuple(level.shape)) for level in levels]
            level = next((i for i, (h, w) in enumerate(sizes) if h * w <= max_size), len(sizes) - 1)
            array = self._channel_first(np.asarray(levels[level].asarray()))
        array, _ = _subsample(array, max_size, (1, 2))
        scale = tuple(s / f for s, f in zip(array.shape[1:], full))
        return (array if channels else array[0]), scale


READERS = {"blosc2": Blosc2Reader, "image": ImageReader, "nifti": NiftiReader, "slide": SlideReader}


def build_reader(directory: Path | None, image_format: str = "auto"):
    """Reader for `directory`, or None if it does not exist. `auto` picks the format from the file suffixes (recursively)."""
    if directory is None or not Path(directory).is_dir():
        return None
    if image_format != "auto":
        return READERS[image_format](directory)
    for path in Path(directory).rglob("*"):
        if path.is_file():
            for reader_cls in READERS.values():
                if any(path.name.endswith(suffix) for suffix in reader_cls.suffixes):
                    return reader_cls(directory)
    raise ValueError(f"No supported image files in {directory} (formats: {', '.join(READERS)}).")


def resample_nearest(array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Nearest-neighbour resampling of a label map (or any array) to `shape` (voxel centres aligned)."""
    if tuple(array.shape) == tuple(shape):
        return array
    index = [np.minimum(((np.arange(n) + 0.5) * s / n).astype(np.int64), s - 1) for s, n in zip(array.shape, shape)]
    return array[np.ix_(*index)]
