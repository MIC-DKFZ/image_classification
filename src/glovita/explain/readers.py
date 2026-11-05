"""Readers for the images and masks that bag instances refer to.

A reader serves one directory of per-case files and returns the first channel of an image (or a
region of it) in the same grid as the bag geometry. New formats (e.g. whole-slide images) are added
by implementing the same three methods and registering the class in READERS.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Blosc2Reader:
    """Channel-first .b2nd arrays (C, *spatial) as written by the generic 3D dataset pipeline."""

    suffix = ".b2nd"

    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def exists(self, case_id: str) -> bool:
        return (self.directory / f"{case_id}{self.suffix}").exists()

    def _open(self, case_id: str):
        import blosc2

        return blosc2.open(str(self.directory / f"{case_id}{self.suffix}"), mode="r")

    def shape(self, case_id: str) -> tuple[int, ...]:
        return tuple(int(s) for s in self._open(case_id).shape[1:])

    def read(self, case_id: str, region: tuple[slice, ...] | None = None) -> np.ndarray:
        """First channel of the whole image, or of `region` (slices over the spatial axes; ints drop an axis)."""
        array = self._open(case_id)
        return np.asarray(array[(0, *(region or ()))])


READERS = {"blosc2": Blosc2Reader}


def build_reader(directory: Path | None, image_format: str = "auto"):
    """Reader for `directory`, or None if it does not exist. `auto` picks the format from the file suffixes."""
    if directory is None or not Path(directory).is_dir():
        return None
    if image_format != "auto":
        return READERS[image_format](directory)
    for reader_cls in READERS.values():
        if next(Path(directory).glob(f"*{reader_cls.suffix}"), None) is not None:
            return reader_cls(directory)
    raise ValueError(f"No supported image files in {directory} (formats: {', '.join(READERS)}).")
