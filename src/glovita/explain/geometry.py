"""Where the instances of a bag live in their case's image: one axis-aligned box per instance.

Every bag layout maps to boxes in the image grid (voxel or pixel units, axes as stored in the image):
a 3D patch is a box of the patch size, a slice is a box that is one voxel thick along the slicing
axis and spans the full extent of the other axes, a 2D tile is a box of the tile size. The geometry
is read from the attributes of the bag HDF5 file:

    instance_size   list, one entry per image axis; -1 means the full extent of that axis. In units of the
                    full-resolution image grid (level 0 of a slide pyramid).
    image_axes      axis names of the image grid (e.g. "zyx", "yx"), used for labels and `coords_axes`
    coords_axes     optional: axis order of `coords` if it differs from `image_axes` (e.g. "xy" for
                    whole-slide tools that store (x, y) = (column, row))

`coords` holds the box starts (N, ndim), or (N,) indices along the single axis whose size is not -1.
Files written before these attributes existed are recognised from `patch_size` (3D patches) and
`plane` (slices of an LPS volume) as written by glovita_extract_bags / glovita_extract_slice_bags.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass

import numpy as np

_PLANE_AXIS = {"axial": 0, "coronal": 1, "sagittal": 2}


def bag_attr(attrs: dict, key: str):
    """Attribute of a bag HDF5 file; JSON-encoded lists and dicts are decoded."""
    value = attrs.get(key)
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str) and value.startswith(("[", "{")):
        value = json.loads(value)
    return value


@dataclass(frozen=True)
class BagGeometry:
    """Instance box size per image axis (-1 = full extent) and the axis names."""

    instance_size: tuple[int, ...]
    image_axes: str
    coords_axes: str | None = None

    @property
    def ndim(self) -> int:
        return len(self.instance_size)

    @property
    def stack_axis(self) -> int | None:
        """The axis along which the instances are stacked when they span all other axes (slices, frames)."""
        sized = [a for a, s in enumerate(self.instance_size) if s != -1]
        return sized[0] if len(sized) == 1 else None

    @classmethod
    def from_attrs(cls, attrs: dict) -> BagGeometry | None:
        """Geometry from bag file attributes, or None if the instances have no known position."""
        size = bag_attr(attrs, "instance_size")
        if size is not None:
            size = tuple(int(s) for s in size)
            default_axes = "zyx"[-len(size):] if len(size) <= 3 else "".join(f"a{i}" for i in range(len(size)))
            image_axes = bag_attr(attrs, "image_axes") or default_axes
            coords_axes = bag_attr(attrs, "coords_axes")
            if coords_axes is not None and sorted(coords_axes) != sorted(image_axes):
                raise ValueError(f"coords_axes {coords_axes!r} must be a permutation of image_axes {image_axes!r}.")
            return cls(size, image_axes, coords_axes if coords_axes != image_axes else None)
        plane = bag_attr(attrs, "plane")
        if plane is not None:  # glovita_extract_slice_bags (LPS volumes)
            size = [-1, -1, -1]
            size[_PLANE_AXIS[plane]] = 1
            return cls(tuple(size), "zyx")
        patch_size = bag_attr(attrs, "patch_size")
        if patch_size is not None:  # glovita_extract_bags
            return cls(tuple(int(p) for p in patch_size), "zyx")
        return None

    def boxes(self, coords: np.ndarray, image_shape: tuple[int, ...] | None = None) -> InstanceBoxes:
        """Boxes of one bag. Full-extent axes need the image shape (taken as 1 voxel without it)."""
        coords = np.asarray(coords)
        n = len(coords)
        if coords.ndim == 1:
            axis = self.stack_axis
            if axis is None:
                raise ValueError(f"1-D coords need exactly one sized axis, got instance_size={self.instance_size}.")
            start = np.zeros((n, self.ndim), dtype=np.int64)
            start[:, axis] = coords
        else:
            start = coords.astype(np.int64)
            if self.coords_axes is not None:
                start = start[:, [self.coords_axes.index(a) for a in self.image_axes]]
        size = np.tile(np.array(self.instance_size, dtype=np.int64), (n, 1))
        full = size == -1
        if full.any():
            extent = np.array(image_shape if image_shape is not None else [1] * self.ndim, dtype=np.int64)
            size[full] = np.broadcast_to(extent, size.shape)[full]
        return InstanceBoxes(start, size)


@dataclass
class InstanceBoxes:
    """Boxes (start, size), both (N, ndim), in image grid units. Starts may be negative (padded instances)."""

    start: np.ndarray
    size: np.ndarray

    def __len__(self) -> int:
        return len(self.start)

    @property
    def ndim(self) -> int:
        return self.start.shape[1]

    def clipped(self, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Start and stop of every box clipped to the image (empty boxes have stop == start)."""
        lo = np.clip(self.start, 0, np.array(shape))
        hi = np.clip(self.start + self.size, lo, np.array(shape))
        return lo, hi

    def centers(self, shape: tuple[int, ...]) -> np.ndarray:
        lo, hi = self.clipped(shape)
        return np.maximum(lo + hi - 1, 0) // 2

    def scaled(self, scale) -> InstanceBoxes:
        """The boxes on a grid with `scale` voxels per image voxel and axis (e.g. a downsampled mask); at least 1 voxel wide."""
        scale = np.asarray(scale, dtype=np.float64)
        if np.all(scale == 1):
            return self
        start = np.floor(self.start * scale).astype(np.int64)
        stop = np.ceil((self.start + self.size) * scale).astype(np.int64)
        return InstanceBoxes(start, np.maximum(stop - start, 1))

    def density(self, values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        """Value per voxel on a grid of `shape`, each box's value spread uniformly over its clipped extent, summed."""
        lo, hi = self.clipped(shape)
        volume = np.prod(hi - lo, axis=1)
        hit = volume > 0
        density = np.asarray(values, dtype=np.float64)[hit] / volume[hit]
        diff = np.zeros([s + 1 for s in shape])
        for corner in itertools.product((0, 1), repeat=len(shape)):
            index = tuple(np.where(c, hi[hit, a], lo[hit, a]) for a, c in enumerate(corner))
            np.add.at(diff, index, (-1) ** sum(corner) * density)
        for axis in range(len(shape)):
            diff = diff.cumsum(axis=axis)
        return diff[tuple(slice(0, s) for s in shape)]

    def extent(self) -> tuple[int, ...]:
        """Smallest image shape that holds all boxes (used when the image is not available)."""
        return tuple(int(v) for v in np.maximum((self.start + self.size).max(axis=0), 1))

    def count_inside(self, mask: np.ndarray) -> np.ndarray:
        """Number of mask voxels inside every box, from a summed-area table over the mask's bounding box."""
        nonzero = np.nonzero(mask)
        if len(nonzero[0]) == 0:
            return np.zeros(len(self), dtype=np.int64)
        origin = np.array([c.min() for c in nonzero])
        end = np.array([c.max() + 1 for c in nonzero])
        table = np.pad(mask[tuple(slice(a, b) for a, b in zip(origin, end))], [(1, 0)] * mask.ndim).astype(np.int64)
        for axis in range(mask.ndim):
            table = table.cumsum(axis=axis)
        lo, hi = self.clipped(mask.shape)
        lo, hi = np.clip(lo - origin, 0, end - origin), np.clip(hi - origin, 0, end - origin)
        counts = np.zeros(len(self), dtype=np.int64)
        for corner in itertools.product((0, 1), repeat=mask.ndim):
            index = tuple(np.where(c, hi[:, a], lo[:, a]) for a, c in enumerate(corner))
            counts += (-1) ** (mask.ndim - sum(corner)) * table[index]
        return counts

    def profile(self, values: np.ndarray, axis: int, length: int) -> np.ndarray:
        """Values spread uniformly over each box's (clipped) extent along one axis, summed: value per unit length."""
        lo = np.clip(self.start[:, axis], 0, length)
        hi = np.clip(self.start[:, axis] + self.size[:, axis], 0, length)
        valid = hi > lo
        rate = np.asarray(values, dtype=np.float64)[valid] / (hi - lo)[valid]
        diff = np.zeros(length + 1)
        np.add.at(diff, lo[valid], rate)
        np.add.at(diff, hi[valid], -rate)
        return np.cumsum(diff)[:length]

    def plane(self, values: np.ndarray, axis: int, index: int, shape: tuple[int, ...]) -> np.ndarray:
        """Density (value per voxel, spread uniformly over each clipped box) on the plane `index` of `axis`."""
        lo, hi = self.clipped(shape)
        volume = np.prod(hi - lo, axis=1)
        hit = (lo[:, axis] <= index) & (index < hi[:, axis]) & (volume > 0)
        density = np.asarray(values, dtype=np.float64)[hit] / volume[hit]
        other = [a for a in range(self.ndim) if a != axis]
        diff = np.zeros([shape[a] + 1 for a in other])
        for corner in itertools.product((0, 1), repeat=len(other)):
            corner_index = tuple(np.where(c, hi[hit, a], lo[hit, a]) for a, c in zip(other, corner))
            np.add.at(diff, corner_index, (-1) ** sum(corner) * density)
        for k in range(len(other)):
            diff = diff.cumsum(axis=k)
        return diff[tuple(slice(0, shape[a]) for a in other)]
