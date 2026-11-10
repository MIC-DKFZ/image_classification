"""Geometry helpers of sub-instance (token) explanations.

Token relevance splits an instance's relevance over the encoder's output tokens when the instance feature
is their mean (nnFoundation PRIMUS: 8^3-voxel tokens, ResEnc: last-stage feature map, as written by
glovita_extract_bags). The tokens are computed by the instance adapter of the bag file
(glovita.explain.instance_input), which also carries relevance down to the image. Features taken from a
CLS token (e.g. Curia slice bags) cannot be split into tokens.
"""

from __future__ import annotations

import math

import numpy as np


def crop_padded(volume: np.ndarray, start, size, fill: float) -> np.ndarray:
    """Crop `size` at `start` from the (spatial) volume; parts outside the volume are filled with `fill`."""
    out = np.full(tuple(int(s) for s in size), fill, dtype=np.float32)
    src = tuple(slice(max(int(s), 0), min(int(s) + int(n), dim)) for s, n, dim in zip(start, size, volume.shape))
    dst = tuple(slice(a.start - int(s), a.stop - int(s)) for a, s in zip(src, start))
    if all(a.stop > a.start for a in src):
        out[dst] = volume[src]
    return out


def crop_channels(volume: np.ndarray, start, size, fill: float) -> np.ndarray:
    """`crop_padded` of every channel of a channel-first volume (C, *spatial): (C, *size)."""
    return np.stack([crop_padded(channel, start, size, fill) for channel in volume])


def token_size(patch_size, grid) -> tuple[int, ...]:
    """Voxels per token and axis: the encoder's total stride (ceil for grids of padded convolutions)."""
    return tuple(math.ceil(int(p) / int(g)) for p, g in zip(patch_size, grid))


def token_box_starts(patch_start, grid: tuple[int, ...], token_size) -> np.ndarray:
    """Start of every token box of a patch, in the C order of `grid` (the order of grid.flatten())."""
    offsets = np.stack(np.meshgrid(*[np.arange(g) for g in grid], indexing="ij"), axis=-1).reshape(-1, len(grid))
    return np.asarray(patch_start) + offsets * np.asarray(token_size)
