"""Sub-instance explanations: re-encode explained instances and split their relevance over the encoder tokens.

This works for bags whose instance feature is the mean of the encoder's output tokens (nnFoundation
PRIMUS: 8^3-voxel tokens, ResEnc: last-stage feature map), as written by glovita_extract_bags. The
patch size stays the one the encoder was trained on; the finer resolution comes from the tokens.
Features taken from a CLS token (e.g. Curia slice bags) cannot be split this way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from glovita.explain.geometry import bag_attr


def crop_padded(volume: np.ndarray, start, size, fill: float) -> np.ndarray:
    """Crop `size` at `start` from the (spatial) volume; parts outside the volume are filled with `fill`."""
    out = np.full(tuple(int(s) for s in size), fill, dtype=np.float32)
    src = tuple(slice(max(int(s), 0), min(int(s) + int(n), dim)) for s, n, dim in zip(start, size, volume.shape))
    dst = tuple(slice(a.start - int(s), a.stop - int(s)) for a, s in zip(src, start))
    out[dst] = volume[src]
    return out


def token_box_starts(patch_start, grid: tuple[int, ...], token_size) -> np.ndarray:
    """Start of every token box of a patch, in the C order of `grid` (the order of grid.flatten())."""
    offsets = np.stack(np.meshgrid(*[np.arange(g) for g in grid], indexing="ij"), axis=-1).reshape(-1, len(grid))
    return np.asarray(patch_start) + offsets * np.asarray(token_size)


class VolumePatchTokens:
    """Output token grids of 3D patches, recomputed with the bag's nnFoundation encoder (glovita_extract_bags)."""

    def __init__(self, checkpoint: Path, patch_size: tuple[int, ...], precision: str, device: torch.device, batch_size: int = 2):
        from glovita.configs.model import nnFoundationEncoderConfig
        from glovita.models.factory import build_encoder

        self.patch_size = tuple(int(p) for p in patch_size)
        self.device = device
        self.batch_size = batch_size
        self.autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[precision]
        config = nnFoundationEncoderConfig(checkpoint_path=checkpoint, input_shape=self.patch_size)
        self.encoder = build_encoder(config).eval().to(device)

    @classmethod
    def from_attrs(cls, attrs: dict, map_path, device: torch.device, batch_size: int = 2) -> VolumePatchTokens:
        if "checkpoint" not in attrs or "patch_size" not in attrs:
            raise ValueError(
                "Token relevance needs bags from glovita_extract_bags (attributes 'checkpoint' and 'patch_size'); "
                "features from a CLS token cannot be split into tokens."
            )
        return cls(map_path(bag_attr(attrs, "checkpoint")), bag_attr(attrs, "patch_size"), attrs.get("precision", "bf16"), device, batch_size)

    @torch.no_grad()
    def __call__(self, volume: np.ndarray, starts: np.ndarray) -> torch.Tensor:
        """Token grids (k, D, *grid) on the CPU for the patches starting at `starts` (k, 3), padded as in extraction."""
        fill = float(volume.min())  # extraction pads volumes smaller than a patch with the volume minimum
        grids = []
        for i in range(0, len(starts), self.batch_size):
            batch = np.stack([crop_padded(volume, s, self.patch_size, fill) for s in starts[i : i + self.batch_size]])
            x = torch.from_numpy(batch).unsqueeze(1).to(self.device)
            with torch.autocast(self.device.type, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None):
                grids.append(self.encoder.forward_token_grid(x).float().cpu())
        return torch.cat(grids)

    def token_size(self, grid: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(p // g for p, g in zip(self.patch_size, grid))
