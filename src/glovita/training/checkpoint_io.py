"""Loading glovita checkpoints."""
from __future__ import annotations

import pickle
from pathlib import Path

import torch


def load_run_checkpoint(path: str | Path, mmap: bool = False) -> dict:
    """A checkpoint written by a glovita run (last.pt, best.pt, epoch_XXXX.pt).

    Besides the weights these hold the optimizer, scheduler and RNG states (glovita and numpy objects), which
    torch's default ``weights_only`` loader rejects; they are unpickled fully, so load only checkpoints you trust.
    """
    return torch.load(path, map_location="cpu", mmap=mmap, weights_only=False)


def load_weights_file(path: str | Path) -> dict:
    """A weights file of unknown origin: the safe ``weights_only`` loader first, a full unpickle only if it fails
    (e.g. a glovita run checkpoint or a training checkpoint of another framework)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        print(f"{path} holds more than tensors (e.g. training state): loading it fully (only use trusted files).")
        return torch.load(path, map_location="cpu", weights_only=False)
