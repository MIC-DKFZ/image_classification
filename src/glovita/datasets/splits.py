"""Split files and cross-validation folds, shared by every dataset.

A split file maps split names to sample ids. Three layouts are accepted:

- a single split: ``{"train": [...], "val": [...], "test": [...]}``
- a list of per-fold splits: ``[{"train": [...], "val": [...]}, {...}, ...]``;
  ``data.fold`` is the list index
- a dict of per-fold splits: ``{"0": {"train": [...], "val": [...]}, "1": {...}}``;
  ``data.fold`` is the key

``fold`` selects one fold. A single split counts as one fold named ``"0"``, so
``fold=None`` and ``fold="0"`` both select it (``glovita_train`` runs fold ``"0"``
when no cross-validation is requested); any other fold is an error, because a
file without folds cannot provide it. ``fold=None`` with several folds is an
error as well, instead of silently training on the first one.
"""
from __future__ import annotations

import json
from pathlib import Path


def _is_single_split(payload: dict) -> bool:
    return all(isinstance(value, list) for value in payload.values())


def _is_fold_dict(payload: dict) -> bool:
    return bool(payload) and all(isinstance(value, dict) for value in payload.values())


def fold_names(payload) -> list[str]:
    """Names of the folds in a parsed split file (``["0"]`` for a single split)."""
    if isinstance(payload, list):
        return [str(k) for k in range(len(payload))]
    if isinstance(payload, dict) and _is_fold_dict(payload):
        return [str(k) for k in payload]
    return ["0"]


def select_fold(payload, fold: str | int | None = None, *, source: str | Path = "split file") -> dict[str, list]:
    """Return ``{split_name: ids}`` of one fold of a parsed split file (layouts in the module docstring)."""
    fold = None if fold is None else str(fold)
    if isinstance(payload, list):
        if not payload or not all(isinstance(entry, dict) for entry in payload):
            raise ValueError(f"{source} is a list but not a non-empty list of per-fold split dicts.")
        if fold is None:
            if len(payload) == 1:
                return payload[0]
            raise ValueError(
                f"{source} defines {len(payload)} folds; set data.fold to one of 0..{len(payload) - 1} "
                "(or training.cv_folds to run them all)."
            )
        try:
            index = int(fold)
        except ValueError:
            raise ValueError(f"data.fold={fold!r} is not a fold index of {source} (folds 0..{len(payload) - 1}).") from None
        if not 0 <= index < len(payload):
            raise ValueError(f"data.fold={fold!r} is out of range: {source} defines folds 0..{len(payload) - 1}.")
        return payload[index]
    if not isinstance(payload, dict):
        raise TypeError(f"{source} must contain a JSON object or a list of per-fold objects, got {type(payload).__name__}.")
    if _is_fold_dict(payload):
        if fold is None:
            if len(payload) == 1:
                return next(iter(payload.values()))
            raise ValueError(f"{source} defines folds {sorted(payload)}; set data.fold to one of them.")
        if fold not in payload:
            raise ValueError(f"data.fold={fold!r} is not a fold of {source}; available folds: {sorted(payload)}.")
        return payload[fold]
    if not _is_single_split(payload):
        raise ValueError(f"{source} must map split names to lists of sample ids (or contain per-fold splits).")
    if fold not in (None, "0"):
        raise ValueError(
            f"data.fold={fold!r} was requested, but {source} has no folds (a single train/val/test split). "
            "Write a list of per-fold splits to use cross-validation, or leave data.fold unset."
        )
    return payload


def load_split_file(split_path: str | Path, fold: str | int | None = None) -> dict[str, list]:
    """Read a split file and return ``{split_name: ids}`` of the requested fold."""
    split_path = Path(split_path)
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    with split_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return select_fold(payload, fold, source=split_path)


def split_names(split_path: str | Path, fold: str | int | None = None) -> set[str]:
    """Split names available in ``split_path`` for ``fold`` (empty when the file does not exist)."""
    split_path = Path(split_path)
    if not split_path.exists():
        return set()
    return set(load_split_file(split_path, fold))


def check_no_folds(fold: str | int | None, source: str) -> None:
    """Raise when a fold other than the default is requested from a dataset that has no folds."""
    if fold is not None and str(fold) != "0":
        raise ValueError(
            f"data.fold={str(fold)!r} was requested, but {source} has no cross-validation folds. "
            "Leave data.fold unset and training.cv_folds at 1."
        )
