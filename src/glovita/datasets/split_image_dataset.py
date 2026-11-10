"""Shared base of the split-file image datasets (PCam, AID, ChestXray14, ...).

Each dataset module only says how a sample id becomes an image path and a label;
split/fold selection, label filtering, image loading and the returned targets
live here so that they behave the same for every dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from glovita.datasets.image_io import image_to_tensor, load_image, validate_image_modes
from glovita.datasets.splits import load_split_file


class SplitFileImageDataset(Dataset):
    """Images listed per split in a split file, labels in a labels file keyed by sample id.

    Folder layout (subclasses document their own id and path conventions)::

        root/
          images/...
          labels.json       {"<sample id>": <label>, ...}
          splits.json       {"train": [...], "val": [...], "test": [...]} or per-fold splits

    Args:
        split: "train" | "val" | "test"
        transform: optional callable applied to the loaded image
        fold: fold of a split file with several folds (see ``glovita.datasets.splits``)
        strict: if True, raise on missing labels/files; else skip them
        channels / intensity: image loading (see ``glovita.datasets.image_io``)
    """

    default_images_dir: str | None = "images"
    default_allowed_exts: tuple[str, ...] = (".png", ".jpg", ".jpeg")
    multilabel: bool = False

    def __init__(
        self,
        root,
        split,
        transform=None,
        images_dir: str | None = None,
        split_file: str = "splits.json",
        labels_file: str = "labels.json",
        allowed_exts=None,
        strict: bool = True,
        fold: str | None = None,
        channels: str = "rgb",
        intensity: str = "dtype",
    ):
        super().__init__()
        validate_image_modes(channels, intensity)
        self.root = Path(root)
        self.split = split
        self.transform = transform
        images_dir = self.default_images_dir if images_dir is None else images_dir
        self.img_dir = self.root / images_dir if images_dir else self.root
        self.allowed_exts = tuple(e.lower() for e in (allowed_exts or self.default_allowed_exts))
        self.strict = strict
        self.fold = fold
        self.channels = channels
        self.intensity = intensity

        split_path = self.root / split_file
        labels_path = self.root / labels_file
        splits = load_split_file(split_path, fold)
        if split not in splits:
            raise ValueError(f"Split '{split}' not in {split_path}. Keys: {list(splits.keys())}")
        self.img_files = [str(x) for x in splits[split]]

        label_map = self._load_label_map(labels_path)
        kept_files, kept_labels = [], []
        for sample_id in self.img_files:
            key = self._label_key(sample_id)
            if key not in label_map:
                if self.strict:
                    raise KeyError(f"Missing label for sample id '{sample_id}' in {labels_path}")
                continue
            path = self._resolve_path(sample_id)
            if path is None:
                if self.strict:
                    raise FileNotFoundError(f"Missing image for sample id '{sample_id}' under {self.img_dir}")
                continue
            kept_files.append(path)
            kept_labels.append(self._convert_label(label_map[key], sample_id))

        self.img_paths = kept_files
        if self.multilabel:
            self.labels = np.asarray(kept_labels, dtype=np.int64).reshape(len(kept_labels), -1)
        else:
            self.labels = np.asarray(kept_labels, dtype=np.int64)

    # -- hooks for dataset modules ------------------------------------------------------

    def _load_label_map(self, labels_path: Path) -> dict:
        with open(labels_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _label_key(self, sample_id: str) -> str:
        return sample_id

    def _resolve_path(self, sample_id: str) -> Path | None:
        path = self.img_dir / sample_id
        return path if path.is_file() else None

    def _convert_label(self, raw_label, sample_id: str):
        if self.multilabel:
            return [int(v) for v in raw_label]
        return int(raw_label)

    # -- Dataset API ---------------------------------------------------------------------

    def _resolve_with_extensions(self, sample_id: str) -> Path | None:
        """``img_dir / sample_id`` as given, else with each allowed extension, else any matching suffix."""
        path = self.img_dir / sample_id
        if path.is_file():
            return path
        stem = path.with_suffix("") if path.suffix.lower() in self.allowed_exts else path
        for ext in self.allowed_exts:
            candidate = Path(str(stem) + ext)
            if candidate.is_file():
                return candidate
        for candidate in stem.parent.glob(f"{stem.name}.*"):
            if candidate.is_file() and candidate.suffix.lower() in self.allowed_exts:
                return candidate
        return None

    def __getitem__(self, idx):
        img = load_image(self.img_paths[idx], self.channels, self.intensity)
        img = self.transform(img) if self.transform else image_to_tensor(img)
        if self.multilabel:
            y = torch.from_numpy(self.labels[idx])
        else:
            y = int(self.labels[idx])
        return img, y

    def __len__(self):
        return len(self.img_paths)
