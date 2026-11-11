import functools
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from glovita.datasets.blosc2io import Blosc2IO
from glovita.datasets.splits import load_split_file

# kept for existing imports: one fold of a split file, see glovita.datasets.splits
load_split = load_split_file

# per-case metadata read to estimate the median spacing when dataset.json has no numeric one
MAX_SPACING_CASES = 200


def _spacing3(value):
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            spacing = tuple(float(v) for v in value)
        except (TypeError, ValueError):
            return None
        if all(v > 0 for v in spacing):
            return spacing
    return None


@functools.lru_cache(maxsize=32)
def dataset_spacing(root, images_dir: str = "images") -> tuple[float, float, float] | None:
    """Voxel spacing of a generic 3D dataset in the volumes' spatial axis order, for anisotropy-aware augmentation.

    Read from dataset.json: ``median_spacing``, else ``spacing`` (both a list of three numbers in array axis order,
    e.g. (z, y, x) for (C, z, y, x) volumes). Without a numeric value (e.g. per-case spacings), the median of the
    ``spacing`` entries in the per-case .b2nd metadata (up to MAX_SPACING_CASES cases, evenly spread) is used.
    None when no spacing is known: the 3D policies then judge anisotropy from patch_size.
    """
    root = Path(root)
    dataset_json = root / "dataset.json"
    meta = json.loads(dataset_json.read_text()) if dataset_json.exists() else {}
    for key in ("median_spacing", "spacing"):
        spacing = _spacing3(meta.get(key))
        if spacing is not None:
            return spacing
    files = sorted((root / images_dir).glob("*.b2nd")) if (root / images_dir).is_dir() else []
    if not files:
        return None
    step = max(1, len(files) // MAX_SPACING_CASES)
    spacings = []
    for path in files[::step][:MAX_SPACING_CASES]:
        try:
            _, case_meta = Blosc2IO.load(str(path), mode="r")
        except Exception:  # noqa: BLE001 - unreadable metadata: no spacing from this case
            continue
        spacing = _spacing3(case_meta.get("spacing"))
        if spacing is not None:
            spacings.append(spacing)
    if not spacings:
        return None
    median = tuple(round(float(v), 4) for v in np.median(np.asarray(spacings), axis=0))
    if len(spacings) < len(files[::step][:MAX_SPACING_CASES]):
        warnings.warn(f"{root}: only {len(spacings)} sampled cases have a spacing in their metadata; median {median}.")
    return median


class Generic3DDataset(Dataset):
    def __init__(
        self,
        root,
        split,
        transform=None,
        fold=None,
        subtask="multiclass",
        images_dir="images",
        split_file="splits.json",
        labels_file="labels.json",
    ):
        """
        Generic 3D volume dataset for preprocessed blosc2 files.

        Folder layout:
            root/
              images/
                case_001.b2nd       channel-first volume (C, X, Y, Z); a channel-less (X, Y, Z)
                                    volume gets a leading channel axis of size 1
                ...
              dataset.json      {"num_classes": 3, "subtask": "multiclass"}
              labels.json       {"case_001": [0, 1, 0], ...}
              splits.json       {"train": [...], "val": [...], "test": [...]} or per-fold splits
                              (a list, or a dict keyed by fold name; see glovita.datasets.splits)

        Labels:
            multiclass: one-hot list (argmax is used) or integer class index
            multilabel: multi-hot list

        Volumes are returned as float32 whatever their stored dtype (int16, float16, ...).

        Args:
            split: "train" | "val" | "test"
            transform: optional callable applied to the volume tensor
            fold: fold of a split file with several folds; None only when the file has one fold
        """
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.subtask = subtask
        self.img_dir = self.root / images_dir

        splits = load_split_file(self.root / split_file, fold)
        if split not in splits:
            raise ValueError(f"Split '{split}' not in {self.root / split_file}. Keys: {list(splits.keys())}")
        self.case_ids = [str(x) for x in splits[split]]

        with open(self.root / labels_file, "r", encoding="utf-8") as f:
            label_map = json.load(f)

        missing = [case_id for case_id in self.case_ids if case_id not in label_map]
        if missing:
            raise KeyError(f"{len(missing)} cases of split '{split}' have no label in {self.root / labels_file}, e.g. {missing[:5]}")
        if subtask == "multilabel":
            labels = [label_map[case_id] for case_id in self.case_ids]
            if not all(isinstance(label, list) for label in labels) or len({len(label) for label in labels}) > 1:
                raise ValueError(f"multilabel labels in {self.root / labels_file} must be multi-hot lists of equal length.")
            self.labels = np.asarray(labels, dtype=np.int64).reshape(len(labels), -1)
        else:
            self.labels = np.asarray(
                [
                    int(np.argmax(label_map[case_id])) if isinstance(label_map[case_id], list) else int(label_map[case_id])
                    for case_id in self.case_ids
                ],
                dtype=np.int64,
            )

    def __getitem__(self, idx):
        img, _ = Blosc2IO.load(str(self.img_dir / f"{self.case_ids[idx]}.b2nd"), mode="r")
        img = np.asarray(img[...])
        if img.ndim == 3:
            img = img[None]
        elif img.ndim != 4:
            raise ValueError(
                f"{self.case_ids[idx]}.b2nd has shape {img.shape}; expected a channel-first (C, X, Y, Z) or a (X, Y, Z) volume."
            )
        img = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))

        if self.transform:
            img = self.transform(img)
            if isinstance(img, torch.Tensor) and img.is_floating_point() and img.dtype != torch.float32:
                img = img.float()

        if self.subtask == "multilabel":
            y = torch.from_numpy(self.labels[idx])
        else:
            y = int(self.labels[idx])
        return img, y

    def __len__(self):
        return len(self.case_ids)
