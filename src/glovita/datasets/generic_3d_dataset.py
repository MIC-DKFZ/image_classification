import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from glovita.datasets.blosc2io import Blosc2IO
from glovita.datasets.splits import load_split_file

# kept for existing imports: one fold of a split file, see glovita.datasets.splits
load_split = load_split_file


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
