from __future__ import annotations

from contextlib import nullcontext as _nullcontext
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class PrecomputedFeaturesDataset(Dataset):
    """HDF5-backed dataset for precomputed feature tensors.

    Supported file structures:
    Labels keep their stored kind: integer class indices `(N,)`/`(B,)`, multi-hot
    rows `(N, C)`/`(B, C)` (int64), or float regression targets (float32).

    - instance features:
      - `features`: shape `(N, D)`
      - `labels`: shape `(N,)`
    - fixed-size bags:
      - `features`: shape `(B, N, D)`
      - `labels`: shape `(B,)`
    - variable-size bags:
      - `features`: shape `(M, D)`
      - `labels`: shape `(B,)`
      - either `bag_ptr`: shape `(B + 1,)` or `bag_lengths`: shape `(B,)`
    """

    def __init__(
        self,
        file_path: str | Path,
        *,
        feature_key: str = "features",
        label_key: str = "labels",
        bag_ptr_key: str = "bag_ptr",
        bag_lengths_key: str = "bag_lengths",
        preload: bool = False,
    ):
        self.file_path = Path(file_path)
        self.feature_key = feature_key
        self.label_key = label_key
        self.bag_ptr_key = bag_ptr_key
        self.bag_lengths_key = bag_lengths_key
        self._mean = self._std = None  # set by standardize() unless applied to the preloaded array
        if not self.file_path.exists():
            raise FileNotFoundError(f"Precomputed feature file not found: {self.file_path}")

        with h5py.File(self.file_path, "r") as f:
            if self.feature_key not in f or self.label_key not in f:
                raise KeyError(
                    f"{self.file_path} must contain HDF5 datasets {self.feature_key!r} and {self.label_key!r}."
                )
            features = f[self.feature_key]
            labels = f[self.label_key]
            self.labels = _normalize_labels(labels[:])
            self.case_ids = [c.decode() if isinstance(c, bytes) else str(c) for c in f["case_ids"][:]] if "case_ids" in f else None
            # reading the whole array once avoids reopening and decompressing the file for every sample
            self._features = features[:] if preload else None
            self._feature_shape = tuple(int(dim) for dim in features.shape)
            self.is_bag_dataset = False
            self.is_variable_bag_dataset = False

            if features.ndim == 2 and self.bag_ptr_key in f:
                bag_ptr = f[self.bag_ptr_key][:].astype("int64")
                if bag_ptr.ndim != 1 or bag_ptr.shape[0] != labels.shape[0] + 1:
                    raise ValueError(
                        f"{self.bag_ptr_key!r} in {self.file_path} must have shape (num_bags + 1,)."
                    )
                self.bag_ptr = bag_ptr
                self._length = int(labels.shape[0])
                self.feature_dim = int(features.shape[1])
                self.is_bag_dataset = True
                self.is_variable_bag_dataset = True
            elif features.ndim == 2 and self.bag_lengths_key in f:
                bag_lengths = f[self.bag_lengths_key][:].astype("int64")
                if bag_lengths.ndim != 1 or bag_lengths.shape[0] != labels.shape[0]:
                    raise ValueError(
                        f"{self.bag_lengths_key!r} in {self.file_path} must have shape (num_bags,)."
                    )
                self.bag_ptr = np.concatenate([[0], np.cumsum(bag_lengths, dtype=np.int64)])
                self._length = int(labels.shape[0])
                self.feature_dim = int(features.shape[1])
                self.is_bag_dataset = True
                self.is_variable_bag_dataset = True
            elif features.ndim == 3:
                self._length = int(features.shape[0])
                self.feature_dim = int(features.shape[2])
                self.is_bag_dataset = True
                self.is_variable_bag_dataset = False
            elif features.ndim == 2:
                self._length = int(features.shape[0])
                self.feature_dim = int(features.shape[1])
            else:
                raise ValueError(
                    f"Unsupported feature shape {tuple(features.shape)} in {self.file_path}."
                )

    def compute_feature_stats(self, eps: float = 1e-6, chunk_rows: int = 65536) -> tuple[np.ndarray, np.ndarray]:
        """Per-channel mean and std over all instances, accumulated in float64 over row chunks."""
        total = np.zeros(self.feature_dim, dtype=np.float64)
        total_sq = np.zeros(self.feature_dim, dtype=np.float64)
        count = 0
        with h5py.File(self.file_path, "r") if self._features is None else _nullcontext() as f:
            features = self._features if self._features is not None else f[self.feature_key]
            # chunks along the first axis: instances, or whole fixed-size bags
            step = max(1, chunk_rows // int(np.prod(self._feature_shape[1:-1], dtype=np.int64)))
            for start in range(0, self._feature_shape[0], step):
                chunk = np.asarray(features[start : start + step]).reshape(-1, self.feature_dim).astype(np.float64)
                total += chunk.sum(0)
                total_sq += np.square(chunk).sum(0)
                count += chunk.shape[0]
        mean = total / count
        std = np.sqrt(np.maximum(total_sq / count - np.square(mean), 0.0))
        return mean.astype(np.float32), np.maximum(std, eps).astype(np.float32)

    def standardize(self, mean: np.ndarray, std: np.ndarray) -> None:
        """Return features as (x - mean) / std from now on (statistics usually come from the training split)."""
        self._mean = np.asarray(mean, dtype=np.float32)
        self._std = np.asarray(std, dtype=np.float32)
        if self._features is not None:
            self._features = (self._features.astype(np.float32) - self._mean) / self._std
            self._mean = self._std = None  # already applied to the preloaded array

    def _apply_standardization(self, features: torch.Tensor) -> torch.Tensor:
        if self._mean is None:
            return features
        return (features - torch.from_numpy(self._mean)) / torch.from_numpy(self._std)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int):
        if self._features is not None:
            if self.is_variable_bag_dataset:
                features = self._features[int(self.bag_ptr[index]) : int(self.bag_ptr[index + 1])]
            else:
                features = self._features[index]
            # copy: a view into the cache would let in-place edits of a sample corrupt the cache
            return torch.tensor(features, dtype=torch.float32), self._label(index)
        with h5py.File(self.file_path, "r") as f:
            features_ds = f[self.feature_key]
            if self.is_variable_bag_dataset:
                start = int(self.bag_ptr[index])
                end = int(self.bag_ptr[index + 1])
                features = torch.from_numpy(features_ds[start:end]).float()
            else:
                features = torch.from_numpy(features_ds[index]).float()
        return self._apply_standardization(features), self._label(index)

    def _label(self, index: int) -> torch.Tensor:
        """Label tensor of one sample: int64 class index or multi-hot row, or float32 regression target."""
        return torch.tensor(self.labels[index])


def _normalize_labels(labels: np.ndarray) -> np.ndarray:
    """Integer/bool labels as int64, float labels as float32 (regression targets are never truncated)."""
    labels = np.asarray(labels)
    if labels.ndim not in (1, 2):
        raise ValueError(f"labels must have shape (N,) or (N, C), got {labels.shape}.")
    if np.issubdtype(labels.dtype, np.floating):
        return labels.astype(np.float32)
    if np.issubdtype(labels.dtype, np.integer) or labels.dtype == np.bool_:
        return labels.astype(np.int64)
    raise TypeError(f"labels must be numeric, got dtype {labels.dtype}.")
