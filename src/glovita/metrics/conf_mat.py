from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from torchmetrics import Metric
from torchmetrics.utilities.data import _bincount

from glovita.logging.base import ExperimentLogger


class ConfusionMatrix(Metric):
    full_state_update = False

    def __init__(self, num_classes: int, labels: list = None) -> None:
        """
        Create an empty confusion matrix
        Parameters
        ----------
        num_classes : int
            number of classes inside the Dataset
        labels : list of str, optional
            names of the labels in the dataset
        """

        super().__init__(dist_sync_on_step=False)
        self.num_classes = num_classes
        if labels is not None:
            self.labels = labels
        else:
            self.labels = np.arange(self.num_classes).astype(str)
        self.add_state(
            "mat",
            default=torch.zeros((num_classes, num_classes), dtype=torch.int64),
            dist_reduce_fx="sum",
        )

    def compute(self):
        return self.mat

    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        """
        updating the Confusion Matrix(self.mat)
        Parameters
        ----------
        pred : torch.Tensor
            prediction (softmax), with shape [batch_size, num_classes, height, width]
        gt : torch.Tensor
            gt mask, with shape [batch_size, height, width]
        """
        if pred.ndim > gt.ndim:
            pred = pred.argmax(dim=1)
        pred = pred.flatten()
        gt = gt.flatten()  # .detach()#.cpu()
        n = self.num_classes

        with torch.no_grad():
            k = (gt >= 0) & (gt < n)
            inds = n * gt[k].to(torch.int64) + pred[k]
            # Using the torchmetrics implementation of bincount, since the torch one does not support deterministic behaviour
            confmat = _bincount(inds, minlength=n**2).reshape(
                n, n
            )  # torch.bincount(inds, minlength=n**2).reshape(n, n)

        self.mat += confmat  # .to(self.mat)

    def _mat_to_figure(
        self,
        mat: np.ndarray,
        name: str = "Confusion matrix",
        norm_colorbar: bool = False,
    ) -> Figure:
        figure = plt.figure(figsize=(8, 8))
        plt.imshow(mat, interpolation="nearest", cmap=plt.cm.viridis)
        plt.title(name)
        if norm_colorbar:
            plt.clim(0, 1)
        plt.colorbar()

        labels = self.labels if hasattr(self, "labels") else np.arange(self.num_classes)
        tick_marks = np.arange(len(labels))
        plt.xticks(tick_marks, labels, rotation=0)
        plt.yticks(tick_marks, labels)
        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        plt.tight_layout()
        plt.close(figure)
        return figure

    def log_to_logger(self, split: str, logger: ExperimentLogger, step: int | None = None) -> None:
        confmat = self.mat.detach().cpu().numpy()
        figure = self._mat_to_figure(confmat, "Confusion Matrix")

        row_sums = confmat.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        confmat_norm = np.around(confmat.astype(float) / row_sums, decimals=2)
        figure_norm = self._mat_to_figure(
            confmat_norm,
            "Confusion Matrix (normalized)",
            norm_colorbar=True,
        )

        logger.log_figure(f"{split}_ConfusionMatrix_absolute", figure, step=step)
        logger.log_figure(f"{split}_ConfusionMatrix_normalized", figure_norm, step=step)
        plt.close(figure)
        plt.close(figure_norm)


class MultilabelConfusionMatrix(Metric):
    """One 2x2 confusion matrix (rows: true 0/1, columns: predicted 0/1) per label of a multilabel task."""

    full_state_update = False

    def __init__(self, num_labels: int, threshold: float = 0.5, labels: list | None = None) -> None:
        super().__init__(dist_sync_on_step=False)
        self.num_labels = num_labels
        self.threshold = threshold
        self.labels = labels if labels is not None else [str(i) for i in range(num_labels)]
        self.add_state("mat", default=torch.zeros((num_labels, 2, 2), dtype=torch.int64), dist_reduce_fx="sum")

    def compute(self):
        return self.mat

    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        """``pred``: probabilities (N, L); ``gt``: multi-hot targets (N, L)."""
        pred = (pred.reshape(-1, self.num_labels) >= self.threshold).long()
        gt = gt.reshape(-1, self.num_labels).long()
        inds = 2 * gt + pred  # (N, L) in 0..3
        for label in range(self.num_labels):
            self.mat[label] += _bincount(inds[:, label], minlength=4).reshape(2, 2)

    def log_to_logger(self, split: str, logger: ExperimentLogger, step: int | None = None) -> None:
        mats = self.mat.detach().cpu().numpy()
        cols = int(np.ceil(np.sqrt(self.num_labels)))
        rows = int(np.ceil(self.num_labels / cols))
        figure, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.6 * rows), squeeze=False)
        for index, ax in enumerate(axes.flat):
            if index >= self.num_labels:
                ax.axis("off")
                continue
            mat = mats[index]
            row_sums = mat.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            ax.imshow(mat / row_sums, cmap=plt.cm.viridis, vmin=0, vmax=1)
            for (r, c), value in np.ndenumerate(mat):
                ax.text(c, r, str(value), ha="center", va="center", color="w" if mat[r, c] / row_sums[r, 0] < 0.5 else "k")
            ax.set_title(f"label {self.labels[index]}", fontsize=9)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
        figure.suptitle("Per-label confusion matrices (row-normalized colors, absolute counts)")
        figure.tight_layout()
        logger.log_figure(f"{split}_ConfusionMatrix_per_label", figure, step=step)
        plt.close(figure)
