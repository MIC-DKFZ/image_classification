"""Adapters for single-logit binary classification."""
from __future__ import annotations

import torch
from torchmetrics import Metric


class BinaryAsTwoClass(Metric):
    """Feed sigmoid probabilities of a single-logit binary model to a 2-class multiclass metric.

    Used for per-class outputs (e.g. F1 of class 0 and class 1) that the binary torchmetrics do not provide.
    """

    full_state_update = False

    def __init__(self, metric: Metric) -> None:
        super().__init__(sync_on_compute=False)
        self.metric = metric

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.reshape(-1).float()
        self.metric.update(torch.stack([1 - preds, preds], dim=1), target.reshape(-1).long())

    def compute(self):
        return self.metric.compute()

    def reset(self) -> None:
        self.metric.reset()
        super().reset()
