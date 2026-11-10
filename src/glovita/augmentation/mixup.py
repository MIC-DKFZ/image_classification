"""Mixup (Zhang et al., 2018, arXiv:1710.09412).

Reference:
https://github.com/mzhaoshuai/Divide-and-Co-training/blob/main/model/mixup.py
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    """Mix a batch with a random permutation of itself; returns mixed inputs, both targets and lambda.

    The permutation is drawn on ``x``'s device, so this works on CPU and GPU alike.
    """
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    index = torch.randperm(x.shape[0], device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index.to(y.device)], lam


def mixup_targets(y_a: torch.Tensor, y_b: torch.Tensor, lam: float) -> torch.Tensor:
    """Soft targets lam * y_a + (1 - lam) * y_b for losses that take probabilities as targets (BCE)."""
    return lam * y_a.float() + (1 - lam) * y_b.float()


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Loss of mixed inputs as the lambda-weighted loss against both targets."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
