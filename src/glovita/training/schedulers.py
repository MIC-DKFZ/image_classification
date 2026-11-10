"""Learning-rate schedulers (stepped once per epoch).

Every scheduler starts with ``warmup_epochs`` of linear warmup, (e + 1) / (warmup + 1) x lr in epoch e; the main
schedule then runs over the remaining epochs. All are multiplicative per-group factors, so per-group learning rates
(layer-wise decay, Muon/AdamW groups) keep their ratios.
"""
from __future__ import annotations

import bisect
import math
import warnings

import torch
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from glovita.configs.optimizer import OptimizerConfig


def effective_warmup_epochs(warmup_epochs: int, total_epochs: int) -> int:
    """Warmup epochs actually used: clamped to total_epochs // 2 (with a warning) when not below total_epochs."""
    if warmup_epochs < total_epochs:
        return warmup_epochs
    clamped = total_epochs // 2
    warnings.warn(
        f"optimizer.warmup_epochs={warmup_epochs} is not smaller than training.epochs={total_epochs}: the learning rate "
        f"would only rise. Using {clamped} warmup epochs instead."
    )
    return clamped


class _WarmupThen:
    """Picklable LR factor: linear warmup, then ``main(epoch - warmup)``."""

    def __init__(self, warmup: int, main):
        self.warmup = warmup
        self.main = main

    def __call__(self, epoch: int) -> float:
        if epoch < self.warmup:
            return (epoch + 1) / (self.warmup + 1)
        return self.main(epoch - self.warmup)


class _Cosine:
    def __init__(self, period: int):
        self.period = max(1, period)

    def __call__(self, t: int) -> float:
        return 0.5 * (1 + math.cos(math.pi * min(t, self.period) / self.period))


class _Step:
    def __init__(self, step_size: int, gamma: float):
        self.step_size = max(1, step_size)
        self.gamma = gamma

    def __call__(self, t: int) -> float:
        return self.gamma ** (t // self.step_size)


class _MultiStep:
    def __init__(self, milestones: list[int], gamma: float):
        self.milestones = sorted({m for m in milestones if m >= 1})
        self.gamma = gamma

    def __call__(self, t: int) -> float:
        return self.gamma ** bisect.bisect_right(self.milestones, t)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: OptimizerConfig,
    total_epochs: int,
) -> LRScheduler | None:
    """Return a per-epoch scheduler for *optimizer*, or ``None`` if no scheduler is configured.

    - CosineAnneal: cosine decay to 0 over the epochs after warmup.
    - Step: x0.1 every quarter of the epochs after warmup.
    - MultiStep: x0.1 at 1/2 and 3/4 of the epochs after warmup (duplicate or zero milestones are dropped).
    """
    if not config.scheduler:
        return None

    warmup = effective_warmup_epochs(config.warmup_epochs, total_epochs)
    main_epochs = total_epochs - warmup

    if config.scheduler == "CosineAnneal":
        main = _Cosine(main_epochs)
    elif config.scheduler == "Step":
        main = _Step(main_epochs // 4, gamma=0.1)
    elif config.scheduler == "MultiStep":
        main = _MultiStep([main_epochs // 2, main_epochs * 3 // 4], gamma=0.1)
    else:
        raise ValueError(f"Unknown scheduler: {config.scheduler!r}")
    return LambdaLR(optimizer, lr_lambda=_WarmupThen(warmup, main))
