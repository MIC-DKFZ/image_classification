"""Main training loop built on HuggingFace Accelerate.

Design principles:
  - Explicit over magic: every step of the training loop is visible here.
  - All distributed / mixed-precision / gradient-accumulation concerns are
    handled by Accelerate; the rest of the code is plain PyTorch.
  - Experiment logging goes through a small backend-neutral abstraction.
  - Non-finite losses skip the optimizer step; training aborts after NAN_PATIENCE in a row.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import warnings
from itertools import islice
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import broadcast_object_list, gather_object
from torch.utils.data import DataLoader, IterableDataset, Subset, TensorDataset
from torchmetrics import MetricCollection
from tqdm import tqdm

try:
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
except Exception:
    Progress = None

from glovita.augmentation.mixup import mixup_criterion, mixup_data, mixup_targets
from glovita.metrics.balanced_accuracy import BalancedAccuracy
from glovita.metrics.binary import BinaryAsTwoClass
from glovita.metrics.conf_mat import ConfusionMatrix, MultilabelConfusionMatrix
from glovita.datasets.utils import find_batch_seeder
from glovita.models.peft.gps import gps_state_dict, load_gps_masks, maybe_apply_gps
from glovita.models.peft.adalora import adalora_state_dict, load_adalora_state, maybe_setup_adalora
from glovita.configs.data import DataConfig
from glovita.configs.task import TaskConfig, check_metrics_for_task, is_single_logit_binary
from glovita.configs.training import TrainingConfig
from glovita.logging.base import ExperimentLogger


# ---------------------------------------------------------------------------
# Metric builder
# ---------------------------------------------------------------------------

# logged metric names (without split prefix) per entry of task.metrics; f1_per_class expands to F1_class_<i>
METRIC_KEYS: dict[str, tuple[str, ...]] = {
    "acc": ("Accuracy",),
    "balanced_acc": ("Balanced_Accuracy",),
    "f1": ("F1",),
    "pr": ("Precision", "Recall"),
    "top5acc": ("Accuracy_top5",),
    "auroc": ("AUROC",),
    "ap": ("AP",),
    "mse": ("MSE",),
    "mae": ("MAE",),
}
LOWER_IS_BETTER = {"loss", "mse", "mae"}


def build_metrics(task_config: TaskConfig, data_config: DataConfig, prefix: str) -> MetricCollection:
    """Build a ``MetricCollection`` from the task + data configuration.

    Predictions passed to it are probabilities: softmax (multiclass), sigmoid per label (multilabel) or the sigmoid of
    the single logit with shape (N,) (single-logit binary, ``num_classes == 1``); regression takes the raw outputs.
    """
    from torchmetrics import (
        AUROC, Accuracy, AveragePrecision, F1Score,
        MeanAbsoluteError, MeanSquaredError, Precision, Recall,
    )

    num_classes = data_config.num_classes
    task = data_config.task
    subtask = data_config.subtask
    check_metrics_for_task(task_config.metrics, task, subtask, num_classes)
    metrics_dict = {}
    # Inputs are already gathered via `gather_for_metrics`; torchmetrics must not sync them again.
    sync_kwargs = {"sync_on_compute": False}

    if task == "Classification":
        binary = is_single_logit_binary(task, num_classes)
        if binary:
            cls_kwargs = {"task": "binary", **sync_kwargs}
        else:
            cls_kwargs = {"task": subtask, "num_classes": num_classes, "num_labels": num_classes, **sync_kwargs}
        if "acc" in task_config.metrics:
            metrics_dict["Accuracy"] = Accuracy(**cls_kwargs)
        if "balanced_acc" in task_config.metrics:
            if binary or subtask == "multilabel":
                metrics_dict["Balanced_Accuracy"] = BalancedAccuracy(
                    num_classes=num_classes, task="binary" if binary else "multilabel", **sync_kwargs,
                )
            else:
                metrics_dict["Balanced_Accuracy"] = Accuracy(average="macro", **cls_kwargs)
        if "f1" in task_config.metrics:
            metrics_dict["F1"] = F1Score(average="macro", **cls_kwargs)
        if "f1_per_class" in task_config.metrics:
            if binary:
                metrics_dict["F1_per_class"] = BinaryAsTwoClass(
                    F1Score(task="multiclass", num_classes=2, average=None, **sync_kwargs)
                )
            else:
                metrics_dict["F1_per_class"] = F1Score(average=None, **cls_kwargs)
        if "pr" in task_config.metrics:
            metrics_dict["Precision"] = Precision(average="macro", **cls_kwargs)
            metrics_dict["Recall"] = Recall(average="macro", **cls_kwargs)
        if "top5acc" in task_config.metrics:
            metrics_dict["Accuracy_top5"] = Accuracy(top_k=min(5, num_classes), **cls_kwargs)
        if "auroc" in task_config.metrics:
            metrics_dict["AUROC"] = AUROC(average="macro", **cls_kwargs)
        if "ap" in task_config.metrics:
            metrics_dict["AP"] = AveragePrecision(**cls_kwargs)

    elif task == "Regression":
        if "mse" in task_config.metrics:
            metrics_dict["MSE"] = MeanSquaredError(**sync_kwargs)
        if "mae" in task_config.metrics:
            metrics_dict["MAE"] = MeanAbsoluteError(**sync_kwargs)

    return MetricCollection(metrics_dict, prefix=prefix)


def logged_metric_names(task_config: TaskConfig, data_config: DataConfig) -> list[str]:
    """Logged metric names without split prefix, in the order of ``task_config.metrics``."""
    names: list[str] = []
    for metric in task_config.metrics:
        if metric == "f1_per_class":
            n = 2 if is_single_logit_binary(data_config.task, data_config.num_classes) else data_config.num_classes
            names.extend(f"F1_class_{i}" for i in range(n))
        else:
            names.extend(METRIC_KEYS[metric])
    return names


def dataset_labels(dataset) -> np.ndarray:
    """Labels of a training dataset: its ``.labels`` (also through ``Subset``), or the targets of a ``TensorDataset``."""
    labels = getattr(dataset, "labels", None)
    if labels is not None:
        return np.asarray(labels)
    if isinstance(dataset, Subset):
        return dataset_labels(dataset.dataset)[np.asarray(dataset.indices)]
    if isinstance(dataset, TensorDataset) and len(dataset.tensors) >= 2:
        return dataset.tensors[1].cpu().numpy()
    raise ValueError(
        f"'balanced' loss weights need the training dataset to expose `.labels`; {type(dataset).__name__} does not."
    )


def balanced_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """sklearn-style n_samples / (num_classes * n_samples_of_class); classes absent from training count once."""
    counts = np.bincount(labels.astype(np.int64).reshape(-1), minlength=num_classes)[:num_classes]
    if (counts == 0).any():
        warnings.warn(f"Classes {np.flatnonzero(counts == 0).tolist()} have no training samples; their balanced weight assumes one.")
    return torch.tensor(len(labels) / (num_classes * np.maximum(counts, 1)), dtype=torch.float32)


def balanced_pos_weight(labels: np.ndarray, num_labels: int) -> torch.Tensor:
    """n_negative / n_positive per label (labels absent or always present count one sample)."""
    labels = labels.reshape(len(labels), -1)[:, :num_labels].astype(np.float64)
    positives = labels.sum(axis=0)
    negatives = len(labels) - positives
    return torch.tensor(np.maximum(negatives, 1) / np.maximum(positives, 1), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Manages the full training lifecycle for a single fold.

    Usage::

        trainer = Trainer(training_cfg, task_cfg, data_cfg, log_dir, logger)
        model = trainer.fit(model, optimizer, scheduler, train_loader, val_loader)
    """

    NAN_PATIENCE = 3  # consecutive non-finite losses before aborting

    def __init__(
        self,
        training_config: TrainingConfig,
        task_config: TaskConfig,
        data_config: DataConfig,
        log_dir: Path,
        logger: ExperimentLogger,
    ):
        self.cfg = training_config
        self.task = task_config
        self.data = data_config
        self.log_dir = log_dir
        self.logger = logger
        self.metrics_path = log_dir / "metrics.json"
        self._metrics_history: dict[str, list[dict[str, float | int]]] = {
            "train": [],
            "val": [],
        }
        task_config.check_against_data(data_config.task, data_config.subtask, data_config.num_classes)

        kwargs_handlers = []
        if training_config.ddp_find_unused_parameters:
            kwargs_handlers.append(DistributedDataParallelKwargs(find_unused_parameters=True))
        self.accelerator = Accelerator(
            mixed_precision=training_config.precision if training_config.precision != "no" else "no",
            gradient_accumulation_steps=training_config.gradient_accumulation_steps,
            kwargs_handlers=kwargs_handlers,
        )

        task = data_config.task
        self._binary = is_single_logit_binary(task, data_config.num_classes)
        self._bce = task == "Classification" and (self._binary or data_config.subtask == "multilabel")

        # Criterion ('balanced' weights are computed from the training labels in fit())
        self.criterion = self._build_criterion()

        # Metrics (moved to device later in fit())
        self.train_metrics = build_metrics(task_config, data_config, prefix="train_")
        self.val_metrics = build_metrics(task_config, data_config, prefix="val_")

        # Optional confusion matrix / scatter tracking
        self.val_conf_mat: Optional[ConfusionMatrix | MultilabelConfusionMatrix] = None
        self.train_conf_mat: Optional[ConfusionMatrix | MultilabelConfusionMatrix] = None
        if task == "Classification":
            if task_config.result_plot in ("val", "all"):
                self.val_conf_mat = self._build_conf_mat()
            if task_config.result_plot == "all":
                self.train_conf_mat = self._build_conf_mat()

        # Regression scatter state (collected on the main process only)
        self.val_preds: list[torch.Tensor] = []
        self.val_labels: list[torch.Tensor] = []
        self.train_preds: list[torch.Tensor] = []
        self.train_labels: list[torch.Tensor] = []

        # Best-checkpoint tracking
        self._best_metric_key = self._resolve_best_metric_key()
        self._best_higher_is_better = self._best_metric_key[len("val_"):].casefold() not in LOWER_IS_BETTER
        self._best_val_metric: float | None = None
        self._scheduler = None
        self._train_loader = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        train_loader,
        val_loader,
        resume_from: Path | None = None,
    ) -> nn.Module:
        """Train *model* and return the trained model.

        ``resume_from``: a last.pt written by this trainer; training continues after its epoch with the saved model,
        optimizer, scheduler, grad-scaler, best-metric, RNG / data-seed and PEFT (GPS masks, AdaLoRA allocator) states.
        """
        resume_state = None
        if resume_from is not None:
            resume_state = torch.load(Path(resume_from), map_location="cpu", weights_only=False)
            missing = [key for key in ("model", "optimizer", "epoch") if key not in resume_state]
            if missing:
                raise ValueError(f"{resume_from} cannot be resumed from: it has no {', '.join(missing)}.")
        if self.task.class_weights == "balanced" or self.task.pos_weight == "balanced":
            self.criterion = self._build_criterion(train_loader.dataset)
        self.criterion = self.criterion.to(self.accelerator.device)
        if self.accelerator.is_main_process:
            self.log_dir.mkdir(parents=True, exist_ok=True)

        # Compile before prepare so Accelerate wraps the compiled model
        if self.cfg.compile:
            model = torch.compile(model, mode="default")

        # A fixed subset of the validation set for per-epoch validation; the full set for the final validation.
        full_val_loader = val_loader
        epoch_val_loader = None
        if self.cfg.val_steps_per_epoch is not None:
            epoch_val_loader = self._val_subset_loader(val_loader, self.cfg.val_steps_per_epoch)

        # Accelerate takes ownership of distribution / device placement.
        # The scheduler is not prepared: a prepared scheduler steps num_processes times per call.
        model, optimizer, train_loader, full_val_loader = (
            self.accelerator.prepare(model, optimizer, train_loader, full_val_loader)
        )
        if epoch_val_loader is not None:
            epoch_val_loader = self.accelerator.prepare(epoch_val_loader)
            self._val_max_batches = None
        else:
            epoch_val_loader = full_val_loader
            self._val_max_batches = self.cfg.val_steps_per_epoch
        self._scheduler = scheduler
        self._train_loader = train_loader
        # worker randomness per (data seed, epoch, batch) and shuffling per (sampler seed, epoch), so a resumed run
        # (which restores both seeds from last.pt) continues exactly; the sampler seed is the same on every process
        seeder = find_batch_seeder(train_loader)
        if seeder is not None:
            seeder.set_data_seed(int(torch.randint(0, 2**62, ()).item()))
        self._sampler_seed = broadcast_object_list([int(torch.randint(0, 2**62, ()).item())], from_process=0)[0]

        peft_state = (resume_state or {}).get("peft_state") or {}
        maybe_apply_gps(
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            loss_fn=self._loss_for_calibration,
            accelerator=self.accelerator,
            masks=load_gps_masks(peft_state.get("gps")),
        )
        maybe_setup_adalora(
            model=model,
            optimizer=optimizer,
            total_steps=self.cfg.epochs * self._optimizer_steps_per_epoch(train_loader),
            accelerator=self.accelerator,
        )

        # Move metrics to the right device
        device = self.accelerator.device
        self.train_metrics = self.train_metrics.to(device)
        self.val_metrics = self.val_metrics.to(device)
        if self.val_conf_mat is not None:
            self.val_conf_mat = self.val_conf_mat.to(device)
        if self.train_conf_mat is not None:
            self.train_conf_mat = self.train_conf_mat.to(device)

        start_epoch = 0
        if resume_state is not None:
            start_epoch = self._load_training_state(Path(resume_from), resume_state, model, optimizer, scheduler, train_loader)

        # Optional sanity val (its results are discarded)
        if self.cfg.num_sanity_val_steps > 0 and start_epoch < self.cfg.epochs:
            self._val_epoch(
                model,
                optimizer,
                epoch_val_loader,
                epoch=-1,
                sanity_steps=self.cfg.num_sanity_val_steps,
            )

        for epoch in range(start_epoch, self.cfg.epochs):
            self._train_epoch(model, optimizer, train_loader, epoch)
            self._val_epoch(model, optimizer, epoch_val_loader, epoch)
            if scheduler is not None:
                scheduler.step()
            if self.cfg.enable_checkpointing:
                self._save_last_checkpoint(model, optimizer, epoch)

        if self.cfg.val_steps_per_epoch is not None:
            self._final_val(model, optimizer, full_val_loader)

        return self._unwrap(model)

    # ------------------------------------------------------------------
    # Internal loop methods
    # ------------------------------------------------------------------

    def _train_epoch(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loader,
        epoch: int,
    ) -> None:
        model.train()
        total_loss = torch.zeros((), device=self.accelerator.device)
        total_samples = 0
        nan_count = 0

        max_batches = None
        if self.cfg.train_steps_per_epoch is not None:
            max_batches = self.cfg.train_steps_per_epoch * self.cfg.gradient_accumulation_steps
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        seeder = find_batch_seeder(loader)
        if seeder is not None:
            seeder.set_epoch(epoch)
        _seed_sampler(loader, getattr(self, "_sampler_seed", None), epoch)

        pbar = self._make_progress(
            _RngNeutralStart(loader) if getattr(loader, "num_workers", 0) > 0 else loader,
            f"Epoch {epoch + 1}/{self.cfg.epochs} [train]",
            rich_style="cyan",
            split="train",
            max_steps=max_batches,
        )

        for x, y in pbar:
            with self.accelerator.accumulate(model):
                y_hat, loss = self._forward_loss(model, x, y, mixup=self.task.mixup)

                # Non-finite loss: skip this step on every process (no backward, no optimizer step)
                if not self._all_finite(loss):
                    nan_count += 1
                    optimizer.zero_grad()
                    if nan_count >= self.NAN_PATIENCE:
                        raise RuntimeError(
                            f"Loss has been NaN/Inf for {self.NAN_PATIENCE} consecutive "
                            "batches — aborting training."
                        )
                    self.accelerator.print(f"Non-finite loss in epoch {epoch + 1}; skipping this optimizer step.")
                    continue
                nan_count = 0

                self.accelerator.backward(loss)
                # clip only the accumulated gradient, right before the real optimizer step
                if self.cfg.gradient_clip_val is not None and self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(
                        model.parameters(), self.cfg.gradient_clip_val
                    )
                optimizer.step()
                optimizer.zero_grad()

            batch_size = _batch_size(y)
            total_loss += loss.detach().float() * batch_size
            total_samples += batch_size

            self._update_split("train", y_hat, y)

            if _wants_postfix(pbar):
                pbar.set_postfix(**self._progress_postfix(loss, self.train_metrics, split="train"))

        self._finish_split("train", epoch, total_loss, total_samples)

    def _val_epoch(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loader,
        epoch: int,
        sanity_steps: int = 0,
        final: bool = False,
    ) -> None:
        model.eval()
        total_loss = torch.zeros((), device=self.accelerator.device)
        total_samples = 0
        max_batches = None if final else getattr(self, "_val_max_batches", self.cfg.val_steps_per_epoch)
        if sanity_steps > 0:
            max_batches = sanity_steps if max_batches is None else min(max_batches, sanity_steps)

        with torch.no_grad():
            pbar = self._make_progress(
                loader,
                "Final [val]" if final else f"Epoch {epoch + 1}/{self.cfg.epochs} [val]",
                rich_style="magenta",
                split="val",
                max_steps=max_batches,
            )

            for x, y in pbar:
                y_hat, loss = self._forward_loss(model, x, y)
                batch_size = _batch_size(y)
                total_loss += loss.detach().float() * batch_size
                total_samples += batch_size

                self._update_split("val", y_hat, y)

                if _wants_postfix(pbar):
                    pbar.set_postfix(**self._progress_postfix(loss, self.val_metrics, split="val"))

        if sanity_steps > 0:
            self._reset_split("val")
            return

        log_dict = self._finish_split("val", epoch, total_loss, total_samples, final=final)
        if final or not self.accelerator.is_main_process or log_dict is None:
            return

        # Save best checkpoint when the selected validation metric improves.
        value = log_dict.get(self._best_metric_key)
        if self.cfg.enable_checkpointing and value is not None and not math.isnan(value):
            is_best = (
                self._best_val_metric is None
                or (self._best_higher_is_better and value > self._best_val_metric)
                or (not self._best_higher_is_better and value < self._best_val_metric)
            )
            if is_best:
                self._best_val_metric = value
                self._write_checkpoint(self._checkpoint_state(model, optimizer, epoch), "best.pt")

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def _build_criterion(self, train_dataset=None) -> nn.Module:
        data, task = self.data, self.task
        if data.task != "Classification":
            return nn.MSELoss()
        if self._bce:
            pos_weight = None
            if task.pos_weight == "balanced":
                if train_dataset is not None:
                    pos_weight = balanced_pos_weight(dataset_labels(train_dataset), data.num_classes)
            elif task.pos_weight is not None:
                values = task.pos_weight if isinstance(task.pos_weight, list) else [task.pos_weight]
                pos_weight = torch.tensor(values, dtype=torch.float32)
            if pos_weight is not None and self._binary:
                pos_weight = pos_weight.reshape(-1)[:1]
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        weight = None
        if task.class_weights == "balanced":
            if train_dataset is not None:
                weight = balanced_class_weights(dataset_labels(train_dataset), data.num_classes)
        elif task.class_weights is not None:
            weight = torch.tensor(task.class_weights, dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=task.label_smoothing)

    def _loss_logits(self, y_hat: torch.Tensor) -> torch.Tensor:
        y_hat = y_hat.float()
        return y_hat.reshape(-1) if self.data.num_classes == 1 else y_hat

    def _loss_targets(self, y: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if self.data.task == "Classification" and not self._bce:
            return y.long()
        return y.reshape(logits.shape).to(logits.dtype)

    def _loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        smoothing = self.task.label_smoothing
        if self._bce and smoothing > 0:
            target = target * (1 - smoothing) + 0.5 * smoothing
        return self.criterion(logits, target)

    def _forward_loss(self, model: nn.Module, x, y: torch.Tensor, mixup: bool = False):
        """Forward pass and loss (incl. the model's auxiliary loss); with mixup on tensor inputs only."""
        if mixup:
            if not torch.is_tensor(x):
                raise ValueError("Mixup currently only supports tensor inputs, not MIL bag dictionaries.")
            x, y_a, y_b, lam = mixup_data(x, y, alpha=self.task.mixup_alpha)
            y_hat = model(x, target=y_a if lam >= 0.5 else y_b)
            logits = self._loss_logits(y_hat)
            t_a, t_b = self._loss_targets(y_a, logits), self._loss_targets(y_b, logits)
            if self._bce:
                loss = self._loss(logits, mixup_targets(t_a, t_b, lam))
            else:
                loss = mixup_criterion(self._loss, logits, t_a, t_b, lam)
        else:
            y_hat = model(x, target=y)
            logits = self._loss_logits(y_hat)
            loss = self._loss(logits, self._loss_targets(y, logits))
        aux_loss = self._get_model_aux_loss(model)
        if aux_loss is not None:
            loss = loss + aux_loss
        return y_hat, loss

    def _loss_for_calibration(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self._loss_logits(outputs)
        return self._loss(logits, self._loss_targets(targets, logits))

    def _all_finite(self, loss: torch.Tensor) -> bool:
        """Whether the loss is finite on every process (so that all of them skip the same steps)."""
        bad = (~torch.isfinite(loss.detach())).float().reshape(1)
        if self.accelerator.num_processes > 1:
            bad = self.accelerator.reduce(bad, reduction="sum")
        return float(bad.item()) == 0.0

    # ------------------------------------------------------------------
    # Metrics, plots and logging
    # ------------------------------------------------------------------

    def _build_conf_mat(self):
        if self.data.subtask == "multilabel" and not self._binary:
            return MultilabelConfusionMatrix(num_labels=self.data.num_classes)
        return ConfusionMatrix(num_classes=2 if self._binary else self.data.num_classes)

    def _split_state(self, split: str):
        if split == "train":
            return self.train_metrics, self.train_conf_mat, self.train_preds, self.train_labels
        return self.val_metrics, self.val_conf_mat, self.val_preds, self.val_labels

    def _wants_scatter(self, split: str) -> bool:
        if self.data.task != "Regression":
            return False
        return self.task.result_plot == "all" or (split == "val" and self.task.result_plot == "val")

    def _update_split(self, split: str, y_hat: torch.Tensor, y: torch.Tensor) -> None:
        metrics, conf_mat, preds, labels = self._split_state(split)
        gathered_y_hat, gathered_y = self._gather_for_metrics(y_hat, y)
        metrics.update(gathered_y_hat, gathered_y)
        if conf_mat is not None:
            conf_mat.update((gathered_y_hat >= 0.5).long() if self._binary else gathered_y_hat, gathered_y)
        if self._wants_scatter(split) and self.accelerator.is_main_process:
            preds.append(gathered_y_hat.reshape(-1).cpu())
            labels.append(gathered_y.reshape(-1).float().cpu())

    def _reset_split(self, split: str) -> None:
        metrics, conf_mat, preds, labels = self._split_state(split)
        metrics.reset()
        if conf_mat is not None:
            conf_mat.reset()
        preds.clear()
        labels.clear()

    def _finish_split(
        self,
        split: str,
        epoch: int,
        total_loss: torch.Tensor,
        total_samples: int,
        final: bool = False,
    ) -> dict | None:
        """Reduce the sample-weighted loss over processes, log loss, metrics and plots (main process), reset state."""
        loss_sum, samples = self._reduce_sum(total_loss, total_samples)
        log_dict: dict | None = None
        if self.accelerator.is_main_process:
            metrics, conf_mat, preds, labels = self._split_state(split)
            if samples == 0:
                warnings.warn(f"The {split} loader yielded no batches in epoch {epoch + 1}; nothing to evaluate.")
                log_dict = {f"{split}_loss": float("nan")}
            else:
                log_dict = {f"{split}_loss": loss_sum / samples, **self._compute_metrics(metrics)}
                step = epoch if not final else self.cfg.epochs - 1
                prefix = "final_val" if final else split
                if conf_mat is not None:
                    conf_mat.log_to_logger(prefix, self.logger, step=step)
                if preds:
                    self._log_scatter(prefix.replace("_", " ").title(), torch.cat(labels).tolist(), torch.cat(preds).tolist(), step=step)
            if final:
                log_dict = {f"final_{key}": value for key, value in log_dict.items()}
                self.logger.log_metrics(log_dict, step=epoch)
                (self.log_dir / "final_val_metrics.json").write_text(json.dumps(log_dict, indent=2))
            else:
                log_dict["epoch"] = epoch
                self.logger.log_metrics(log_dict, step=epoch)
                self._append_local_metrics(split, log_dict)
        self._reset_split(split)
        return log_dict

    def _reduce_sum(self, total_loss: torch.Tensor, total_samples: int) -> tuple[float, int]:
        stats = torch.stack([total_loss.float().reshape(()), torch.tensor(float(total_samples), device=total_loss.device)])
        if self.accelerator.num_processes > 1:
            stats = self.accelerator.reduce(stats, reduction="sum")
        return float(stats[0]), int(round(float(stats[1])))

    def _compute_metrics(self, metrics: MetricCollection) -> dict:
        result = {}
        if not len(metrics):
            return result
        raw = metrics.compute()
        for k, v in raw.items():
            if k.endswith("F1_per_class"):
                for i, val in enumerate(v.reshape(-1)):
                    result[k.replace("F1_per_class", f"F1_class_{i}")] = (
                        val.item() if not torch.isnan(val) else 0.0
                    )
            else:
                result[k] = v.item() if hasattr(v, "item") else float(v)
        return result

    def _compute_and_reset(self, metrics: MetricCollection) -> dict:
        result = self._compute_metrics(metrics)
        metrics.reset()
        return result

    def _resolve_best_metric_key(self) -> str:
        """Logged validation key ('val_<name>') that selects best.pt; validated against the configured metrics."""
        names = logged_metric_names(self.task, self.data)
        requested = self.cfg.best_checkpoint_metric
        if requested is None:
            scalar = [name for name in names if not name.startswith("F1_class_")]
            return f"val_{(scalar or ['loss'])[0]}"
        lookup = {name.casefold(): name for name in [*names, "loss"]}
        for metric in self.task.metrics:  # config names such as 'f1' or 'balanced_acc'
            if metric in METRIC_KEYS:
                lookup.setdefault(metric.casefold(), METRIC_KEYS[metric][0])
        bare = requested.casefold()
        if bare.startswith("val_"):
            bare = bare[len("val_"):]
        if bare not in lookup:
            available = ", ".join(f"val_{name}" for name in [*names, "loss"])
            raise ValueError(
                f"training.best_checkpoint_metric={requested!r} is not a logged validation metric of task.metrics="
                f"{self.task.metrics}. Available (with or without 'val_'): {available}"
            )
        return f"val_{lookup[bare]}"

    def _append_local_metrics(self, split: str, metrics: dict[str, float | int]) -> None:
        payload: dict[str, float | int] = {}
        for key, value in metrics.items():
            if isinstance(value, bool):
                payload[key] = int(value)
            elif isinstance(value, int):
                payload[key] = value
            else:
                payload[key] = float(value)
        self._metrics_history[split].append(payload)
        self.metrics_path.write_text(json.dumps(self._metrics_history, indent=2))

    def _optimizer_steps_per_epoch(self, train_loader) -> int:
        """Optimizer steps in one training epoch (the last accumulation window may be partial)."""
        batches = len(train_loader)
        if self.cfg.train_steps_per_epoch is not None:
            batches = min(batches, self.cfg.train_steps_per_epoch * self.cfg.gradient_accumulation_steps)
        return math.ceil(batches / self.cfg.gradient_accumulation_steps)

    def _get_model_aux_loss(self, model: nn.Module) -> torch.Tensor | None:
        aux_loss = getattr(model, "latest_aux_loss", None)
        if aux_loss is not None:
            return aux_loss
        for attr in ("module", "_orig_mod"):
            wrapped = getattr(model, attr, None)
            if wrapped is not None:
                aux_loss = self._get_model_aux_loss(wrapped)
                if aux_loss is not None:
                    return aux_loss
        return None

    def _gather_for_metrics(
        self,
        y_hat: torch.Tensor,
        y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y_hat = y_hat.detach().float()
        y = y.detach()
        if self.data.task == "Classification":
            if self._binary:
                y_hat, y = y_hat.reshape(-1).sigmoid(), y.reshape(-1)
            elif self.data.subtask == "multilabel":
                y_hat = y_hat.sigmoid()
            else:
                y_hat = y_hat.softmax(dim=1)
            y = y.long()
        elif self.data.num_classes == 1:
            y_hat, y = y_hat.reshape(-1), y.reshape(-1).float()
        gathered_y_hat = self.accelerator.gather_for_metrics(y_hat)
        gathered_y = self.accelerator.gather_for_metrics(y)
        return gathered_y_hat, gathered_y

    def _make_progress(
        self,
        loader,
        desc: str,
        rich_style: str | None = None,
        split: str | None = None,
        max_steps: int | None = None,
    ):
        iterable = loader if max_steps is None else islice(loader, max_steps)
        if not self.accelerator.is_local_main_process:
            return _NoProgress(iterable)
        total = len(loader) if max_steps is None else min(len(loader), max_steps)
        if self.cfg.cluster_progress_bar or not sys.stderr.isatty() or Progress is None:
            pbar = tqdm(iterable, desc=desc, disable=False, dynamic_ncols=True, total=total)
            if self.cfg.cluster_progress_bar:
                return _ThrottledTqdm(pbar, total=total)
            return _TimedTqdm(pbar)
        return _RichProgress(iterable, desc=desc, total=total, style=rich_style, split=split)

    def _progress_postfix(
        self,
        loss: torch.Tensor,
        metrics: MetricCollection,
        split: str,
        max_items: int = 3,
    ) -> dict[str, str]:
        if not self.accelerator.is_local_main_process:
            return {}
        postfix = {"split": split, "loss": f"{loss.item():.4f}"}
        # running metrics over the epoch so far only in stepwise mode: they can be expensive (e.g. AUROC)
        if self.task.metric_computation_mode != "stepwise" or not len(metrics):
            return postfix
        try:
            raw = metrics.compute()
        except Exception:
            return postfix

        postfix["metric_1"] = ""
        postfix["metric_2"] = ""
        postfix["metric_3"] = ""
        count = 0
        for key, value in raw.items():
            if count >= max_items:
                break
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                scalar = value.item()
            else:
                scalar = float(value)
            short_key = key.replace("train_", "").replace("val_", "")
            postfix[f"metric_{count + 1}"] = f"{short_key}={scalar:.4f}"
            count += 1
        return postfix

    def _log_scatter(self, split: str, labels: list, preds: list, step: int | None = None):
        figure = plt.figure(figsize=(6, 6))
        ax = figure.add_subplot(111)
        ax.scatter(labels, preds, alpha=0.5, s=12)
        ax.set_title(f"{split} Scatterplot")
        ax.set_xlabel("Ground Truth")
        ax.set_ylabel("Prediction")
        self.logger.log_figure(f"{split}_Scatterplot", figure, step=step)
        plt.close(figure)

    def _val_subset_loader(self, loader, batches_per_process: int):
        """A loader over a fixed random subset (seed 0) of ``batches_per_process`` batches per process.

        Returns None when the full set is not larger, or when the loader cannot be rebuilt over a subset (custom batch
        samplers, iterable datasets); the per-epoch validation then uses the first batches of the full loader.
        """
        if not isinstance(loader, DataLoader) or loader.batch_size is None or isinstance(loader.dataset, IterableDataset):
            warnings.warn("training.val_steps_per_epoch: the validation loader cannot be subset; using its first batches.")
            return None
        dataset = loader.dataset
        n_samples = batches_per_process * loader.batch_size * self.accelerator.num_processes
        if n_samples >= len(dataset):
            return None
        generator = torch.Generator().manual_seed(0)
        indices = torch.randperm(len(dataset), generator=generator)[:n_samples].sort().values.tolist()
        kwargs = {}
        if loader.num_workers > 0:
            kwargs = {"prefetch_factor": loader.prefetch_factor, "persistent_workers": loader.persistent_workers}
        return DataLoader(
            Subset(dataset, indices),
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=loader.num_workers,
            collate_fn=loader.collate_fn,
            pin_memory=loader.pin_memory,
            drop_last=loader.drop_last,
            timeout=loader.timeout,
            worker_init_fn=loader.worker_init_fn,
            multiprocessing_context=loader.multiprocessing_context,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Checkpoints and resuming
    # ------------------------------------------------------------------

    def _unwrap(self, model: nn.Module) -> nn.Module:
        """The plain model: without DDP / mixed-precision wrappers and without torch.compile's ``_orig_mod.`` prefix."""
        return self.accelerator.unwrap_model(model, keep_torch_compile=False)

    def _final_val(self, model: nn.Module, optimizer: torch.optim.Optimizer, val_loader) -> None:
        best_path = self.log_dir / "checkpoints" / "best.pt"
        self.accelerator.wait_for_everyone()
        # the main process decides, so every process evaluates the same weights
        load_best = broadcast_object_list([self.cfg.enable_checkpointing and best_path.exists()], from_process=0)[0]
        if load_best:
            state = torch.load(best_path, map_location="cpu", weights_only=False)
            self._unwrap(model).load_state_dict(state["model"])
            self.accelerator.print(f"Final validation with {best_path} (epoch {state['epoch']}).")
        else:
            self.accelerator.print("No best.pt found; final validation uses the last model state.")
        self._val_epoch(model, optimizer, val_loader, epoch=self.cfg.epochs - 1, final=True)

    def _checkpoint_state(self, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int) -> dict:
        unwrapped_model = self._unwrap(model)
        scaler = getattr(self.accelerator, "scaler", None)
        state = {
            "epoch": epoch,
            "model": unwrapped_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": self._scheduler.state_dict() if self._scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_metric": {"key": self._best_metric_key, "value": self._best_val_metric},
        }
        adaptation_plan = getattr(getattr(unwrapped_model, "encoder", None), "adaptation_plan", None)
        if adaptation_plan is not None:
            state["nnssl_adaptation_plan"] = adaptation_plan
        return state

    def _write_checkpoint(self, state: dict, name: str) -> None:
        ckpt_dir = self.log_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = ckpt_dir / f".{name}.tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, ckpt_dir / name)  # never leave a truncated checkpoint behind

    def _save_last_checkpoint(self, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int) -> None:
        """Write last.pt (and epoch_XXXX.pt) with everything needed to resume; called on every process."""
        rng_states = gather_object([_rng_state(self._train_loader)])
        if not self.accelerator.is_main_process:
            return
        state = self._checkpoint_state(model, optimizer, epoch)
        state["rng_states"] = rng_states
        state["sampler_seed"] = getattr(self, "_sampler_seed", None)
        state["metrics_history"] = self._metrics_history
        state["peft_state"] = {
            "gps": gps_state_dict(model, self.accelerator),
            "adalora": adalora_state_dict(model, self.accelerator),
        }
        if self.cfg.keep_epoch_checkpoints:
            self._write_checkpoint(state, f"epoch_{epoch:04d}.pt")
        self._write_checkpoint(state, "last.pt")

    def _save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        is_best: bool = False,
    ):
        """Write best.pt (``is_best``) or last.pt; kept for callers of the old API (main process only, no RNG states)."""
        state = self._checkpoint_state(model, optimizer, epoch)
        if not is_best and self.cfg.keep_epoch_checkpoints:
            self._write_checkpoint(state, f"epoch_{epoch:04d}.pt")
        self._write_checkpoint(state, "best.pt" if is_best else "last.pt")

    def _load_training_state(self, path: Path, state: dict, model, optimizer, scheduler, train_loader) -> int:
        """Restore a last.pt (loaded into ``state``) written by ``_save_last_checkpoint``; returns the epoch to continue with."""
        self._unwrap(model).load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            if state.get("scheduler") is None:
                raise ValueError(f"{path} has no scheduler state, but a scheduler is configured.")
            scheduler.load_state_dict(state["scheduler"])
        scaler = getattr(self.accelerator, "scaler", None)
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        load_adalora_state(model, self.accelerator, (state.get("peft_state") or {}).get("adalora"))
        if state.get("sampler_seed") is not None:
            self._sampler_seed = state["sampler_seed"]

        best = state.get("best_metric") or {}
        if best.get("key") == self._best_metric_key:
            self._best_val_metric = best.get("value")
        elif best.get("value") is not None:
            self.accelerator.print(
                f"Resuming with best_checkpoint_metric {self._best_metric_key} instead of {best.get('key')}: "
                "best.pt is replaced at the next improvement."
            )
        epoch = int(state["epoch"])
        history = state.get("metrics_history") or {}
        self._metrics_history = {
            split: [row for row in history.get(split, []) if int(row.get("epoch", -1)) <= epoch]
            for split in ("train", "val")
        }
        if self.accelerator.is_main_process:
            self.metrics_path.write_text(json.dumps(self._metrics_history, indent=2))

        rng_states = state.get("rng_states") or []
        if rng_states:
            index = self.accelerator.process_index
            if len(rng_states) != self.accelerator.num_processes:
                self.accelerator.print(
                    f"{path} was written by {len(rng_states)} processes, now {self.accelerator.num_processes}: "
                    "random streams continue differently."
                )
                index = min(index, len(rng_states) - 1)
            _set_rng_state(rng_states[index], train_loader)
        self.accelerator.print(f"Resumed from {path} after epoch {epoch + 1}.")
        return epoch + 1


# ---------------------------------------------------------------------------
# RNG state helpers
# ---------------------------------------------------------------------------

def _sampler_generator(loader) -> torch.Generator | None:
    """The generator that Accelerate synchronizes across processes to shuffle a prepared loader, if any."""
    return getattr(loader, "synchronized_generator", None)


def _mix_seed(*words: int) -> int:
    return int(np.random.SeedSequence([w & 0xFFFFFFFF for w in words] + [w >> 32 for w in words]).generate_state(
        2, dtype=np.uint64)[0]) & 0x7FFFFFFFFFFFFFFF


def _train_sampler(loader):
    """The index sampler with a ``generator`` attribute (RandomSampler, WeightedRandomSampler, ...) behind *loader*."""
    from torch.utils.data import BatchSampler, Sampler

    seen = set()
    stack = [getattr(loader, "batch_sampler", None), getattr(loader, "sampler", None)]
    while stack:
        obj = stack.pop(0)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, Sampler) and not isinstance(obj, BatchSampler) and hasattr(obj, "generator"):
            return obj
        stack += [getattr(obj, "batch_sampler", None), getattr(obj, "sampler", None)]
    return None


def _seed_sampler(loader, sampler_seed: int | None, epoch: int) -> None:
    """Shuffle epoch *epoch* from (sampler seed, epoch) with the sampler's own generator, not the global torch RNG."""
    if sampler_seed is None:
        return
    sampler = _train_sampler(loader)
    if sampler is None or hasattr(sampler, "set_epoch"):  # e.g. Accelerate's SeedableRandomSampler seeds per epoch
        return
    if sampler.generator is None:
        sampler.generator = torch.Generator()
    sampler.generator.manual_seed(_mix_seed(sampler_seed, epoch))


class _RngNeutralStart:
    """Iterate a multi-worker loader without letting the start of its iterator draw from the global torch RNG.

    Starting the worker iterator draws a base seed from the global RNG, but with persistent workers only in the
    first epoch of a process, so a resumed run would continue with shifted global random streams (dropout, mixup).
    Samples are loaded by the workers, so the main process' random state is not otherwise touched here.
    """

    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        state = torch.get_rng_state()
        iterator = iter(self.loader)
        try:
            first = next(iterator)
        except StopIteration:
            return
        finally:
            torch.set_rng_state(state)
        yield first
        yield from iterator


def _rng_state(loader=None) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    generator = _sampler_generator(loader)
    if generator is not None:
        state["sampler"] = generator.get_state()
    seeder = find_batch_seeder(loader)
    if seeder is not None:
        state["data_seed"] = seeder.data_seed
    return state


def _set_rng_state(state: dict, loader=None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])
    generator = _sampler_generator(loader)
    if generator is not None and state.get("sampler") is not None:
        generator.set_state(state["sampler"])
    seeder = find_batch_seeder(loader)
    if seeder is not None and state.get("data_seed") is not None:
        seeder.set_data_seed(state["data_seed"])


def _batch_size(y) -> int:
    return int(y.shape[0]) if torch.is_tensor(y) and y.ndim > 0 else 1


# ---------------------------------------------------------------------------
# Progress bars
# ---------------------------------------------------------------------------

def _wants_postfix(pbar) -> bool:
    """Whether the progress bar would show a postfix set now (bars without throttling always do)."""
    wants = getattr(pbar, "wants_postfix", None)
    return True if wants is None else wants()


class _NoProgress:
    """Iterable with a no-op ``set_postfix`` for processes that do not show progress."""

    def __init__(self, iterable):
        self._iterable = iterable

    def __iter__(self):
        return iter(self._iterable)

    def wants_postfix(self) -> bool:
        return False

    def set_postfix(self, **kwargs):
        pass


class _TimedTqdm:
    """Plain tqdm bar (e.g. stderr redirected to a log file) whose postfix is refreshed at most every few seconds."""

    POSTFIX_INTERVAL_S = 5.0

    def __init__(self, pbar):
        self._pbar = pbar
        self._last_postfix: float | None = None

    def __iter__(self):
        return iter(self._pbar)

    def wants_postfix(self) -> bool:
        now = time.monotonic()
        if self._last_postfix is not None and now - self._last_postfix < self.POSTFIX_INTERVAL_S:
            return False
        self._last_postfix = now
        return True

    def set_postfix(self, **kwargs):
        self._pbar.set_postfix(**kwargs)


# ---------------------------------------------------------------------------
# Cluster-friendly throttled tqdm wrapper
# ---------------------------------------------------------------------------

class _ThrottledTqdm:
    """Wraps a tqdm bar and throttles updates for SLURM/LSF log environments."""

    INITIAL = 5
    REMAINING = 10

    def __init__(self, pbar, total: int):
        self._pbar = pbar
        self._total = total
        self._step = 0

    def __iter__(self):
        for item in self._pbar:
            self._step += 1
            yield item

    def wants_postfix(self) -> bool:
        return self._should_update()

    def set_postfix(self, **kwargs):
        if self._should_update():
            self._pbar.set_postfix(**kwargs)

    def _should_update(self) -> bool:
        n = self._step
        total = self._total
        if n <= self.INITIAL:
            return True
        if total <= self.INITIAL:
            return n == total
        remaining_steps = total - self.INITIAL
        for i in range(1, self.REMAINING + 1):
            pos = self.INITIAL + round(i * remaining_steps / self.REMAINING)
            if n == pos:
                return True
        return False


class _RichProgress:
    """Rich-backed iterable with a tqdm-like ``set_postfix`` API."""

    POSTFIX_INTERVAL_S = 0.5

    def __init__(
        self,
        iterable,
        desc: str,
        total: int,
        style: str | None = None,
        split: str | None = None,
    ):
        self._iterable = iterable
        self._style = style
        self._split = split or ""
        self._last_postfix = None
        rich_desc = f"[{style}]{desc}[/{style}]" if style else desc
        self._progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TextColumn("{task.fields[loss]}", justify="left"),
            TextColumn("{task.fields[metric_1]}", justify="left"),
            TextColumn("{task.fields[metric_2]}", justify="left"),
            TextColumn("{task.fields[metric_3]}", justify="left"),
            transient=False,
        )
        self._task_id = self._progress.add_task(
            rich_desc,
            total=total,
            loss="",
            metric_1="",
            metric_2="",
            metric_3="",
        )

    def __iter__(self):
        with self._progress:
            for item in self._iterable:
                yield item
                self._progress.advance(self._task_id)

    def wants_postfix(self) -> bool:
        # the first step, then at most every POSTFIX_INTERVAL_S; a final update may be up to that old
        now = time.monotonic()
        if self._last_postfix is not None and now - self._last_postfix < self.POSTFIX_INTERVAL_S:
            return False
        self._last_postfix = now
        return True

    def set_postfix(self, **kwargs):
        style = self._style

        def _fmt(text: str) -> str:
            if not text:
                return ""
            return f"[{style}]{text}[/{style}]" if style else text

        loss = kwargs.get("loss", "")
        self._progress.update(
            self._task_id,
            loss=_fmt(f"{self._split}_loss={loss}" if self._split else f"loss={loss}"),
            metric_1=_fmt(kwargs.get("metric_1", "")),
            metric_2=_fmt(kwargs.get("metric_2", "")),
            metric_3=_fmt(kwargs.get("metric_3", "")),
        )
