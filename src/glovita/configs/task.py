from __future__ import annotations

from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator

CLASSIFICATION_METRICS = {"acc", "balanced_acc", "f1", "f1_per_class", "pr", "top5acc", "auroc", "ap"}
REGRESSION_METRICS = {"mse", "mae"}


def is_single_logit_binary(task: str, num_classes: int | None) -> bool:
    """Binary classification with one output logit (BCE on the logit, sigmoid probabilities)."""
    return task == "Classification" and num_classes == 1


def check_metrics_for_task(metrics: List[str], task: str, subtask: str | None, num_classes: int | None) -> None:
    """Raise a ValueError for metrics that cannot be computed for this task (instead of silently skipping them)."""
    if task == "Regression":
        invalid = sorted(set(metrics) - REGRESSION_METRICS)
        if invalid:
            raise ValueError(f"task.metrics {invalid} are classification metrics; Regression supports {sorted(REGRESSION_METRICS)}.")
        return
    invalid = sorted(set(metrics) - CLASSIFICATION_METRICS)
    if invalid:
        raise ValueError(f"task.metrics {invalid} are regression metrics; Classification supports {sorted(CLASSIFICATION_METRICS)}.")
    if "top5acc" in metrics:
        if subtask == "multilabel" or is_single_logit_binary(task, num_classes):
            raise ValueError("task.metrics 'top5acc' is only defined for multiclass classification.")
        if num_classes is not None and num_classes <= 5:
            raise ValueError(f"task.metrics 'top5acc' needs more than 5 classes (num_classes={num_classes}): it would always be 1.0.")


class TaskConfig(BaseModel):
    """Task definition: what to predict and how to measure it.

    These settings are shared across all datasets for a given experiment run.
    Dataset-specific values (num_classes, task type) live in DataConfig.
    """

    metrics: List[str] = Field(
        default_factory=lambda: ["acc", "f1"],
        description=(
            "Metric names to compute during training, validation and inference. Classification: acc, balanced_acc, f1, "
            "f1_per_class, pr (precision + recall), top5acc (multiclass with > 5 classes), auroc, ap. Regression: mse, mae. "
            "The first one selects best.pt unless training.best_checkpoint_metric is set."
        ),
    )
    metric_computation_mode: Literal["stepwise", "epochwise"] = Field(
        default="epochwise",
        description=(
            "Logged metrics are always computed over the whole epoch. 'stepwise' also shows running metrics (over the epoch "
            "so far, refreshed at most every few seconds) in the progress bar; 'epochwise' shows only the loss there, "
            "which avoids recomputing expensive metrics such as AUROC during the epoch."
        ),
    )
    result_plot: Optional[Literal["val", "all"]] = Field(
        default=None,
        description=(
            "Log confusion matrices (classification; one 2x2 matrix per label for multilabel) or regression scatter plots "
            "every epoch, for validation only ('val') or for training and validation ('all')."
        ),
    )
    label_smoothing: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Label smoothing. Cross-entropy: torch label_smoothing; BCE (multilabel, single-logit binary): targets y * (1 - s) + s / 2.",
    )
    class_weights: Union[List[float], Literal["balanced"], None] = Field(
        default=None,
        description=(
            "Per-class weights of the cross-entropy loss (multiclass, one per class), or 'balanced' for "
            "n_samples / (num_classes * n_samples_of_class) from the training labels."
        ),
    )
    pos_weight: Union[List[float], float, Literal["balanced"], None] = Field(
        default=None,
        description=(
            "Weight of positive targets in the BCE loss (multilabel: one per label or one for all; single-logit binary: one "
            "value), or 'balanced' for n_negative / n_positive per label from the training labels."
        ),
    )
    mixup: bool = Field(default=False, description="Enable mixup augmentation in the training loop (tensor inputs only).")
    mixup_alpha: float = Field(default=0.2, gt=0.0, description="Beta distribution alpha parameter used by mixup.")

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, v: List[str]) -> List[str]:
        valid = CLASSIFICATION_METRICS | REGRESSION_METRICS
        invalid = set(v) - valid
        if invalid:
            raise ValueError(f"Unknown metrics: {invalid}. Valid: {valid}")
        return v

    @field_validator("class_weights")
    @classmethod
    def validate_class_weights(cls, v):
        if isinstance(v, list) and (not v or any(w < 0 for w in v)):
            raise ValueError("task.class_weights must be a non-empty list of non-negative weights.")
        return v

    @field_validator("pos_weight")
    @classmethod
    def validate_pos_weight(cls, v):
        values = v if isinstance(v, list) else [v] if isinstance(v, (int, float)) else []
        if isinstance(v, list) and not v:
            raise ValueError("task.pos_weight must not be an empty list.")
        if any(w <= 0 for w in values):
            raise ValueError("task.pos_weight values must be positive.")
        return v

    def check_against_data(self, task: str, subtask: str | None, num_classes: int | None) -> None:
        """Validate metrics and loss weights against the dataset's task, subtask and number of classes."""
        check_metrics_for_task(self.metrics, task, subtask, num_classes)
        binary = is_single_logit_binary(task, num_classes)
        bce = task == "Classification" and (subtask == "multilabel" or binary)
        if self.class_weights is not None:
            if task != "Classification" or bce:
                raise ValueError(
                    "task.class_weights applies to the multiclass cross-entropy loss; use task.pos_weight for multilabel "
                    "or single-logit binary classification." if bce else "task.class_weights is not supported for Regression."
                )
            if isinstance(self.class_weights, list) and num_classes is not None and len(self.class_weights) != num_classes:
                raise ValueError(f"task.class_weights has {len(self.class_weights)} entries, but num_classes={num_classes}.")
        if self.pos_weight is not None:
            if not bce:
                raise ValueError(
                    "task.pos_weight applies to BCE losses (multilabel or single-logit binary classification); "
                    "use task.class_weights for multiclass." if task == "Classification" else "task.pos_weight is not supported for Regression."
                )
            if isinstance(self.pos_weight, list) and num_classes is not None and len(self.pos_weight) not in (1, num_classes):
                raise ValueError(f"task.pos_weight has {len(self.pos_weight)} entries, but num_classes={num_classes}.")
