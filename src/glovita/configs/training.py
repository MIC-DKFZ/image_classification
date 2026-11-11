from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class TrainingConfig(BaseModel):
    """Controls the training loop and hardware settings."""

    epochs: int = Field(default=20, ge=1, description="Number of training epochs.")
    # Accelerate precision: "no" = fp32, "fp16", "bf16"
    precision: Literal["no", "fp16", "bf16"] = Field(default="bf16", description="Mixed-precision mode used by Accelerate.")
    gradient_accumulation_steps: int = Field(default=1, ge=1, description="Number of optimization steps to accumulate before each optimizer update.")
    gradient_clip_val: Optional[float] = Field(default=None, description="Clip the global gradient norm to this value before each optimizer update.")
    seed: Optional[int] = Field(
        default=None,
        description="Global random seed (python, numpy, torch). Each process uses seed + its rank, so augmentations differ between DDP ranks.",
    )
    # torch.compile the model before training
    compile: bool = Field(default=False, description="Compile the model with torch.compile before training.")
    enable_checkpointing: bool = Field(default=True, description="Write last.pt and best.pt checkpoints during training.")
    keep_epoch_checkpoints: bool = Field(default=False, description="Also keep an epoch_XXXX.pt checkpoint for every epoch (by default only last.pt and best.pt are kept).")
    best_checkpoint_metric: str | None = Field(
        default=None,
        description=(
            "Validation metric that selects best.pt, by its logged name with or without the 'val_' prefix (case-insensitive), "
            "e.g. 'F1', 'val_AUROC', 'Balanced_Accuracy', 'MSE', 'F1_class_0', or 'loss' / 'val_loss'. Loss, MSE and MAE are "
            "minimised, all others maximised. None uses the first entry of task.metrics."
        ),
    )
    resume: Union[bool, Path] = Field(
        default=False,
        description=(
            "Continue an interrupted run from its last.pt (model, optimizer, scheduler, grad scaler, epoch, best metric and RNG "
            "states), writing into the same run directory. True resumes the run in exp_dir/<dataset>/<logger.group>/<fold> "
            "(requires an explicit logger.group; starts fresh there if it has no last.pt yet, so the same command can be "
            "resubmitted). A path resumes from that run directory or last.pt, or, for cv_folds > 1, from a group directory "
            "with one run directory per fold. Finished folds are skipped."
        ),
    )
    cluster_progress_bar: bool = Field(default=False, description="Use reduced progress-bar output for cluster environments.")
    # Cross-validation: 1 = no CV, k>1 = k-fold CV
    cv_folds: int = Field(default=1, ge=1, description="Number of cross-validation folds to train one after another (1 = the dataset's default split or data.fold).")
    num_sanity_val_steps: int = Field(default=0, ge=0, description="Number of validation batches to run before the first training epoch.")
    train_steps_per_epoch: Optional[int] = Field(default=None, ge=1, description="Maximum number of optimizer steps per training epoch (micro-batches = steps x gradient_accumulation_steps). None uses the full training set.")
    val_steps_per_epoch: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Validate every epoch on a fixed random subset of the validation set (drawn once with a fixed seed, the same "
            "samples every epoch) of this many batches per process, instead of the full set. best.pt is selected on this "
            "subset and evaluated on the full validation set after training. None uses the full validation set."
        ),
    )
    ddp_find_unused_parameters: bool = Field(default=False, description="Allow DDP to handle parameters that receive no gradient in a step.")

    @model_validator(mode="after")
    def resume_needs_checkpoints(self) -> "TrainingConfig":
        if self.resume is not False and not self.enable_checkpointing:
            raise ValueError("training.resume needs training.enable_checkpointing (it continues from checkpoints/last.pt).")
        return self

    @field_validator("gradient_clip_val")
    @classmethod
    def clip_val_positive(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and v <= 0:
            raise ValueError("gradient_clip_val must be positive")
        return v
