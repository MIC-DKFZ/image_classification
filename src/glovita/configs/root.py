from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field, JsonValue, model_validator

from glovita.configs.data import DataConfig
from glovita.configs.dataloading import DataloadingConfig
from glovita.configs.logging import LoggerConfig, WandbLoggerConfig
from glovita.configs.model import ModelConfig
from glovita.configs.optimizer import OptimizerConfig
from glovita.configs.peft import FullFinetuningConfig, PeftConfig
from glovita.configs.task import TaskConfig
from glovita.configs.training import TrainingConfig


def resolve_encoder_input_shape(data: DataConfig, model: ModelConfig) -> None:
    """Build encoders with an `input_shape` at an explicitly set augmentation patch size."""
    encoder = model.encoder
    patch_size = data.augmentation.patch_size
    if not hasattr(encoder, "input_shape") or patch_size is None:
        return
    patch_size = tuple(patch_size)
    if encoder.input_shape is None:
        encoder.input_shape = patch_size
    elif tuple(encoder.input_shape) != patch_size:
        raise ValueError(
            f"model.encoder.input_shape={tuple(encoder.input_shape)} and "
            f"data.augmentation.patch_size={patch_size} differ. Set only one of them or make them match."
        )


class RootConfig(BaseModel):
    """Top-level experiment configuration.

    CLI usage (tyro):
        glovita_train --data.dataset imagenet --data.data_root_dir /data/ILSVRC \
                      --model.encoder.encoder_type timm --model.encoder.type vit_base_patch16_224 \
                      --model.head.head_type classification \
                      --peft.method lora --peft.lora_rank 16 \
                      --training.epochs 20 --optimizer.lr 2e-5

    For subcommand-style selection of data / model / peft, tyro will automatically
    generate subcommands from the discriminated-union fields.
    """

    # Required: must be provided via CLI or config file
    data: DataConfig = Field(description="Dataset selection and dataset-specific defaults.")
    model: ModelConfig = Field(description="Encoder, head, and feature aggregation settings.")
    peft: PeftConfig = Field(default_factory=FullFinetuningConfig, description="Parameter-efficient fine-tuning method configuration. Defaults to full_finetuning.")

    # Optional blocks with sensible defaults
    task: TaskConfig = Field(default_factory=TaskConfig, description="Metric computation and task-level training options.")
    training: TrainingConfig = Field(default_factory=TrainingConfig, description="Training-loop and hardware settings.")
    dataloading: DataloadingConfig = Field(default_factory=DataloadingConfig, description="PyTorch DataLoader settings.")
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig, description="Optimizer and scheduler settings.")
    logger: LoggerConfig = Field(default_factory=WandbLoggerConfig, description="Experiment logger backend configuration.")
    # Arbitrary logging-only metadata injected from CLI via --add_log.* flags.
    # This is saved and logged but never used to control runtime behavior.
    add_log: dict[str, JsonValue] = Field(default_factory=dict, description="Logging-only metadata injected from the CLI via --add_log.* flags.")

    # Root directory for experiment outputs (checkpoints, logs)
    exp_dir: Path = Field(default=Path("./experiments"), description="Root directory for experiment outputs such as checkpoints and config snapshots.")

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_wandb_config(cls, data):
        if isinstance(data, dict) and "logger" not in data and "wandb" in data:
            data = dict(data)
            data["logger"] = data.pop("wandb")
        return data

    @model_validator(mode="after")
    def _resolve_encoder_input_shape(self):
        resolve_encoder_input_shape(self.data, self.model)
        return self

    @model_validator(mode="after")
    def _check_task_against_data(self):
        self.task.check_against_data(
            getattr(self.data, "task", "Classification"),
            getattr(self.data, "subtask", None),
            getattr(self.data, "num_classes", None),
        )
        if getattr(self.dataloading, "sampler", "default") == "class_balanced" and "balanced" in (
            self.task.class_weights, self.task.pos_weight
        ):
            warnings.warn(
                "dataloading.sampler='class_balanced' already balances the classes; balanced loss weights on top "
                "over-correct towards the rare classes."
            )
        return self

    @property
    def default_logger_experiment_name(self) -> str:
        """Default experiment/project name derived from the selected dataset."""
        return getattr(self.data, "dataset", "default")

    @property
    def default_mlflow_tracking_uri(self) -> str:
        """Default local MLflow file store under the global experiment root (created by the MLflow logger when used)."""
        return (self.exp_dir / "mlflow").resolve().as_uri()

    def generate_run_group(self) -> str:
        """Generate a stable per-run default group when the user did not set one."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        encoder_name = type(self.model.encoder).__name__.replace("Config", "").lower()
        head_name = type(self.model.head).__name__.replace("Config", "").lower()
        peft_name = self.peft.method
        unique_id = str(uuid4())[:8]
        return f"{timestamp}_{encoder_name}_{head_name}_{peft_name}_{unique_id}"

    def get_run_log_dir(self, group: str) -> Path:
        """Per-run log directory: exp_dir / dataset / group."""
        dataset = getattr(self.data, "dataset", "unknown")
        return self.exp_dir / dataset / group
