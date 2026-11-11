from __future__ import annotations

import json
from pathlib import Path

from glovita.configs.logging import LoggerConfig, MlflowLoggerConfig, NoLoggerConfig, WandbLoggerConfig
from glovita.logging.base import ExperimentLogger
from glovita.logging.mlflow_logger import MlflowLogger
from glovita.logging.null_logger import NullLogger
from glovita.logging.wandb_logger import WandbLogger


def build_logger(
    logger_config: LoggerConfig,
    *,
    log_dir: Path,
    default_experiment_name: str,
    default_tracking_uri: str | None = None,
    group: str,
    extra_tags: list[str] | None = None,
    resume: bool = False,
) -> ExperimentLogger:
    """Instantiate the selected experiment logger backend.

    The backend's run id is kept in ``log_dir/logger_run.json``; with ``resume`` an interrupted run of the same backend
    is continued (same W&B / MLflow run) instead of starting a new one.
    """
    if isinstance(logger_config, NoLoggerConfig):
        return NullLogger()
    backend = logger_config.backend
    run_file = log_dir / RUN_FILE
    resume_id = None
    if resume and run_file.exists():
        previous = json.loads(run_file.read_text())
        if previous.get("backend") == backend:
            resume_id = previous.get("id")
    if isinstance(logger_config, WandbLoggerConfig):
        logger = WandbLogger(
            logger_config,
            log_dir=log_dir,
            default_project=default_experiment_name,
            group=group,
            extra_tags=extra_tags,
            resume_id=resume_id,
        )
    elif isinstance(logger_config, MlflowLoggerConfig):
        logger = MlflowLogger(
            logger_config,
            default_experiment_name=default_experiment_name,
            default_tracking_uri=default_tracking_uri,
            group=group,
            extra_tags=extra_tags,
            resume_id=resume_id,
        )
    else:
        raise TypeError(f"Unsupported logger config: {type(logger_config).__name__}")
    if logger.run_id is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        run_file.write_text(json.dumps({"backend": backend, "id": logger.run_id}))
    return logger


RUN_FILE = "logger_run.json"
