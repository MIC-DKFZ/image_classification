from __future__ import annotations

import math
from pathlib import Path
from typing import List, Literal, Optional

import torch
from pydantic import BaseModel, Field

from glovita.configs.cli import parse_cli
from glovita.configs.data import DataConfig
from glovita.configs.dataloading import DataloadingConfig
from glovita.configs.root import resolve_encoder_input_shape
from glovita.configs.task import TaskConfig
from glovita.datasets.factory import build_dataloaders
from glovita.models.factory import use_finetuned_checkpoint
from glovita.models.preprocessing import resolve_encoder_preprocessing_defaults


class InferConfig(BaseModel):
    """Checkpoint-based inference and evaluation configuration."""

    exp_dir: Path = Field(
        default=Path("./experiments"),
        description="Run directory, or any parent of run directories; checkpoints are searched recursively.",
    )
    data: Optional[DataConfig] = Field(
        default=None,
        description="Dataset configuration for evaluation. None evaluates each run on the data in its own config.json.",
    )
    dataloading: DataloadingConfig = Field(
        default_factory=DataloadingConfig,
        description="Dataloader settings for inference.",
    )
    split: Literal["test", "val"] = Field(
        default="test",
        description="Split to evaluate. val scores each run on its own validation data (no ensemble); test also ensembles all runs.",
    )
    metrics: Optional[List[str]] = Field(
        default=None,
        description="Metric names (acc, balanced_acc, f1, pr, auroc, ap, mse, mae, ...). None uses the metrics the run was trained with.",
    )
    fold: Optional[str] = Field(
        default=None,
        description="Only evaluate run directories with this fold name.",
    )
    checkpoint: Literal["last", "best"] = Field(
        default="last",
        description="Which checkpoint to evaluate: last.pt or best.pt.",
    )
    include_incomplete: bool = Field(
        default=False,
        description="Also evaluate checkpoints of runs that stopped before their last epoch (skipped by default).",
    )
    pred_output: Optional[Path] = Field(
        default=None,
        description="Optional path to save predictions, labels, probabilities, and case ids (if the dataset provides them) as a torch file.",
    )


def _collect_checkpoints(exp_dir: Path, fold: Optional[str], checkpoint: str = "last") -> List[Path]:
    candidates = sorted(exp_dir.glob(f"**/checkpoints/{checkpoint}.pt"))
    if fold is not None:
        # run directories are named <fold> or, if that was taken, <fold>_<time>_<id>
        candidates = [c for c in candidates if c.parent.parent.name.split("_")[0] == fold]
    if not candidates:
        raise FileNotFoundError(f"No '{checkpoint}.pt' checkpoints found under {exp_dir}")
    return candidates


def _load_run_config(ckpt_path: Path):
    run_dir = ckpt_path.parent.parent
    config_file = run_dir / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"config.json not found at {config_file}")
    from glovita.configs.root import RootConfig

    return RootConfig.model_validate_json(config_file.read_text())


def _load_model(ckpt_path: Path, state: dict) -> torch.nn.Module:
    from glovita.models.factory import build_model
    from glovita.models.peft.registry import apply_peft

    run_config = _load_run_config(ckpt_path)
    output_dim = getattr(run_config.data, "num_classes", 1)
    model = build_model(use_finetuned_checkpoint(run_config.model, ckpt_path, state), output_dim=output_dim)
    model = apply_peft(model, run_config.peft)

    model.load_state_dict(state["model"])
    model.eval()
    return model


def _to_device(x, device: torch.device):
    # MIL bag batches are dicts of padded features and masks
    if isinstance(x, dict):
        return {k: v.to(device) for k, v in x.items()}
    return x.to(device)


def _build_loader(data_config, run_config, ckpt_path: Path, state: dict, dataloading: DataloadingConfig, split: str):
    model_config = use_finetuned_checkpoint(run_config.model, ckpt_path, state)
    resolve_encoder_input_shape(data_config, model_config)
    encoder_preprocessing = resolve_encoder_preprocessing_defaults(model_config.encoder).as_kwargs()
    _, val_loader, test_loader = build_dataloaders(data_config, dataloading, encoder_preprocessing=encoder_preprocessing)
    loader = val_loader if split == "val" else test_loader
    if loader is None:
        raise ValueError(f"Dataset {data_config.dataset!r} has no {split} split to evaluate.")
    return loader


def _probabilities(logits: torch.Tensor, task: str, subtask: str) -> torch.Tensor | None:
    if task == "Regression":
        return None
    if subtask == "multilabel":
        return logits.sigmoid()
    return logits.softmax(dim=1)


def _compute_metrics(metric_names: List[str], data_config, outputs: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    from glovita.training.trainer import build_metrics

    collection = build_metrics(TaskConfig(metrics=metric_names), data_config, prefix="")
    results = collection(outputs, labels)
    return {k: v.item() for k, v in results.items() if v.numel() == 1}


def _print_metrics(title: str, results: dict[str, float]) -> None:
    print(f"\n{title}")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")


@torch.no_grad()
def run_inference(config: InferConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_paths = _collect_checkpoints(config.exp_dir, config.fold, config.checkpoint)
    print(f"Found {len(ckpt_paths)} checkpoint(s).")

    runs = []
    for ckpt_path in ckpt_paths:
        state = torch.load(ckpt_path, map_location="cpu", mmap=True)
        run_config = _load_run_config(ckpt_path)
        finished = state.get("epoch") is None or int(state["epoch"]) + 1 >= run_config.training.epochs
        if not finished and not config.include_incomplete and config.checkpoint == "last":
            print(f"  Skipping {ckpt_path}: stopped at epoch {int(state['epoch']) + 1} of {run_config.training.epochs}")
            continue
        runs.append((ckpt_path, state, run_config))
    if not runs:
        raise FileNotFoundError(f"No checkpoints of finished runs under {config.exp_dir}")

    reference = runs[0][2]
    task, subtask = reference.data.task, reference.data.subtask
    metric_names = config.metrics or list(reference.task.metrics)

    per_run: List[dict[str, float]] = []
    all_probs: List[torch.Tensor] = []
    all_logits: List[torch.Tensor] = []
    labels: Optional[torch.Tensor] = None
    ensemble_ok = config.split == "test"
    loader = None
    for ckpt_path, state, run_config in runs:
        data_config = config.data or run_config.data
        if config.split == "val" and getattr(data_config, "test_features_file", None) is not None:
            data_config = data_config.model_copy(update={"test_features_file": None})  # never load test data for val
        if loader is None or config.data is None:
            # the same evaluation data for every run when config.data is given: build it once
            loader = _build_loader(data_config, run_config, ckpt_path, state, config.dataloading, config.split)

        print(f"  Evaluating {ckpt_path} (epoch {state.get('epoch')})")
        model = _load_model(ckpt_path, state).to(device)
        batch_logits, batch_labels = [], []
        for x, y in loader:
            batch_logits.append(model(_to_device(x, device)).float().cpu())
            batch_labels.append(y)
        logits, run_labels = torch.cat(batch_logits), torch.cat(batch_labels)

        probs = _probabilities(logits, task, subtask)
        results = _compute_metrics(metric_names, data_config, logits.squeeze(-1) if probs is None else probs, run_labels)
        per_run.append(results)
        _print_metrics(f"{config.split} results of {ckpt_path.parent.parent}:", results)

        all_logits.append(logits)
        if probs is not None:
            all_probs.append(probs)
        if labels is None:
            labels = run_labels
        elif not torch.equal(labels, run_labels):
            ensemble_ok = False  # runs were evaluated on different data

    if len(per_run) > 1:
        summary = {}
        for k in per_run[0]:
            values = [r[k] for r in per_run]
            mean = sum(values) / len(values)
            std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
            summary[k] = f"{mean:.4f} ± {std:.4f}"
        print(f"\nMean ± std over {len(per_run)} runs ({config.split}):")
        for k, v in summary.items():
            print(f"  {k}: {v}")

    if not ensemble_ok:
        return

    if task == "Regression":
        preds = torch.stack(all_logits).mean(dim=0).squeeze(-1)
        probs = None
        outputs = preds
    else:
        probs = torch.stack(all_probs).mean(dim=0)
        preds = (probs > 0.5).long() if subtask == "multilabel" else torch.argmax(probs, dim=1)
        outputs = probs
    if len(runs) > 1:
        _print_metrics(f"Ensemble of {len(runs)} runs (test):", _compute_metrics(metric_names, config.data or reference.data, outputs, labels))

    if config.pred_output is not None:
        config.pred_output.parent.mkdir(parents=True, exist_ok=True)
        saved = {"preds": preds, "labels": labels, "checkpoints": [str(p) for p, _, _ in runs]}
        if probs is not None:
            saved["probs"] = probs
        case_ids = getattr(loader.dataset, "case_ids", None)
        if case_ids is not None:
            saved["case_ids"] = list(case_ids)
        torch.save(saved, config.pred_output)
        print(f"Predictions saved to {config.pred_output}")


def main(config: InferConfig | None = None) -> None:
    if config is None:
        config = parse_cli(InferConfig)
    run_inference(config)


if __name__ == "__main__":
    main()
