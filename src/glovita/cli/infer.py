from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Literal, Optional

import torch
from pydantic import BaseModel, Field

from glovita.training.checkpoint_io import load_run_checkpoint
from glovita.configs.cli import parse_cli
from glovita.configs.data import DataConfig
from glovita.configs.dataloading import DataloadingConfig
from glovita.configs.root import resolve_encoder_input_shape
from glovita.configs.task import TaskConfig
from glovita.datasets.factory import build_dataloaders
from glovita.models.factory import use_finetuned_checkpoint
from glovita.models.preprocessing import resolve_encoder_preprocessing_defaults

# Fields of --data that only say where the data is (and how its files are named); everything else
# (augmentation, classes, task, preloading, standardization) is taken from each run's config.json.
DATA_LOCATION_FIELDS = (
    "data_root_dir",
    "train_features_file",
    "val_features_file",
    "test_features_file",
    "images_dir",
    "split_source",
    "label_source",
    "split_file",
    "labels_file",
    "path_column",
    "label_column",
    "train_split_name",
    "val_split_name",
    "test_split_name",
    "allowed_exts",
)
# Augmentation fields that make the evaluation input match the training input when --data names another dataset.
EVAL_INPUT_FIELDS = ("image_size", "resize_size", "crop_size", "patch_size", "mean", "std")


class InferConfig(BaseModel):
    """Checkpoint-based inference and evaluation configuration."""

    exp_dir: Path = Field(
        default=Path("./experiments"),
        description="Run directory, or any parent of run directories; checkpoints are searched recursively.",
    )
    data: Optional[DataConfig] = Field(
        default=None,
        description=(
            "Where to find the evaluation data. None evaluates each run on the data in its own config.json. "
            "For the run's own dataset type only the location fields are used (data_root_dir, feature files, "
            "images_dir, split/label file names and columns, split names, dataset_kwargs); augmentation, classes, "
            "task and fold stay those of the run. For another dataset type the whole block is used, with the run's "
            "image_size/resize_size/crop_size/patch_size/mean/std filling unset augmentation fields."
        ),
    )
    dataloading: DataloadingConfig = Field(
        default_factory=DataloadingConfig,
        description="Dataloader settings for inference (evaluation order, no shuffling, no dropped batches).",
    )
    split: Literal["test", "val"] = Field(
        default="test",
        description="Split to evaluate. val scores each run on its own validation data (its own fold, no ensemble); test also ensembles all runs.",
    )
    ensemble: bool = Field(
        default=True,
        description=(
            "With split test, also ensemble all runs. They must share dataset, task, subtask and number of classes "
            "and be evaluated on the same cases; otherwise inference stops with an error (use --no_ensemble to only score each run)."
        ),
    )
    metrics: Optional[List[str]] = Field(
        default=None,
        description="Metric names (acc, balanced_acc, f1, f1_per_class, pr, auroc, ap, mse, mae, ...). None uses the metrics the run was trained with.",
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
        description=(
            "Optional torch file with the outputs: 'runs' holds per-run preds, labels, probs (classification), case_ids "
            "and metrics; top-level preds/labels/probs/case_ids are the ensemble (test) or the single evaluated run."
        ),
    )


def _collect_checkpoints(exp_dir: Path, fold: Optional[str], checkpoint: str = "last") -> List[Path]:
    candidates = sorted(exp_dir.glob(f"**/checkpoints/{checkpoint}.pt"))
    if fold is not None:
        # run directories are named <fold> or, if that was taken, <fold>_<time>_<id>
        candidates = [c for c in candidates if c.parent.parent.name.split("_")[0] == fold]
    if not candidates:
        raise FileNotFoundError(f"No '{checkpoint}.pt' checkpoints found under {exp_dir}")
    return candidates


def _resolved_fold(run_dir: Path) -> Optional[str]:
    """data.fold of resolved_config.json, which older runs wrote although config.json had fold null."""
    resolved_file = run_dir / "resolved_config.json"
    if not resolved_file.exists():
        return None
    try:
        data = json.loads(resolved_file.read_text()).get("data") or {}
    except (json.JSONDecodeError, AttributeError):
        return None
    fold = data.get("fold") if isinstance(data, dict) else None
    return None if fold is None else str(fold)


def _load_run_config(ckpt_path: Path):
    run_dir = ckpt_path.parent.parent
    config_file = run_dir / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"config.json not found at {config_file}")
    from glovita.configs.root import RootConfig

    config = RootConfig.model_validate_json(config_file.read_text())
    if getattr(config.data, "fold", None) is None:
        fold = _resolved_fold(run_dir)
        if fold is not None:  # runs of a cv_folds sweep stored fold null in config.json
            print(f"  {run_dir}: config.json has no data.fold, using fold {fold} from resolved_config.json")
            config = config.model_copy(update={"data": config.data.model_copy(update={"fold": fold})})
    return config


def _strip_compile_prefix(state_dict: dict) -> dict:
    """Remove the `_orig_mod.` that torch.compile put into the keys of checkpoints saved by older runs."""
    if not any("_orig_mod." in k for k in state_dict):
        return state_dict
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}


def _load_model(ckpt_path: Path, state: dict) -> torch.nn.Module:
    from glovita.models.factory import build_model
    from glovita.models.peft.registry import apply_peft

    run_config = _load_run_config(ckpt_path)
    output_dim = getattr(run_config.data, "num_classes", 1)
    model = build_model(use_finetuned_checkpoint(run_config.model, ckpt_path, state), output_dim=output_dim)
    model = apply_peft(model, run_config.peft)

    model.load_state_dict(_strip_compile_prefix(state["model"]))
    model.eval()
    return model


def _to_device(x, device: torch.device):
    # MIL bag batches are dicts of padded features and masks
    if isinstance(x, dict):
        return {k: v.to(device) for k, v in x.items()}
    return x.to(device)


def _eval_dataloading(dataloading: DataloadingConfig) -> DataloadingConfig:
    """Every case once, in dataset order: needed to align runs and case ids."""
    return dataloading.model_copy(update={"shuffle_eval": False, "drop_last_eval": False})


def _build_loader(data_config, run_config, ckpt_path: Path, state: dict, dataloading: DataloadingConfig, split: str):
    model_config = use_finetuned_checkpoint(run_config.model, ckpt_path, state)
    resolve_encoder_input_shape(data_config, model_config)
    encoder_preprocessing = resolve_encoder_preprocessing_defaults(model_config.encoder).as_kwargs()
    _, val_loader, test_loader = build_dataloaders(
        data_config, _eval_dataloading(dataloading), encoder_preprocessing=encoder_preprocessing
    )
    loader = val_loader if split == "val" else test_loader
    if loader is None:
        raise ValueError(f"Dataset {data_config.dataset!r} has no {split} split to evaluate.")
    return loader


def _loader_key(data_config, run_config, ckpt_path: Path, state: dict) -> str:
    """What the evaluation loader of a run depends on: its data config and its encoder's preprocessing."""
    model_config = use_finetuned_checkpoint(run_config.model.model_copy(deep=True), ckpt_path, state)
    resolve_encoder_input_shape(data_config, model_config)
    preprocessing = resolve_encoder_preprocessing_defaults(model_config.encoder).as_kwargs()
    return data_config.model_dump_json() + json.dumps(preprocessing, sort_keys=True, default=str)


def _evaluation_data(given, run_data, split: str):
    """The data config a run is evaluated on: the run's own, with the locations of --data applied (see InferConfig.data)."""
    if given is None:
        data = run_data
    elif given.dataset == run_data.dataset:
        update = {f: getattr(given, f) for f in DATA_LOCATION_FIELDS if f in type(run_data).model_fields}
        update["dataset_kwargs"] = {**run_data.dataset_kwargs, **given.dataset_kwargs}
        data = run_data.model_copy(update=update)
    else:
        for field in ("task", "subtask", "num_classes"):
            if getattr(given, field, None) != getattr(run_data, field, None):
                raise ValueError(
                    f"--data ({given.dataset}) has {field}={getattr(given, field, None)!r}, but the run was trained "
                    f"with {field}={getattr(run_data, field, None)!r} on {run_data.dataset}."
                )
        filled = {
            f: getattr(run_data.augmentation, f)
            for f in EVAL_INPUT_FIELDS
            if getattr(given.augmentation, f) is None and getattr(run_data.augmentation, f) is not None
        }
        data = given.model_copy(update={"augmentation": given.augmentation.model_copy(update=filled)})
        if data.fold is None and run_data.fold is not None:
            data = data.model_copy(update={"fold": run_data.fold})
        if filled:
            print(f"  evaluation input as in training: {filled}")
    if split == "val" and getattr(data, "test_features_file", None) is not None:
        data = data.model_copy(update={"test_features_file": None})  # never load test data for val
    return data


def _single_logit(logits: torch.Tensor, task: str, subtask: str) -> bool:
    """Binary classification with one output logit (num_classes=1)."""
    return task == "Classification" and subtask != "multilabel" and logits.ndim == 2 and logits.shape[1] == 1


def _probabilities(logits: torch.Tensor, task: str, subtask: str) -> torch.Tensor | None:
    if task == "Regression":
        return None
    if subtask == "multilabel" or _single_logit(logits, task, subtask):
        return logits.sigmoid()  # single logit: probability of class 1, shape (N, 1)
    return logits.softmax(dim=1)


def _predictions(probs: torch.Tensor, subtask: str) -> torch.Tensor:
    if subtask == "multilabel":
        return (probs > 0.5).long()
    if probs.shape[1] == 1:
        return (probs[:, 0] > 0.5).long()
    return torch.argmax(probs, dim=1)


def _metric_outputs(outputs: torch.Tensor, task: str, subtask: str) -> torch.Tensor:
    """Regression values and single-logit probabilities go to the metrics as (N,)."""
    if task == "Regression" or (task == "Classification" and subtask != "multilabel" and outputs.ndim == 2 and outputs.shape[1] == 1):
        return outputs.reshape(-1)
    return outputs


def _compute_metrics(metric_names: List[str], data_config, outputs: torch.Tensor, labels: torch.Tensor) -> dict[str, float | list[float]]:
    """Scalar metrics as floats, per-class metrics (f1_per_class, ...) as lists."""
    from glovita.training.trainer import build_metrics

    collection = build_metrics(TaskConfig(metrics=metric_names), data_config, prefix="")
    results = collection(outputs, labels)
    return {k: v.item() if v.numel() == 1 else v.flatten().tolist() for k, v in results.items()}


def _format_value(value) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(f"{v:.4f}" for v in value) + "]"
    return f"{value:.4f}"


def _print_metrics(title: str, results: dict) -> None:
    print(f"\n{title}")
    for k, v in results.items():
        print(f"  {k}: {_format_value(v)}")


def _mean_std(values: list[float]) -> str:
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    return f"{mean:.4f} ± {std:.4f}"


def _summarize(per_run: List[dict]) -> dict[str, str]:
    """Mean ± std over runs of every metric they share (per class for list-valued metrics)."""
    summary = {}
    for k in per_run[0]:
        values = [r.get(k) for r in per_run]
        if any(v is None for v in values):
            continue
        if isinstance(values[0], list):
            if len({len(v) for v in values}) == 1:
                summary[k] = "[" + ", ".join(_mean_std(list(c)) for c in zip(*values)) + "]"
        else:
            summary[k] = _mean_std(values)
    return summary


def _dataset_case_ids(dataset) -> Optional[list[str]]:
    """Case ids in dataset order: the dataset's `case_ids`, else image paths relative to its image folder without suffix, else None."""
    from torch.utils.data import Subset

    indices = None
    while isinstance(dataset, Subset):
        indices = [int(i) for i in dataset.indices] if indices is None else [int(dataset.indices[i]) for i in indices]
        dataset = dataset.dataset
    case_ids = getattr(dataset, "case_ids", None)
    if case_ids is not None:
        case_ids = [str(c) for c in case_ids]
    else:
        paths, images_root = getattr(dataset, "img_paths", None), getattr(dataset, "images_root", None)
        if paths is None or images_root is None:
            return None
        case_ids = []
        for path in map(Path, paths):
            try:
                case_ids.append(str(path.relative_to(images_root).with_suffix("")))
            except ValueError:
                case_ids.append(str(path.with_suffix("")))
    return case_ids if indices is None else [case_ids[i] for i in indices]


def _group_key(data_config) -> tuple:
    return (
        getattr(data_config, "dataset", None),
        getattr(data_config, "task", None),
        getattr(data_config, "subtask", None),
        getattr(data_config, "num_classes", None),
    )


def _describe_group(key: tuple) -> str:
    return f"dataset={key[0]}, task={key[1]}, subtask={key[2]}, num_classes={key[3]}"


def _save_predictions(path: Path, saved: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, path)
    print(f"Predictions saved to {path}")


@torch.no_grad()
def run_inference(config: InferConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_paths = _collect_checkpoints(config.exp_dir, config.fold, config.checkpoint)
    print(f"Found {len(ckpt_paths)} checkpoint(s).")

    runs = []
    for ckpt_path in ckpt_paths:
        state = load_run_checkpoint(ckpt_path, mmap=True)
        run_config = _load_run_config(ckpt_path)
        finished = state.get("epoch") is None or int(state["epoch"]) + 1 >= run_config.training.epochs
        if not finished and not config.include_incomplete and config.checkpoint == "last":
            print(f"  Skipping {ckpt_path}: stopped at epoch {int(state['epoch']) + 1} of {run_config.training.epochs}")
            continue
        data_config = _evaluation_data(config.data, run_config.data, config.split)
        runs.append((ckpt_path, state, run_config, data_config))
    if not runs:
        raise FileNotFoundError(f"No checkpoints of finished runs under {config.exp_dir}")

    groups: dict[tuple, list[Path]] = {}
    for ckpt_path, _, _, data_config in runs:
        groups.setdefault(_group_key(data_config), []).append(ckpt_path.parent.parent)
    print(f"{len(runs)} run(s) in {len(groups)} group(s):")
    for key, run_dirs in groups.items():
        print(f"  {_describe_group(key)}: {len(run_dirs)} run(s)")
        for run_dir in run_dirs:
            print(f"    {run_dir}")
    ensemble = config.split == "test" and config.ensemble and len(runs) > 1
    if ensemble and len(groups) > 1:
        raise ValueError(
            f"Cannot ensemble the {len(runs)} runs under {config.exp_dir}: they belong to {len(groups)} different "
            "dataset/task groups (listed above). Point --exp_dir at one experiment group, select runs with --fold, "
            "or pass --no_ensemble to only score each run."
        )

    per_run: List[dict] = []
    outputs_per_run: List[dict] = []
    loader, loader_key = None, None
    for ckpt_path, state, run_config, data_config in runs:
        key = _loader_key(data_config, run_config, ckpt_path, state)
        if key != loader_key:  # runs with the same data and preprocessing share one loader
            loader = _build_loader(data_config, run_config, ckpt_path, state, config.dataloading, config.split)
            loader_key = key

        print(f"  Evaluating {ckpt_path} (epoch {state.get('epoch')})")
        model = _load_model(ckpt_path, state).to(device)
        batch_logits, batch_labels = [], []
        for x, y in loader:
            batch_logits.append(model(_to_device(x, device)).float().cpu())
            batch_labels.append(torch.as_tensor(y))
        logits, run_labels = torch.cat(batch_logits), torch.cat(batch_labels)

        task, subtask = data_config.task, data_config.subtask
        probs = _probabilities(logits, task, subtask)
        metric_names = config.metrics or list(run_config.task.metrics)
        outputs = logits if probs is None else probs
        results = _compute_metrics(metric_names, data_config, _metric_outputs(outputs, task, subtask), run_labels)
        per_run.append(results)
        _print_metrics(f"{config.split} results of {ckpt_path.parent.parent}:", results)

        run_outputs = {
            "checkpoint": str(ckpt_path),
            "logits": logits,
            "labels": run_labels,
            "preds": logits.squeeze(-1) if probs is None else _predictions(probs, subtask),
            "case_ids": _dataset_case_ids(loader.dataset),
            "metrics": results,
            "group": _group_key(data_config),
        }
        if probs is not None:
            run_outputs["probs"] = probs
        outputs_per_run.append(run_outputs)

    for key, run_dirs in groups.items():
        group_results = [r for r, o in zip(per_run, outputs_per_run) if o["group"] == key]
        if len(group_results) > 1:
            print(f"\nMean ± std over {len(group_results)} runs ({config.split}, {_describe_group(key)}):")
            for k, v in _summarize(group_results).items():
                print(f"  {k}: {v}")

    saved = {"runs": outputs_per_run, "checkpoints": [str(p) for p, _, _, _ in runs]}
    if len(runs) == 1:
        saved.update({k: outputs_per_run[0][k] for k in ("preds", "labels", "probs", "case_ids") if outputs_per_run[0].get(k) is not None})
    if config.pred_output is not None:  # per-run outputs first: kept even if the ensemble is refused below
        _save_predictions(config.pred_output, saved)

    if not ensemble:
        return

    reference = outputs_per_run[0]
    for other in outputs_per_run[1:]:
        if reference["case_ids"] is not None and other["case_ids"] is not None and reference["case_ids"] != other["case_ids"]:
            raise ValueError(
                f"Cannot ensemble: {other['checkpoint']} was evaluated on other cases than {reference['checkpoint']}. "
                "Pass --no_ensemble to only score each run."
            )
        if reference["labels"].shape != other["labels"].shape or not torch.equal(reference["labels"], other["labels"]):
            raise ValueError(
                f"Cannot ensemble: {other['checkpoint']} and {reference['checkpoint']} were evaluated on different labels. "
                "Pass --no_ensemble to only score each run."
            )

    _, _, reference_config, data_config = runs[0]
    task, subtask = data_config.task, data_config.subtask
    labels = reference["labels"]
    if task == "Regression":
        preds = torch.stack([o["logits"] for o in outputs_per_run]).mean(dim=0).squeeze(-1)
        probs = None
        outputs = preds
    else:
        probs = torch.stack([o["probs"] for o in outputs_per_run]).mean(dim=0)
        preds = _predictions(probs, subtask)
        outputs = probs
    metric_names = config.metrics or list(reference_config.task.metrics)
    ensemble_results = _compute_metrics(metric_names, data_config, _metric_outputs(outputs, task, subtask), labels)
    _print_metrics(f"Ensemble of {len(runs)} runs (test):", ensemble_results)

    if config.pred_output is not None:
        saved.update({"preds": preds, "labels": labels, "ensemble_metrics": ensemble_results})
        if probs is not None:
            saved["probs"] = probs
        if reference["case_ids"] is not None:
            saved["case_ids"] = reference["case_ids"]
        _save_predictions(config.pred_output, saved)


def main(config: InferConfig | None = None) -> None:
    if config is None:
        config = parse_cli(InferConfig)
    run_inference(config)


if __name__ == "__main__":
    main()
