from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal, Optional

import h5py
import numpy as np
import torch
from pydantic import BaseModel, Field
from tqdm import tqdm

from glovita.training.checkpoint_io import load_run_checkpoint
from glovita.cli.infer import _dataset_case_ids, _evaluation_data, _load_run_config, _strip_compile_prefix
from glovita.configs.cli import parse_cli
from glovita.configs.data import DataConfig
from glovita.configs.dataloading import DataloadingConfig
from glovita.configs.model import ModelConfig
from glovita.configs.peft import FullFinetuningConfig, PeftConfig
from glovita.configs.root import RootConfig, resolve_encoder_input_shape
from glovita.datasets.factory import build_dataloaders
from glovita.models.factory import build_model, use_finetuned_checkpoint
from glovita.models.feature_aggregator import aggregate_features, validate_aggregation
from glovita.models.peft.registry import apply_peft
from glovita.models.preprocessing import resolve_encoder_preprocessing_defaults


DEFAULT_OUTPUT_FILENAME_TEMPLATE = (
    "agg_{method}_{model}_{dataset}_fold{fold}_{source}_{split}_size{imgsize}_float{precision}.h5"
)


class ExtractConfig(BaseModel):
    """Feature extraction configuration.

    Two modes are supported:
    - explicit mode: provide `data` and `model`
    - checkpoint mode: provide `checkpoint_path` and reconstruct the saved run
    """

    checkpoint_path: Path | None = Field(
        default=None,
        description="Optional checkpoint from a previous GloViTa run. If set, model/config are reconstructed from the saved run directory.",
    )
    data: DataConfig | None = Field(
        default=None,
        description=(
            "Dataset configuration for explicit extraction mode. With checkpoint_path it only relocates the run's data "
            "(data_root_dir, files, split names, as in glovita_infer --data); augmentation, classes and fold stay those of the run."
        ),
    )
    model: ModelConfig | None = Field(
        default=None,
        description="Model configuration for explicit extraction mode. Not required when checkpoint_path is used.",
    )
    peft: PeftConfig = Field(
        default_factory=FullFinetuningConfig,
        description="PEFT configuration used when building the model. Defaults to full_finetuning.",
    )
    dataloading: DataloadingConfig = Field(
        default_factory=DataloadingConfig,
        description="Dataloader settings used during feature extraction.",
    )
    method: Optional[Literal["cls_token", "avg", "sum", "mean_all", "joint"]] = Field(
        default=None,
        description=(
            "Feature aggregation of token encoders (ViTs): cls_token = CLS token only, avg = mean of patch tokens, sum = sum of "
            "patch tokens, mean_all = mean of CLS and patch tokens, joint = CLS token concatenated with the mean patch token. "
            "Encoders with pooled features (CNNs, 3D encoders) are stored as returned (joint is not possible there). "
            "None: joint for token encoders, avg (the pooled features) otherwise."
        ),
    )
    split: Optional[Literal["train", "val", "test"]] = Field(
        default=None,
        description="Which split to extract. If unset, train, val, and test are processed in sequence.",
    )
    precision: Literal[16, 32] = Field(
        default=16,
        description="Output feature storage precision in the HDF5 file.",
    )
    compression: int = Field(
        default=4,
        ge=0,
        le=9,
        description="HDF5 compression level. 0 disables compression.",
    )
    output_dir: Path = Field(
        default=Path("./precomputed_features"),
        description="Directory where extracted HDF5 feature files are written.",
    )
    output_filename: str | None = Field(
        default=None,
        description=(
            "Optional output filename template. Placeholders: {method}, {model}, {dataset}, {split}, {imgsize}, {precision}, "
            "{fold} (data.fold, 'none' if unset), {checkpoint} (checkpoint stem, 'none' without one), {run} (8-character id "
            "of the checkpoint's run directory, 'none' without one) and {source} ('<run>-<checkpoint>', or 'pretrained'). "
            f"Default: {DEFAULT_OUTPUT_FILENAME_TEMPLATE}"
        ),
    )
    overwrite: bool = Field(
        default=False,
        description="Overwrite existing feature files. Without it extraction stops before writing over an existing file.",
    )
    use_eval_transform_for_train: bool = Field(
        default=True,
        description="Use the evaluation transform for the train split as well, so train feature extraction is deterministic.",
    )


def _serialize_model_name(config: ModelConfig) -> str:
    encoder = config.encoder
    for attr in ("type", "variant", "encoder_type"):
        value = getattr(encoder, attr, None)
        if value is not None:
            return str(value).replace("/", "_").replace(".", "_")
    return type(encoder).__name__.replace("Config", "").lower()


def _make_extraction_data_config(config: ExtractConfig, data_config: DataConfig) -> DataConfig:
    if not config.use_eval_transform_for_train:
        return data_config
    augmentation = data_config.augmentation
    if "train_uses_test_policy" not in type(augmentation).model_fields:
        raise RuntimeError("AugmentationConfig has no train_uses_test_policy; pass --no_use_eval_transform_for_train.")
    augmentation = augmentation.model_copy(update={"train_uses_test_policy": True})
    return data_config.model_copy(update={"augmentation": augmentation})


def _extraction_dataloading(dataloading: DataloadingConfig) -> DataloadingConfig:
    """Every split like an evaluation split: every sample once, in dataset order, no dropped batch."""
    return dataloading.model_copy(
        update={"shuffle_train": False, "drop_last_train": False, "shuffle_eval": False, "drop_last_eval": False}
    )


def _case_ids(dataset) -> list[str]:
    """Case ids of the samples in loader order: the dataset's own (or image paths relative to the image folder), else indices."""
    case_ids = _dataset_case_ids(dataset)
    return case_ids if case_ids is not None else [str(i) for i in range(len(dataset))]


def _feature_imgsize(batch_x: torch.Tensor) -> str:
    if batch_x.ndim >= 4:
        return str(int(batch_x.shape[-1]))
    return "na"


def _iter_requested_splits(config: ExtractConfig):
    if config.split is not None:
        return [config.split]
    return ["train", "val", "test"]


def _load_checkpoint_root_config(checkpoint_path: Path) -> RootConfig:
    """The run's config.json (with data.fold recovered for older cv_folds runs)."""
    return _load_run_config(checkpoint_path)


def _resolve_runtime_config(config: ExtractConfig) -> tuple[DataConfig, ModelConfig, PeftConfig]:
    if config.checkpoint_path is not None:
        root_config = _load_checkpoint_root_config(config.checkpoint_path)
        # --data relocates the run's data (paths, file names); augmentation and classes stay those of the run
        data_config = _evaluation_data(config.data, root_config.data, split="test")
        model_config = config.model if config.model is not None else root_config.model
        peft_config = config.peft if config.peft.method != "full_finetuning" else root_config.peft
        state = load_run_checkpoint(config.checkpoint_path, mmap=True)
        model_config = use_finetuned_checkpoint(model_config, config.checkpoint_path, state)
        resolve_encoder_input_shape(data_config, model_config)
        return data_config, model_config, peft_config

    if config.data is None or config.model is None:
        raise ValueError(
            "Either provide --checkpoint-path, or provide both data and model config blocks."
        )
    resolve_encoder_input_shape(config.data, config.model)
    return config.data, config.model, config.peft


def _load_checkpoint_weights(model: torch.nn.Module, checkpoint_path: Path) -> None:
    state = load_run_checkpoint(checkpoint_path)
    state_dict = state.get("model", state.get("state_dict"))
    if state_dict is None:
        raise KeyError(
            f"Checkpoint {checkpoint_path} does not contain a 'model' or 'state_dict' entry."
        )
    model.load_state_dict(_strip_compile_prefix(state_dict))


def _run_id(checkpoint_path: Path) -> str:
    """Short stable id of a checkpoint's run directory (fold directories of different groups share names)."""
    return hashlib.sha1(str(checkpoint_path.resolve().parent.parent).encode()).hexdigest()[:8]


def _resolve_output_filename(
    config: ExtractConfig,
    *,
    model_name: str,
    dataset_name: str,
    split: str,
    imgsize: str,
    fold: str | None = None,
) -> str:
    template = config.output_filename or DEFAULT_OUTPUT_FILENAME_TEMPLATE
    checkpoint_stem = config.checkpoint_path.stem if config.checkpoint_path is not None else "none"
    run = _run_id(config.checkpoint_path) if config.checkpoint_path is not None else "none"
    return template.format(
        fold="none" if fold is None else fold,
        run=run,
        source=f"run{run}-{checkpoint_stem}" if config.checkpoint_path is not None else "pretrained",
        method=config.method,
        model=model_name,
        dataset=dataset_name,
        split=split,
        imgsize=imgsize,
        precision=config.precision,
        checkpoint=checkpoint_stem,
    )


def _label_storage(y: torch.Tensor) -> tuple[tuple[int, ...], str]:
    """Per-sample label shape and HDF5 dtype taken from a batch: (,) int64 class indices, (C,) multi-hot, float regression."""
    y = torch.as_tensor(y)
    dtype = "float32" if y.is_floating_point() else "int64"
    return tuple(int(d) for d in y.shape[1:]), dtype


@torch.no_grad()
def run_extraction(config: ExtractConfig) -> None:
    data_config, model_config, peft_config = _resolve_runtime_config(config)
    extraction_data_config = _make_extraction_data_config(config, data_config)
    encoder_preprocessing = resolve_encoder_preprocessing_defaults(model_config.encoder).as_kwargs()
    train_loader, val_loader, test_loader = build_dataloaders(
        extraction_data_config,
        _extraction_dataloading(config.dataloading),
        encoder_preprocessing=encoder_preprocessing,
    )
    loaders = {"train": train_loader, "val": val_loader, "test": test_loader}

    model = build_model(model_config, output_dim=getattr(data_config, "num_classes", 1))
    model = apply_peft(model, peft_config)
    if config.checkpoint_path is not None:
        _load_checkpoint_weights(model, config.checkpoint_path)
    model.eval()
    num_prefix_tokens = model.num_prefix_tokens
    features_are_tokens = model.encoder.features_are_tokens
    if config.method is None:
        config = config.model_copy(update={"method": "joint" if features_are_tokens else "avg"})
    validate_aggregation(config.method, features_are_tokens, num_prefix_tokens)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    model_name = _serialize_model_name(model_config)
    dataset_name = getattr(data_config, "dataset", "unknown")
    fold = getattr(data_config, "fold", None)
    written: set[Path] = set()

    for split in _iter_requested_splits(config):
        loader = loaders[split]
        if loader is None:
            print(f"Skipping split {split}: dataset {dataset_name!r} has no {split} split")
            continue
        loader_iter = iter(loader)
        try:
            first_batch = next(loader_iter)
        except StopIteration:
            print(f"Skipping empty split: {split}")
            continue

        x0, y0 = first_batch
        imgsize = _feature_imgsize(x0)
        out_file = config.output_dir / _resolve_output_filename(
            config,
            model_name=model_name,
            dataset_name=dataset_name,
            split=split,
            imgsize=imgsize,
            fold=fold,
        )
        if out_file in written:
            raise ValueError(f"{out_file} would hold more than one split: add {{split}} to --output_filename.")
        if out_file.exists() and not config.overwrite:
            raise FileExistsError(f"{out_file} exists; pass --overwrite to replace it, or change --output_filename.")
        written.add(out_file)

        first_features = aggregate_features(
            model.extract_features(x0.to(device)), config.method, num_prefix_tokens
        ).detach().cpu()
        feature_dim = int(first_features.shape[-1])
        dataset_len = len(loader.dataset)
        label_shape, label_dtype = _label_storage(y0)
        print(f"Saving {split} features to {out_file}")

        with h5py.File(out_file, "w") as f:
            dset_features = f.create_dataset(
                "features",
                shape=(dataset_len, feature_dim),
                dtype=f"float{config.precision}",
                chunks=(1, feature_dim),
                compression=config.compression,
            )
            dset_labels = f.create_dataset("labels", shape=(dataset_len, *label_shape), dtype=label_dtype)
            f.create_dataset("case_ids", data=np.array(_case_ids(loader.dataset), dtype=h5py.string_dtype()))
            f.attrs["dataset"] = str(dataset_name)
            f.attrs["split"] = split
            f.attrs["method"] = config.method
            if fold is not None:
                f.attrs["fold"] = str(fold)
            if config.checkpoint_path is not None:
                f.attrs["checkpoint"] = str(config.checkpoint_path)

            first_labels = torch.as_tensor(y0).detach().cpu().numpy()
            first_features_np = first_features.numpy()
            first_batch_size = len(first_labels)
            dset_features[:first_batch_size] = first_features_np
            dset_labels[:first_batch_size] = first_labels
            index = first_batch_size

            for x, y in tqdm(loader_iter, desc=f"{split.upper()} Batches"):
                x = x.to(device)
                features = (
                    aggregate_features(model.extract_features(x), config.method, num_prefix_tokens)
                    .detach()
                    .cpu()
                    .numpy()
                )
                labels = torch.as_tensor(y).detach().cpu().numpy()
                batch_size = len(labels)
                dset_features[index : index + batch_size] = features
                dset_labels[index : index + batch_size] = labels
                index += batch_size
            if index != dataset_len:
                raise RuntimeError(f"{out_file}: wrote {index} of {dataset_len} samples.")


def main(config: ExtractConfig | None = None) -> None:
    if config is None:
        config = parse_cli(ExtractConfig)
    run_extraction(config)


if __name__ == "__main__":
    main()
