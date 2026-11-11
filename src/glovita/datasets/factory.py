"""Dataset factory: registry-based dataset + dataloader construction.

This mirrors the model-side registry style:
  - one central registry controls dataset wiring
  - dataset implementations stay plain torch ``Dataset`` classes
  - no per-dataset DataModule class is required for the training runtime

To add a new dataset, you typically only need:
  1) a dataset class in ``datasets/<name>.py`` (split-aware for train/val[/test])
  2) ``build_train_transform`` / ``build_test_transform`` in
     ``augmentation/policies/dataset_specific/<name>.py`` or one of the shared
     2D/3D defaults
  3) one entry in ``_DATASET_REGISTRY`` below

Conventions every builder follows:
  - ``config.fold`` is honoured (split files with folds, see ``glovita.datasets.splits``);
    datasets without folds reject any fold other than the default
  - the test dataset is ``None`` when the dataset has no test split (CIFAR and ImageNet
    use their official validation set as val and test, explicitly)
  - every dataset exposes ``.labels`` (or ``.targets``), which are checked against
    ``config.num_classes`` once all splits are built
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision.datasets import CIFAR10, CIFAR100, ImageNet

from glovita.augmentation.policies.metadata import mark_encoder_default
from glovita.augmentation.policies.registry import build_transforms, resolve_policy_names
from glovita.datasets.generic_3d_dataset import Generic3DDataset, dataset_spacing
from glovita.datasets.generic_image_dataset import GenericImageDataset
from glovita.datasets.precomputed_features import PrecomputedFeaturesDataset
from glovita.datasets.splits import check_no_folds, split_names
from glovita.datasets.utils import EpochBatchSeeder, seed_worker
from glovita.configs.data import DataConfig
from glovita.configs.dataloading import DataloadingConfig


DatasetBuilder = Callable[..., tuple[Dataset, Dataset, Dataset | None]]


@dataclass(frozen=True)
class DatasetSpec:
    build_datasets: DatasetBuilder


def _import_attr(module_path: str, attr: str):
    module = import_module(module_path)
    return getattr(module, attr)


def _resolve_augmentation_kwargs(config: DataConfig, encoder_preprocessing: dict | None) -> dict:
    """Merge encoder-derived preprocessing defaults with explicit data overrides."""
    kwargs = dict(encoder_preprocessing or {})
    augmentation = config.augmentation
    data_overrides = {
        "image_size": augmentation.image_size,
        "resize_size": augmentation.resize_size,
        "crop_size": augmentation.crop_size,
        "cutout_size": augmentation.cutout_size,
        "patch_size": augmentation.patch_size,
        "mean": augmentation.mean,
        "std": augmentation.std,
    }
    for key, value in data_overrides.items():
        if value is not None:
            kwargs[key] = value
    kwargs.update(_dataset_defaults(config))
    return kwargs


def _dataset_defaults(config: DataConfig) -> dict:
    """Augmentation defaults read from the data itself, below explicit settings and ignored by policies without them.

    Generic 3D datasets: ``spacing`` from dataset.json (or the per-case metadata), so the 3D train policies restrict
    rotation, scaling and low-resolution simulation for anisotropic data; ``train_kwargs.spacing`` overrides it.
    """
    if getattr(config, "dataset", None) != "generic_3d_dataset" or config.data_root_dir is None:
        return {}
    spacing = dataset_spacing(str(config.data_root_dir), config.dataset_kwargs.get("images_dir", "images"))
    return {} if spacing is None else {"spacing": mark_encoder_default(spacing)}


def _resolve_train_augmentation_kwargs(config: DataConfig) -> dict:
    return dict(config.augmentation.train_kwargs)


def _resolve_test_augmentation_kwargs(config: DataConfig) -> dict:
    return dict(config.augmentation.test_kwargs)


def _build_transforms(config: DataConfig, encoder_preprocessing: dict | None) -> tuple[object, object]:
    """Train and test transforms of ``config``; ``augmentation.train_uses_test_policy`` gives train the test transform."""
    return build_transforms(
        config.dataset,
        train_policy=config.augmentation.train_policy,
        test_policy=config.augmentation.test_policy,
        train_overrides=_resolve_train_augmentation_kwargs(config),
        test_overrides=_resolve_test_augmentation_kwargs(config),
        train_uses_test_policy=getattr(config.augmentation, "train_uses_test_policy", False),
        **_resolve_augmentation_kwargs(config, encoder_preprocessing),
    )


def resolve_augmentation_config(config: DataConfig, encoder_preprocessing: dict | None = None) -> dict:
    """Return the effective augmentation selection and override kwargs for logging."""
    if getattr(config, "dataset", None) == "precomputed_features":
        return {"train_policy": None, "test_policy": None, "kwargs": {}}
    train_policy = config.augmentation.train_policy
    test_policy = config.augmentation.test_policy
    train_uses_test_policy = getattr(config.augmentation, "train_uses_test_policy", False)
    if train_uses_test_policy and test_policy is not None and train_policy is None:
        train_policy = test_policy
    resolved_train_policy, resolved_test_policy = resolve_policy_names(
        config.dataset,
        train_policy=train_policy,
        test_policy=test_policy,
    )
    test_kwargs = _resolve_test_augmentation_kwargs(config)
    return {
        # with train_uses_test_policy the train split runs the test transform
        "train_policy": resolved_test_policy if train_uses_test_policy else resolved_train_policy,
        "test_policy": resolved_test_policy,
        "train_uses_test_policy": train_uses_test_policy,
        "kwargs": _resolve_augmentation_kwargs(config, encoder_preprocessing),
        "train_kwargs": test_kwargs if train_uses_test_policy else _resolve_train_augmentation_kwargs(config),
        "test_kwargs": test_kwargs,
    }


def _build_generic_split_datasets(
    config: DataConfig,
    *,
    dataset_module: str,
    dataset_class: str,
    split_file: str = "splits.json",
    encoder_preprocessing: dict | None = None,
) -> tuple[Dataset, Dataset, Dataset | None]:
    """Split-file datasets; ``dataset_kwargs.split_file`` overrides the default ``split_file``."""
    dataset_cls = _import_attr(dataset_module, dataset_class)
    train_transform, test_transform = _build_transforms(config, encoder_preprocessing)

    common_kwargs = {"split_file": split_file, **config.dataset_kwargs, "fold": config.fold}
    train_dataset = dataset_cls(config.data_root_dir, split="train", transform=train_transform, **common_kwargs)
    val_dataset = dataset_cls(config.data_root_dir, split="val", transform=test_transform, **common_kwargs)

    test_dataset = None
    if "test" in split_names(Path(config.data_root_dir) / common_kwargs["split_file"], config.fold):
        test_dataset = dataset_cls(config.data_root_dir, split="test", transform=test_transform, **common_kwargs)
    return train_dataset, val_dataset, test_dataset


def _build_cifar10_datasets(
    config: DataConfig, encoder_preprocessing: dict | None = None
) -> tuple[Dataset, Dataset, Dataset]:
    check_no_folds(config.fold, "CIFAR-10")
    train_transform, test_transform = _build_transforms(config, encoder_preprocessing)

    train_dataset_kwargs = dict(config.dataset_kwargs)
    train_dataset_kwargs.update(
        {
            "train": True,
            "transform": train_transform,
            "download": True,
        }
    )
    eval_dataset_kwargs = dict(config.dataset_kwargs)
    eval_dataset_kwargs.update(
        {
            "train": False,
            "transform": test_transform,
            "download": True,
        }
    )

    train_dataset = CIFAR10(config.data_root_dir, **train_dataset_kwargs)
    val_dataset = CIFAR10(config.data_root_dir, **eval_dataset_kwargs)

    # CIFAR-10 has no official test split separate from val (the torchvision
    # "test" flag is the fixed 10k held-out set, which serves as both val and
    # test here).  Callers that need a true test set should use a dataset with
    # an explicit splits.json.
    return train_dataset, val_dataset, val_dataset


def _build_cifar100_datasets(
    config: DataConfig, encoder_preprocessing: dict | None = None
) -> tuple[Dataset, Dataset, Dataset]:
    check_no_folds(config.fold, "CIFAR-100")
    train_transform, test_transform = _build_transforms(config, encoder_preprocessing)

    train_dataset_kwargs = dict(config.dataset_kwargs)
    train_dataset_kwargs.update(
        {
            "train": True,
            "transform": train_transform,
            "download": True,
        }
    )
    eval_dataset_kwargs = dict(config.dataset_kwargs)
    eval_dataset_kwargs.update(
        {
            "train": False,
            "transform": test_transform,
            "download": True,
        }
    )

    train_dataset = CIFAR100(config.data_root_dir, **train_dataset_kwargs)
    val_dataset = CIFAR100(config.data_root_dir, **eval_dataset_kwargs)

    # Same as CIFAR-10: val set doubles as the test split.
    return train_dataset, val_dataset, val_dataset


def _build_imagenet_datasets(
    config: DataConfig, encoder_preprocessing: dict | None = None
) -> tuple[Dataset, Dataset, Dataset]:
    check_no_folds(config.fold, "ImageNet")
    train_transform, test_transform = _build_transforms(config, encoder_preprocessing)
    train_dataset_kwargs = dict(config.dataset_kwargs)
    train_dataset_kwargs.update(
        {
            "split": "train",
            "transform": train_transform,
        }
    )
    eval_dataset_kwargs = dict(config.dataset_kwargs)
    eval_dataset_kwargs.update(
        {
            "split": "val",
            "transform": test_transform,
        }
    )
    train_dataset = ImageNet(
        config.data_root_dir,
        **train_dataset_kwargs,
    )
    val_dataset = ImageNet(
        config.data_root_dir,
        **eval_dataset_kwargs,
    )
    # ImageNet's official validation set is used as both val and test.
    return train_dataset, val_dataset, val_dataset


def _build_precomputed_feature_datasets(
    config: DataConfig, encoder_preprocessing: dict | None = None
) -> tuple[Dataset, Dataset, Dataset | None]:
    """Feature files; a ``{fold}`` placeholder in their paths is replaced by ``config.fold``."""
    _ = encoder_preprocessing
    paths = {
        "train": config.train_features_file,
        "val": config.val_features_file,
        "test": config.test_features_file,
    }
    templated = [split for split, path in paths.items() if path is not None and "{fold}" in str(path)]
    if templated:
        if config.fold is None:
            raise ValueError(
                f"The {', '.join(templated)} feature file path(s) contain '{{fold}}'; set data.fold or training.cv_folds."
            )
        paths = {
            split: Path(str(path).replace("{fold}", str(config.fold))) if path is not None else None
            for split, path in paths.items()
        }
    else:
        check_no_folds(config.fold, "precomputed feature files without a '{fold}' placeholder in their paths")
    kwargs = {"preload": config.preload, **config.dataset_kwargs}
    train_dataset = PrecomputedFeaturesDataset(paths["train"], **kwargs)
    val_dataset = PrecomputedFeaturesDataset(paths["val"], **kwargs)
    test_dataset = PrecomputedFeaturesDataset(paths["test"], **kwargs) if paths["test"] is not None else None
    for dataset in (d for d in (train_dataset, val_dataset, test_dataset) if d is not None):
        _coerce_feature_labels(dataset, config)
    if config.standardize_features:
        mean, std = train_dataset.compute_feature_stats()
        for dataset in (d for d in (train_dataset, val_dataset, test_dataset) if d is not None):
            dataset.standardize(mean, std)
    return train_dataset, val_dataset, test_dataset


def _coerce_feature_labels(dataset: PrecomputedFeaturesDataset, config: DataConfig) -> None:
    """Regression targets as float32; class labels stored as integral floats as int64."""
    labels = dataset.labels
    if config.task == "Regression":
        dataset.labels = labels.astype(np.float32)
    elif np.issubdtype(labels.dtype, np.floating):
        if not np.all(np.isfinite(labels)) or not np.array_equal(labels, np.round(labels)):
            raise ValueError(
                f"{dataset.file_path}: labels are non-integer floats, but task={config.task!r}; "
                "use task='Regression' for continuous targets."
            )
        dataset.labels = labels.astype(np.int64)


def _build_generic_image_datasets(
    config: DataConfig, encoder_preprocessing: dict | None = None
) -> tuple[Dataset, Dataset, Dataset | None]:
    train_transform, test_transform = _build_transforms(config, encoder_preprocessing)

    common_kwargs = dict(config.dataset_kwargs)
    common_kwargs.update(
        {
            "images_dir": config.images_dir,
            "split_source": config.split_source,
            "label_source": config.label_source,
            "split_file": config.split_file,
            "labels_file": config.labels_file,
            "path_column": config.path_column,
            "label_column": config.label_column,
            "train_split_name": config.train_split_name,
            "val_split_name": config.val_split_name,
            "test_split_name": config.test_split_name,
            "allowed_exts": config.allowed_exts,
            "class_names": config.class_names,
            "task": config.task,
            "strict": config.strict,
            "fold": config.fold,
            "channels": config.channels,
            "intensity": config.intensity,
        }
    )

    train_dataset = GenericImageDataset(
        config.data_root_dir,
        split="train",
        transform=train_transform,
        **common_kwargs,
    )
    val_dataset = GenericImageDataset(
        config.data_root_dir,
        split="val",
        transform=test_transform,
        **common_kwargs,
    )

    if config.split_source == "subdirs":
        has_test = (Path(config.data_root_dir) / config.images_dir / config.test_split_name).exists()
    else:
        has_test = config.test_split_name in split_names(Path(config.data_root_dir) / config.split_file, config.fold)
    test_dataset = None
    if has_test:
        test_dataset = GenericImageDataset(
            config.data_root_dir,
            split="test",
            transform=test_transform,
            **common_kwargs,
        )
    return train_dataset, val_dataset, test_dataset


def _build_generic_3d_datasets(
    config: DataConfig, encoder_preprocessing: dict | None = None
) -> tuple[Dataset, Dataset, Dataset | None]:
    train_transform, test_transform = _build_transforms(config, encoder_preprocessing)

    common_kwargs = dict(config.dataset_kwargs)
    common_kwargs.update({"fold": config.fold, "subtask": config.subtask})

    train_dataset = Generic3DDataset(config.data_root_dir, split="train", transform=train_transform, **common_kwargs)
    val_dataset = Generic3DDataset(config.data_root_dir, split="val", transform=test_transform, **common_kwargs)

    test_dataset = None
    split_file = common_kwargs.get("split_file", "splits.json")
    if "test" in split_names(Path(config.data_root_dir) / split_file, config.fold):
        test_dataset = Generic3DDataset(config.data_root_dir, split="test", transform=test_transform, **common_kwargs)

    return train_dataset, val_dataset, test_dataset


_DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "cifar10": DatasetSpec(build_datasets=_build_cifar10_datasets),
    "cifar100": DatasetSpec(build_datasets=_build_cifar100_datasets),
    "imagenet": DatasetSpec(build_datasets=_build_imagenet_datasets),
    "generic_image_dataset": DatasetSpec(build_datasets=_build_generic_image_datasets),
    "generic_3d_dataset": DatasetSpec(build_datasets=_build_generic_3d_datasets),
    "precomputed_features": DatasetSpec(build_datasets=_build_precomputed_feature_datasets),
    "pcam": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.pcam",
            dataset_class="PCamData",
            encoder_preprocessing=enc,
        )
    ),
    "rxrx1": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.rxrx1",
            dataset_class="RxRx1Data",
            encoder_preprocessing=enc,
        )
    ),
    "neudet": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.neudet",
            dataset_class="NEUDETData",
            encoder_preprocessing=enc,
        )
    ),
    "zooscannet": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.zooscannet",
            dataset_class="ZooScanNetData",
            encoder_preprocessing=enc,
        )
    ),
    "aid": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.aid",
            dataset_class="AIDData",
            encoder_preprocessing=enc,
        )
    ),
    "chestxray14": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.chestxray14",
            dataset_class="ChestXray14Data",
            encoder_preprocessing=enc,
        )
    ),
    "resisc45": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.resisc45",
            dataset_class="RESISC45Data",
            encoder_preprocessing=enc,
        )
    ),
    "flowers102": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.flowers102",
            dataset_class="Flowers102Data",
            encoder_preprocessing=enc,
        )
    ),
    "fgvc_aircraft": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.fgvc_aircraft",
            dataset_class="FGVCAircraftData",
            encoder_preprocessing=enc,
        )
    ),
    "diabetic_retina": DatasetSpec(
        build_datasets=lambda cfg, enc=None: _build_generic_split_datasets(
            cfg,
            dataset_module="glovita.datasets.diabetic_retina",
            dataset_class="EyePACSData",
            encoder_preprocessing=enc,
        )
    ),
}


def _extract_targets(dataset) -> np.ndarray:
    if isinstance(dataset, Subset):
        parent_targets = _extract_targets(dataset.dataset)
        return np.asarray(parent_targets)[np.asarray(dataset.indices)]
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets)
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels)
    raise AttributeError(
        f"{dataset.__class__.__name__} does not expose .targets or .labels for stratified sampling."
    )


def _unwrap_dataset(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


def _bag_collate_fn(batch):
    features, labels = zip(*batch, strict=True)
    # class indices, multi-hot rows or float targets: stacked as they come
    labels = torch.stack([torch.as_tensor(label) for label in labels])

    if not features:
        raise ValueError("Cannot collate an empty batch of MIL bags.")

    if features[0].ndim != 2:
        raise ValueError(
            f"MIL bag collation expects each sample to be a 2D [N, D] tensor, got {tuple(features[0].shape)}."
        )

    max_instances = max(int(feature.shape[0]) for feature in features)
    feature_dim = int(features[0].shape[1])
    padded = features[0].new_zeros((len(features), max_instances, feature_dim))
    mask = torch.zeros((len(features), max_instances), dtype=torch.bool)
    for idx, bag in enumerate(features):
        bag_len = int(bag.shape[0])
        padded[idx, :bag_len] = bag
        mask[idx, :bag_len] = True

    return {"features": padded, "mask": mask}, labels


def _resolve_collate_fn(dataset):
    base_dataset = _unwrap_dataset(dataset)
    if getattr(base_dataset, "is_bag_dataset", False):
        return _bag_collate_fn
    return None


def _stratification_problem(dataset, count: int) -> str | None:
    """Why ``count`` samples cannot be drawn stratified by class, or None when they can."""
    try:
        targets = _extract_targets(dataset)
    except AttributeError:
        return "the dataset exposes no labels"
    if targets.ndim != 1 or not np.issubdtype(targets.dtype, np.integer):
        return "the labels are not single class indices (regression or multilabel)"
    _, counts = np.unique(targets, return_counts=True)
    if counts.min() < 2:
        return "a class has fewer than 2 samples"
    if count < len(counts) or len(targets) - count < len(counts):
        return f"{count} of {len(targets)} samples cannot represent all {len(counts)} classes"
    return None


def _maybe_apply_fraction(dataset, fraction: float | None, stratified: bool):
    """Keep ``floor(len * fraction)`` (at least one) training samples, stratified by class when possible.

    Stratification needs single integer class labels with at least two samples per class
    and enough samples for every class; otherwise the subset is drawn at random with a warning.
    """
    if fraction is None or fraction >= 1.0:
        return dataset
    total = len(dataset)
    count = max(1, int(total * fraction))
    if count >= total:
        return dataset

    indices = None
    if stratified:
        problem = _stratification_problem(dataset, count)
        if problem is None:
            targets = _extract_targets(dataset)
            splitter = StratifiedShuffleSplit(n_splits=1, train_size=count, random_state=42)
            indices, _ = next(splitter.split(np.zeros(len(targets)), targets))
        else:
            warnings.warn(
                f"data_fraction={fraction}: cannot subsample stratified ({problem}); drawing {count} samples at random.",
                stacklevel=2,
            )
    if indices is None:
        rng = np.random.default_rng(seed=42)
        indices = rng.choice(total, count, replace=False)
    return Subset(dataset, np.sort(indices))


def _class_balanced_weights(dataset) -> torch.Tensor:
    """Per-sample weights that draw every class equally often (``sampler="class_balanced"``).

    Multiclass and single-logit binary: 1 / frequency of the sample's class.
    Multilabel (multi-hot): 1 / frequency of the sample's rarest positive label; samples
    without any positive label form one more group weighted by 1 / their count.
    Regression targets have no classes and are rejected.
    """
    try:
        targets = _extract_targets(dataset)
    except AttributeError as e:
        raise ValueError(f"sampler='class_balanced' needs dataset labels: {e}") from None
    if targets.ndim == 1:
        if not np.issubdtype(targets.dtype, np.integer):
            raise ValueError(
                "sampler='class_balanced' needs integer class labels; regression targets have no classes to balance."
            )
        _, inverse, counts = np.unique(targets, return_inverse=True, return_counts=True)
        weights = 1.0 / counts[inverse]
    elif targets.ndim == 2:
        positives = targets.astype(bool)
        label_counts = positives.sum(0)
        inverse_freq = np.where(label_counts > 0, 1.0 / np.maximum(label_counts, 1), 0.0)
        weights = (positives * inverse_freq).max(1)
        no_positive = ~positives.any(1)
        if no_positive.any():
            weights[no_positive] = 1.0 / no_positive.sum()
    else:
        raise ValueError(f"sampler='class_balanced' cannot use labels of shape {targets.shape}.")
    return torch.as_tensor(weights, dtype=torch.double)


def _validate_labels(config: DataConfig, datasets: dict[str, Dataset | None]) -> None:
    """Fail early when the labels do not fit ``config.num_classes`` (instead of a CUDA assert or silent misuse)."""
    num_classes = getattr(config, "num_classes", None)
    if getattr(config, "task", "Classification") != "Classification" or num_classes is None:
        return
    multilabel = getattr(config, "subtask", None) == "multilabel"
    for name, dataset in datasets.items():
        if dataset is None:
            continue
        try:
            labels = _extract_targets(dataset)
        except AttributeError:
            continue
        if labels.size == 0:
            continue
        where = f"{config.dataset} {name} labels"
        if multilabel:
            if labels.ndim != 2 or labels.shape[1] != num_classes:
                raise ValueError(
                    f"{where} have shape {labels.shape}; multilabel needs multi-hot rows of num_classes={num_classes}."
                )
            if not np.isin(labels, (0, 1)).all():
                raise ValueError(f"{where} must be multi-hot (0/1 only).")
            continue
        if labels.ndim != 1:
            raise ValueError(f"{where} have shape {labels.shape}; multiclass needs one class index per sample.")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"{where} are not integer class indices (dtype {labels.dtype}).")
        upper = max(num_classes, 2)  # num_classes=1: single-logit binary with labels 0/1
        low, high = int(labels.min()), int(labels.max())
        if low < 0 or high >= upper:
            raise ValueError(
                f"{where} range over [{low}, {high}], which does not fit num_classes={num_classes} "
                f"(valid: 0..{upper - 1}). Set data.num_classes to match the dataset (or fix its labels)."
            )
    class_to_idx = getattr(_unwrap_dataset(datasets.get("train")), "class_to_idx", None)
    if class_to_idx and len(class_to_idx) > max(num_classes, 2):
        raise ValueError(
            f"{config.dataset} has {len(class_to_idx)} classes ({sorted(class_to_idx)[:10]}...), "
            f"but num_classes={num_classes}. Set data.num_classes={len(class_to_idx)}."
        )


def _build_common_loader_kwargs(dataloading: DataloadingConfig, train: bool = False) -> dict:
    """Translate `DataloadingConfig` into `torch.utils.data.DataLoader` kwargs.

    Training loaders get an `EpochBatchSeeder` (worker randomness per epoch and batch, so resumed runs continue
    exactly also with persistent workers); evaluation loaders the plain per-worker seeding.
    """
    kwargs = {
        "num_workers": dataloading.num_workers,
        "pin_memory": dataloading.pin_memory,
        "timeout": dataloading.timeout,
    }
    if dataloading.use_worker_init_fn:
        kwargs["worker_init_fn"] = EpochBatchSeeder() if train and dataloading.num_workers > 0 else seed_worker
    if dataloading.num_workers > 0:
        kwargs["persistent_workers"] = dataloading.effective_persistent_workers
        if dataloading.effective_prefetch_factor is not None:
            kwargs["prefetch_factor"] = dataloading.effective_prefetch_factor
    return kwargs


def _build_train_loader(dataloading: DataloadingConfig, dataset) -> DataLoader:
    collate_fn = _resolve_collate_fn(dataset)
    sampler = None
    if dataloading.sampler == "class_balanced":
        weights = _class_balanced_weights(dataset)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return DataLoader(
        dataset,
        batch_size=dataloading.batch_size,
        shuffle=dataloading.shuffle_train if sampler is None else False,
        sampler=sampler,
        drop_last=dataloading.drop_last_train,
        collate_fn=collate_fn,
        **_build_common_loader_kwargs(dataloading, train=True),
    )


def _build_eval_loader(dataloading: DataloadingConfig, dataset) -> DataLoader:
    collate_fn = _resolve_collate_fn(dataset)
    return DataLoader(
        dataset,
        batch_size=dataloading.effective_eval_batch_size,
        shuffle=dataloading.shuffle_eval,
        drop_last=dataloading.drop_last_eval,
        collate_fn=collate_fn,
        **_build_common_loader_kwargs(dataloading),
    )


def build_dataloaders(
    config: DataConfig,
    dataloading: DataloadingConfig,
    encoder_preprocessing: dict | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    """Return ``(train_loader, val_loader, test_loader)`` for the given config.

    ``test_loader`` is None when the dataset has no test split.

    Runtime flow:
    1. resolve dataset-specific train/test transforms
    2. build plain torch `Dataset` objects (for ``config.fold``)
    3. check the labels against ``config.num_classes``
    4. optionally subsample the training set
    5. wrap datasets with train/eval `DataLoader`s using `DataloadingConfig`
       (``dataloading.sampler`` picks shuffling or class-balanced sampling)
    """
    dataset_name = getattr(config, "dataset", None)
    if dataset_name not in _DATASET_REGISTRY:
        raise ValueError(f"No dataset registry entry for dataset={dataset_name!r}")

    train_dataset, val_dataset, test_dataset = _DATASET_REGISTRY[dataset_name].build_datasets(
        config, encoder_preprocessing
    )
    _validate_labels(config, {"train": train_dataset, "val": val_dataset, "test": test_dataset})
    train_dataset = _maybe_apply_fraction(train_dataset, config.data_fraction, config.stratified)

    train_loader = _build_train_loader(dataloading, train_dataset)
    val_loader = _build_eval_loader(dataloading, val_dataset)
    test_loader = _build_eval_loader(dataloading, test_dataset) if test_dataset is not None else None
    return train_loader, val_loader, test_loader
