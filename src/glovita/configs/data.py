from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field, JsonValue, model_validator

from glovita.configs.augmentation import AugmentationConfig


class BaseDataConfig(BaseModel):
    """Shared data-loading parameters for all datasets."""

    data_root_dir: Path = Field(description="Dataset root directory.")
    # Subsample training data to this fraction (None = use full dataset).
    data_fraction: Optional[float] = Field(default=None, gt=0.0, le=1.0, description="Optional fraction of the training set to keep.")
    # Cross-validation fold identifier (e.g. "0", "1"). None = the split file's only fold.
    fold: Optional[str] = Field(
        default=None,
        description=(
            "Cross-validation fold: index into a split file with a list of per-fold splits, or key of one with a "
            "dict of folds. None works only when the split file has a single fold; datasets without folds accept "
            "only None or '0'. Precomputed feature paths may contain '{fold}'."
        ),
    )
    # Stratify the data-fraction subsample by class label when subsampling.
    stratified: bool = Field(default=True, description="Stratify the data_fraction subsample by label when possible.")
    # User-facing augmentation defaults and overrides. Dataset-specific defaults
    # are defined on the concrete dataset config classes below.
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig, description="Augmentation defaults and explicit overrides for this dataset.")
    # Escape hatch for dataset-constructor-specific arguments that are not
    # worth promoting into the shared schema yet.
    dataset_kwargs: dict[str, JsonValue] = Field(default_factory=dict, description="Dataset-constructor-specific kwargs not covered by the shared schema.")


# ---------------------------------------------------------------------------
# Dataset-specific configs
# Each exposes the fixed metadata (num_classes, task, subtask) that the
# training loop needs, without requiring a separate TaskConfig.
# ---------------------------------------------------------------------------

class Cifar10Config(BaseDataConfig):
    """CIFAR-10. There is no separate test set: the official 10k test images are used as val and as test."""

    dataset: Literal["cifar10"] = "cifar10"
    num_classes: int = 10
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="randaugment",
            test_policy="default",
        )
    )


class Cifar100Config(BaseDataConfig):
    """CIFAR-100. There is no separate test set: the official 10k test images are used as val and as test."""

    dataset: Literal["cifar100"] = "cifar100"
    num_classes: int = 100
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="randaugment",
            test_policy="default",
        )
    )


class ImagenetConfig(BaseDataConfig):
    """ImageNet-1k. The official validation set is used as val and as test (the test labels are not public)."""

    dataset: Literal["imagenet"] = "imagenet"
    num_classes: int = 1000
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="randaugment_448",
            test_policy="default_448",
        )
    )


class PCamConfig(BaseDataConfig):
    dataset: Literal["pcam"] = "pcam"
    num_classes: int = 2
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="dataset_specific",
            test_policy="shared_default_2d",
        )
    )


class RxRx1Config(BaseDataConfig):
    dataset: Literal["rxrx1"] = "rxrx1"
    num_classes: int = 1139
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="dataset_specific",
            test_policy="shared_default_2d",
        )
    )


class NeuDetConfig(BaseDataConfig):
    dataset: Literal["neudet"] = "neudet"
    num_classes: int = 6
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="dataset_specific",
            test_policy="shared_default_2d",
        )
    )


class ZooScanNetConfig(BaseDataConfig):
    """ZooScanNet. The class count depends on the split helper's filtering: set num_classes to len(class_map.json)."""

    dataset: Literal["zooscannet"] = "zooscannet"
    num_classes: int = 20
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="dataset_specific",
            test_policy="shared_default_2d",
        )
    )


class AIDConfig(BaseDataConfig):
    dataset: Literal["aid"] = "aid"
    num_classes: int = 30
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="aid_large_crop",
            test_policy="default",
        )
    )


class ChestXRay14Config(BaseDataConfig):
    """ChestXray14 as 14-finding multilabel classification ("No Finding" = all zeros)."""

    dataset: Literal["chestxray14"] = "chestxray14"
    num_classes: int = 14
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multilabel"] = "multilabel"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="dataset_specific",
            test_policy="shared_default_2d",
        )
    )


class RESISC45Config(BaseDataConfig):
    dataset: Literal["resisc45"] = "resisc45"
    num_classes: int = 45
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="dataset_specific",
            test_policy="shared_default_2d",
        )
    )


class Flowers102Config(BaseDataConfig):
    dataset: Literal["flowers102"] = "flowers102"
    num_classes: int = 102
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="dataset_specific",
            test_policy="shared_default_2d",
        )
    )


class FGVCAircraftConfig(BaseDataConfig):
    dataset: Literal["fgvc_aircraft"] = "fgvc_aircraft"
    num_classes: int = 100
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="dataset_specific",
            test_policy="shared_default_2d",
        )
    )


class DiabeticRetinaConfig(BaseDataConfig):
    dataset: Literal["diabetic_retina"] = "diabetic_retina"
    num_classes: int = 5
    task: Literal["Classification"] = "Classification"
    subtask: Literal["multiclass"] = "multiclass"
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="dataset_specific",
            test_policy="shared_default_2d",
        )
    )


class GenericImageDatasetConfig(BaseDataConfig):
    """Reusable image-folder / split-file dataset for standard scalar-label image tasks."""

    dataset: Literal["generic_image_dataset"] = "generic_image_dataset"
    num_classes: int = Field(description="Number of classes for classification, or 1 for scalar regression.")
    task: Literal["Classification", "Regression"] = Field(default="Classification", description="Whether the generic dataset is used for classification or regression.")
    subtask: Literal["multiclass", "regression"] = Field(default="multiclass", description="Multiclass classification or scalar regression mode.")
    images_dir: str = Field(default="images", description="Directory under data_root_dir that contains the image files.")
    split_source: Literal["splits_json", "subdirs"] = Field(default="splits_json", description="Whether splits are defined by a JSON file or by train/val/test subdirectories.")
    label_source: Literal["folder", "json", "csv"] = Field(default="json", description="Where labels come from: class folders, a JSON mapping, or a CSV table.")
    split_file: str = Field(default="splits.json", description="Split-file name relative to data_root_dir when split_source='splits_json'.")
    labels_file: str = Field(default="labels.json", description="Label-file name relative to data_root_dir when using JSON or CSV labels.")
    path_column: str = Field(default="path", description="CSV column containing image-relative paths when label_source='csv'.")
    label_column: str = Field(default="label", description="CSV column containing labels when label_source='csv'.")
    train_split_name: str = Field(default="train", description="Split name used for the training set.")
    val_split_name: str = Field(default="val", description="Split name used for the validation set.")
    test_split_name: str = Field(default="test", description="Split name used for the test set.")
    allowed_exts: tuple[str, ...] = Field(default=(".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"), description="File extensions considered valid image files.")
    class_names: list[str] | None = Field(default=None, description="Optional explicit class-name ordering (folder names, or class names used as labels in JSON/CSV).")
    strict: bool = Field(default=True, description="Fail on missing files or malformed metadata instead of silently skipping bad entries.")
    channels: Literal["rgb", "native"] = Field(
        default="rgb",
        description=(
            "'rgb': images become 8-bit RGB (greyscale repeated, higher bit depths rescaled without clipping, more than "
            "3 channels is an error). 'native': float32 (H, W, C) arrays with the stored channels; the augmentation "
            "policy must accept arrays with that many channels."
        ),
    )
    intensity: Literal["dtype", "minmax", "raw"] = Field(
        default="dtype",
        description=(
            "Pixel value mapping: 'dtype' scales integer images from their dtype range to [0, 255] (floats unchanged), "
            "'minmax' scales each image to [0, 255], 'raw' keeps the stored values (needs channels='native')."
        ),
    )
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="default_2d_2",
            test_policy="shared_default_2d",
        )
    )

    @model_validator(mode="after")
    def _validate_task_settings(self):
        if self.task == "Regression":
            if self.subtask != "regression":
                raise ValueError("generic_image_dataset uses subtask='regression' for Regression tasks.")
            if self.num_classes != 1:
                raise ValueError("generic_image_dataset expects num_classes=1 for scalar regression targets.")
        elif self.subtask != "multiclass":
            raise ValueError("generic_image_dataset currently supports only subtask='multiclass' for Classification.")
        if self.intensity == "raw" and self.channels != "native":
            raise ValueError("intensity='raw' keeps values outside [0, 255] and needs channels='native'.")
        return self


class Generic3dDatasetConfig(BaseDataConfig):
    """Reusable blosc2 (.b2nd) volume dataset described by a dataset.json in data_root_dir."""

    dataset: Literal["generic_3d_dataset"] = "generic_3d_dataset"
    num_classes: Optional[int] = Field(default=None, ge=1, description="Number of classes. Read from dataset.json when unset.")
    task: Literal["Classification"] = "Classification"
    subtask: Optional[Literal["multiclass", "multilabel"]] = Field(default=None, description="Multiclass or multilabel classification. Read from dataset.json when unset.")
    augmentation: AugmentationConfig = Field(
        default_factory=lambda: AugmentationConfig(
            train_policy="default_nnfoundation",
            test_policy="default_nnfoundation",
        )
    )

    @model_validator(mode="before")
    @classmethod
    def _fill_from_dataset_json(cls, data):
        if not isinstance(data, dict) or data.get("data_root_dir") is None:
            return data
        missing = [key for key in ("num_classes", "subtask") if data.get(key) is None]
        if not missing:
            return data
        dataset_json_path = Path(data["data_root_dir"]) / "dataset.json"
        if not dataset_json_path.exists():
            raise ValueError(f"{dataset_json_path} not found; set {', '.join(missing)} explicitly or add a dataset.json.")
        dataset_json = json.loads(dataset_json_path.read_text())
        data = dict(data)
        for key in missing:
            data[key] = dataset_json[key]
        return data


class PrecomputedFeaturesConfig(BaseDataConfig):
    """Dataset config for training directly from extracted HDF5 feature files."""

    dataset: Literal["precomputed_features"] = "precomputed_features"
    num_classes: int = Field(description="Number of target classes (multilabel: labels per sample; regression: number of targets, usually 1).")
    task: Literal["Classification", "Regression"] = Field(default="Classification", description="Classification, or regression on float labels.")
    subtask: Literal["multiclass", "multilabel", "regression"] = Field(
        default="multiclass",
        description="multiclass: labels (N,) class indices; multilabel: labels (N, num_classes) multi-hot; regression: float labels.",
    )
    train_features_file: Path = Field(description="HDF5 file containing training features and labels. May contain '{fold}', replaced by data.fold.")
    val_features_file: Path = Field(description="HDF5 file containing validation features and labels. May contain '{fold}'.")
    test_features_file: Path | None = Field(default=None, description="Optional HDF5 file containing test features and labels (no test loader without it). May contain '{fold}'.")
    preload: bool = Field(default=False, description="Load each feature file into memory once instead of reading it from disk for every sample.")
    standardize_features: bool = Field(
        default=False,
        description="Standardize every feature channel with the mean and std over all training instances (also applied to val and test).",
    )

    @model_validator(mode="after")
    def _validate_task_settings(self):
        if (self.task == "Regression") != (self.subtask == "regression"):
            raise ValueError("precomputed_features uses subtask='regression' exactly when task='Regression'.")
        return self


# ---------------------------------------------------------------------------
# Discriminated union over all datasets
# ---------------------------------------------------------------------------

DataConfig = Annotated[
    Union[
        Cifar10Config,
        Cifar100Config,
        ImagenetConfig,
        PCamConfig,
        RxRx1Config,
        NeuDetConfig,
        ZooScanNetConfig,
        AIDConfig,
        ChestXRay14Config,
        RESISC45Config,
        Flowers102Config,
        FGVCAircraftConfig,
        DiabeticRetinaConfig,
        GenericImageDatasetConfig,
        Generic3dDatasetConfig,
        PrecomputedFeaturesConfig,
    ],
    Field(discriminator="dataset"),
]
