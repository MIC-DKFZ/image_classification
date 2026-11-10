from __future__ import annotations

import json
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, Field, JsonValue
from tyro.constructors import PrimitiveConstructorSpec


def _json_object_from_cli(args: list[str]) -> dict:
    value = json.loads(args[0])
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object, got {args[0]!r}")
    return value


# Policy kwargs are passed on the CLI as one JSON object, e.g.
# --data.augmentation.train_kwargs '{"mirror_axes": [0, 1]}'
_JSON_OBJECT_CLI = PrimitiveConstructorSpec(
    nargs=1,
    metavar="JSON",
    instance_from_str=_json_object_from_cli,
    is_instance=lambda value: isinstance(value, dict),
    str_from_instance=lambda value: [json.dumps(value)],
)
PolicyKwargs: TypeAlias = Annotated[dict[str, JsonValue], _JSON_OBJECT_CLI]


# Shared defaults
SharedTrainPolicy: TypeAlias = Literal[
    "default_2d_1",
    "default_2d_2",
    "default_2d_3",
    "default_2d_4",
    "default_2d_5",
    "default_2d_randaugment",
    "default_3d_1",
    "default_3d_2",
    "default_3d_3",
    "default_3d_4",
    "default_nnunet",
    "default_nnunet_DA5",
    "default_nnfoundation",
]
SharedTestPolicy: TypeAlias = Literal["shared_default_2d", "shared_default_3d", "default_nnfoundation"]

# Dataset-specific train policies currently exposed in the repo.
DatasetTrainPolicy: TypeAlias = Literal[
    "dataset_specific",
    "baseline",
    "baseline_cutout",
    "autoaugment",
    "randaugment",
    "albumentations",
    "dino",
    "timm_randaugment",
    "randaugment_448",
    "randaugment_224",
    "aid_large_crop",
    "native",
]
DatasetTestPolicy: TypeAlias = Literal[
    "default",
    "dino",
    "default_448",
    "default_224",
    "native",
]

TrainPolicyName: TypeAlias = SharedTrainPolicy | DatasetTrainPolicy
TestPolicyName: TypeAlias = SharedTestPolicy | DatasetTestPolicy


class AugmentationConfig(BaseModel):
    """User-facing augmentation settings.

    Train/test policy names are chosen from the policy sets implemented under
    `augmentation/policies`. Dataset configs provide sensible defaults so users
    can inspect the current defaults in `glovita.configs.data` and override only
    what they care about here.

    Runtime behavior:
    - `train_policy` and `test_policy` default per dataset in `DataConfig`.
    - kwargs resolve from (lowest priority first) the policy builder's defaults,
      the train policy's own defaults, encoder preprocessing defaults
      (`image_size`, `resize_size`, `mean`, `std`, 3D `patch_size`) and the
      explicit values set here, which always win.
    - sizes stay consistent: an explicit `image_size` without `resize_size`
      derives `resize_size = round(image_size / 0.875)`; inconsistent sizes and
      train/test policies that disagree on output size or normalization raise.
    - `train_kwargs` / `test_kwargs` keys the selected policy does not accept
      raise; shared values no selected policy uses (e.g. `mean`/`std` with 3D
      policies) produce a warning.
    """

    train_policy: TrainPolicyName | None = Field(default=None, description="Train-time augmentation policy name.")
    test_policy: TestPolicyName | None = Field(default=None, description="Validation/test-time augmentation policy name.")
    image_size: int | None = Field(default=None, ge=1, description="Target crop or image size used by the policy.")
    resize_size: int | None = Field(default=None, ge=1, description="Pre-crop resize size used by deterministic eval transforms.")
    crop_size: int | None = Field(default=None, ge=1, description="Explicit crop size for policies that separate resize and crop.")
    cutout_size: int | None = Field(default=None, ge=1, description="Cutout mask size for policies that support cutout.")
    patch_size: tuple[int, ...] | None = Field(default=None, description="3D crop/patch shape for 3D policies (set manually or derived from a 3D encoder's input shape).")
    mean: tuple[float, ...] | None = Field(default=None, description="Normalization mean. Leave unset to use dataset or encoder defaults.")
    std: tuple[float, ...] | None = Field(default=None, description="Normalization std. Leave unset to use dataset or encoder defaults.")
    train_uses_test_policy: bool = Field(default=False, description="Give the train split the resolved test transform (same policy and kwargs), e.g. for feature extraction.")
    # Escape hatches for policy-specific parameters that should override the
    # shared defaults separately for train and eval builders.
    train_kwargs: PolicyKwargs = Field(default_factory=dict, description="Policy-specific train kwargs as a JSON object (e.g. '{\"mirror_axes\": [0, 1]}'). Keys the train policy does not accept raise.")
    test_kwargs: PolicyKwargs = Field(default_factory=dict, description="Policy-specific eval kwargs as a JSON object. Keys the test policy does not accept raise.")
