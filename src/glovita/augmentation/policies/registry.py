"""Augmentation registry.

User-facing selection happens through `glovita.configs.data`.
Policy metadata lives next to the actual augmentation implementation:

- shared 2D policies in `glovita.augmentation.policies.two_dim.defaults`
- shared 3D policies in `glovita.augmentation.policies.three_dim.defaults`
- dataset-specific custom policies in
  `glovita.augmentation.policies.dataset_specific.<dataset>`

Kwargs given to a builder are resolved from four layers, lowest priority first:

1. the builder's own signature defaults
2. the train policy's `TrainPolicySpec.default_kwargs` (size and normalization
   keys of the train policy also reach the test builder, so a train policy that
   implies e.g. a 224 px output gets a matching test transform)
3. encoder-derived preprocessing defaults (values tagged by
   `glovita.augmentation.policies.metadata.mark_encoder_default`)
4. explicit values (`data.augmentation.*`, `train_kwargs`, `test_kwargs`)

Size keys stay consistent across layers: an explicit `image_size` without an
explicit `resize_size` gets `resize_size = round(image_size / 0.875)`, and for
policies with their own resize/crop pair (`crop_size`, e.g. AID) an encoder
`resize_size` is ignored because it describes the encoder's crop ratio, not the
policy's. Inconsistent sizes raise a `ValueError` at build time.
"""
from __future__ import annotations

import inspect
import math
import warnings
from importlib import import_module

from glovita.augmentation.policies.metadata import (
    TrainPolicySpec,
    TransformBuilder,
    is_encoder_default,
    plain_value,
)
from glovita.augmentation.policies.three_dim import defaults as defaults_3d
from glovita.augmentation.policies.two_dim import defaults as defaults_2d


_SHARED_TRAIN_POLICIES_BY_DIM: dict[int, dict[str, TrainPolicySpec]] = {
    2: defaults_2d.TRAIN_POLICIES,
    3: defaults_3d.TRAIN_POLICIES,
}

_SHARED_TEST_POLICIES_BY_DIM: dict[int, dict[str, TransformBuilder]] = {
    2: defaults_2d.TEST_POLICIES,
    3: defaults_3d.TEST_POLICIES,
}

# Maps dataset names to their policy module names when the module name differs
# from the dataset name.  All other datasets (pcam, rxrx1, imagenet, …) use
# a module named exactly after the dataset, so they need no entry here.
_DATASET_POLICY_MODULES: dict[str, str] = {
    "cifar10": "cifar",   # cifar10 and cifar100 share a single 'cifar' module
    "cifar100": "cifar",
}

# Center-crop fraction used to derive a resize size from an explicit image size
# (the ImageNet convention: 224 / 256).
DEFAULT_CROP_FRACTION = 0.875

# Keys of a train policy's default kwargs that also define the test transform's
# output, so train and test stay consistent when only the train policy changes.
_SHARED_OUTPUT_KEYS = ("image_size", "resize_size", "crop_size", "mean", "std")

# Layer priorities (higher wins).
_SIGNATURE, _POLICY, _ENCODER, _EXPLICIT = 0, 1, 2, 3


def _accepted_params(builder: TransformBuilder) -> set[str] | None:
    """Keyword names a builder accepts, or None when it takes **kwargs."""
    signature = inspect.signature(builder)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return None
    return set(signature.parameters)


def _signature_defaults(builder: TransformBuilder) -> dict:
    return {
        name: param.default
        for name, param in inspect.signature(builder).parameters.items()
        if param.default is not inspect.Parameter.empty
    }


def _filter_kwargs(builder: TransformBuilder, kwargs: dict) -> dict:
    accepted = _accepted_params(builder)
    if accepted is None:
        return kwargs
    return {key: value for key, value in kwargs.items() if key in accepted}


def _compact_overrides(overrides: dict) -> dict:
    return {key: value for key, value in overrides.items() if value is not None}


def _load_dataset_policy_module(dataset: str):
    module_name = _DATASET_POLICY_MODULES.get(dataset, dataset)
    try:
        return import_module(f"glovita.augmentation.policies.dataset_specific.{module_name}")
    except ImportError as exc:
        raise ValueError(f"No augmentation policy module for dataset={dataset!r}") from exc


def _shared_train_policies(spatial_dim: int) -> dict[str, TrainPolicySpec]:
    try:
        return _SHARED_TRAIN_POLICIES_BY_DIM[spatial_dim]
    except KeyError as exc:
        raise ValueError(f"Unsupported augmentation spatial_dim={spatial_dim!r}") from exc


def _shared_test_policies(spatial_dim: int) -> dict[str, TransformBuilder]:
    try:
        return _SHARED_TEST_POLICIES_BY_DIM[spatial_dim]
    except KeyError as exc:
        raise ValueError(f"Unsupported augmentation spatial_dim={spatial_dim!r}") from exc


def list_available_policies(dataset: str) -> dict[str, list[str]]:
    """List train/test policy names available for one dataset."""
    module = _load_dataset_policy_module(dataset)
    spatial_dim = int(getattr(module, "SPATIAL_DIM"))
    train_policies = {
        **_shared_train_policies(spatial_dim),
        **getattr(module, "TRAIN_POLICIES", {}),
    }
    test_policies = {
        **_shared_test_policies(spatial_dim),
        **getattr(module, "TEST_POLICIES", {}),
    }
    return {
        "train": sorted(train_policies),
        "test": sorted(test_policies),
    }


def resolve_policy_names(
    dataset: str,
    train_policy: str | None = None,
    test_policy: str | None = None,
) -> tuple[str, str]:
    """Return effective train/test policy names.

    Dataset defaults now live in `glovita.configs.data`; the registry only checks
    and resolves policy availability.
    """
    if train_policy is None or test_policy is None:
        raise ValueError(
            f"Dataset {dataset!r} is missing explicit augmentation defaults. "
            "Set them in the dataset config under glovita.configs.data or override them via CLI."
        )
    return train_policy, test_policy


def _resolve_train_spec(dataset: str, policy_name: str) -> TrainPolicySpec:
    module = _load_dataset_policy_module(dataset)
    spatial_dim = int(getattr(module, "SPATIAL_DIM"))
    train_policies = {
        **_shared_train_policies(spatial_dim),
        **getattr(module, "TRAIN_POLICIES", {}),
    }
    if policy_name in train_policies:
        return train_policies[policy_name]
    raise ValueError(
        f"Unknown train augmentation policy {policy_name!r} for dataset={dataset!r}. "
        f"Known train policies: {sorted(train_policies)}."
    )


def _resolve_test_builder(dataset: str, policy_name: str) -> TransformBuilder:
    module = _load_dataset_policy_module(dataset)
    spatial_dim = int(getattr(module, "SPATIAL_DIM"))
    test_policies = {
        **_shared_test_policies(spatial_dim),
        **getattr(module, "TEST_POLICIES", {}),
    }
    if policy_name in test_policies:
        return test_policies[policy_name]
    raise ValueError(
        f"Unknown test augmentation policy {policy_name!r} for dataset={dataset!r}. "
        f"Known test policies: {sorted(test_policies)}."
    )


def _resolve_builder_kwargs(
    builder: TransformBuilder,
    *,
    policy_name: str,
    policy_defaults: dict,
    common: dict,
    overrides: dict,
    overrides_label: str,
) -> dict:
    """Resolve the kwargs for one builder from all layers (see module docstring)."""
    accepted = _accepted_params(builder)

    def takes(key: str) -> bool:
        return accepted is None or key in accepted

    unknown = sorted(key for key in overrides if not takes(key))
    if unknown:
        raise ValueError(
            f"{overrides_label} keys {unknown} are not accepted by augmentation policy {policy_name!r}. "
            f"Accepted keys: {sorted(accepted or [])}."
        )

    # key -> list of (priority, value), later entries of the same priority win
    layers: dict[str, list[tuple[int, object]]] = {}

    def add(key, value, priority):
        if value is None or not takes(key):
            return
        layers.setdefault(key, []).append((priority, plain_value(value)))

    for key, value in _signature_defaults(builder).items():
        add(key, value, _SIGNATURE)
    for key, value in policy_defaults.items():
        add(key, value, _POLICY)
    for key, value in common.items():
        add(key, value, _ENCODER if is_encoder_default(value) else _EXPLICIT)
    for key, value in overrides.items():
        add(key, value, _EXPLICIT)

    if takes("crop_size"):
        # The policy owns its resize/crop pair; an encoder resize describes the
        # encoder's crop ratio and would no longer fit the policy's crop.
        layers["resize_size"] = [entry for entry in layers.get("resize_size", []) if entry[0] != _ENCODER]

    def top(key, max_priority=_EXPLICIT):
        entries = [entry for entry in layers.get(key, []) if entry[0] <= max_priority]
        if not entries:
            return None, -1
        best = max(priority for priority, _ in entries)
        return [value for priority, value in entries if priority == best][-1], best

    resolved = {key: top(key)[0] for key in layers}
    resolved = {key: value for key, value in resolved.items() if value is not None}

    image_size, image_prio = top("image_size")
    resize_size, resize_prio = top("resize_size")
    crop_size, crop_prio = top("crop_size")
    if takes("crop_size"):
        if resize_size is not None and resize_prio > crop_prio:
            # derive the crop from an explicitly set resize, keeping the policy's crop ratio
            default_resize, _ = top("resize_size", _POLICY)
            default_crop, _ = top("crop_size", _POLICY)
            ratio = default_crop / default_resize if default_crop and default_resize else 1.0
            resolved["crop_size"] = crop_size = max(1, int(round(resize_size * min(ratio, 1.0))))
        if crop_size is not None and resize_size is not None and crop_size > resize_size:
            raise ValueError(
                f"Augmentation policy {policy_name!r}: crop_size={crop_size} is larger than "
                f"resize_size={resize_size}. Set data.augmentation.crop_size <= resize_size."
            )
    elif takes("resize_size") and image_size is not None:
        if image_prio > resize_prio:
            resolved["resize_size"] = resize_size = int(round(image_size / DEFAULT_CROP_FRACTION))
        if resize_size is not None and resize_size < image_size:
            raise ValueError(
                f"Augmentation policy {policy_name!r}: resize_size={resize_size} is smaller than "
                f"image_size={image_size}. Leave resize_size unset to derive it "
                f"(round(image_size / {DEFAULT_CROP_FRACTION})) or set resize_size >= image_size."
            )
    return resolved


def _warn_dropped_kwargs(common: dict, builders: list[TransformBuilder], policy_names: list[str]) -> None:
    """Warn about explicitly set shared kwargs that no selected policy uses."""
    accepted = [_accepted_params(builder) for builder in builders]
    if any(params is None for params in accepted):
        return
    used = set().union(*accepted)
    dropped = sorted(
        key for key, value in common.items() if value is not None and not is_encoder_default(value) and key not in used
    )
    if dropped:
        hint = ""
        if "patch_size" in used:
            hint = (
                " 3D policies expect intensity-normalized (z-scored) input and take no mean/std; "
                "they use patch_size instead of image sizes."
            )
        warnings.warn(
            f"data.augmentation values {dropped} are ignored: augmentation policies {policy_names} do not use them."
            + hint,
            UserWarning,
            stacklevel=3,
        )


def _values_differ(a, b) -> bool:
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        a = tuple(a) if isinstance(a, (tuple, list)) else (a,)
        b = tuple(b) if isinstance(b, (tuple, list)) else (b,)
        if len(a) != len(b):
            return True
        return any(_values_differ(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return not math.isclose(float(a), float(b), rel_tol=1e-4, abs_tol=1e-6)
    return a != b


def _validate_train_test_consistency(
    train_policy: str,
    test_policy: str,
    train_builder: TransformBuilder,
    test_builder: TransformBuilder,
    train_kwargs: dict,
    test_kwargs: dict,
) -> None:
    """Fail when train and test transforms disagree on output size or normalization."""
    train_accepts = _accepted_params(train_builder)
    test_accepts = _accepted_params(test_builder)
    if train_accepts is None or test_accepts is None:
        return
    for key in ("image_size", "patch_size", "mean", "std"):
        if key in train_kwargs and key in test_kwargs and _values_differ(train_kwargs[key], test_kwargs[key]):
            raise ValueError(
                f"Train policy {train_policy!r} uses {key}={train_kwargs[key]} but test policy "
                f"{test_policy!r} uses {key}={test_kwargs[key]}. Pick matching policies or set "
                f"data.augmentation.{key} explicitly."
            )
    if ("image_size" in train_accepts) != ("image_size" in test_accepts):
        resized, native = (train_policy, test_policy) if "image_size" in train_accepts else (test_policy, train_policy)
        raise ValueError(
            f"Augmentation policy {resized!r} resizes images to image_size while {native!r} keeps the native "
            "resolution, so train and test inputs would differ in size. Pick matching train/test policies."
        )


def build_transforms(
    dataset: str,
    train_policy: str | None = None,
    test_policy: str | None = None,
    train_overrides: dict | None = None,
    test_overrides: dict | None = None,
    train_uses_test_policy: bool = False,
    **overrides,
) -> tuple[object, object]:
    """Build train and test transforms for one dataset.

    `overrides` are the shared kwargs (`image_size`, `mean`, ...). Values tagged
    as encoder defaults rank below explicit values (see module docstring).
    `train_overrides` / `test_overrides` are policy-specific explicit kwargs;
    keys the selected policy does not accept raise a `ValueError`.

    With `train_uses_test_policy=True` the train split gets the resolved test
    transform (same builder, same kwargs), e.g. for feature extraction.
    """
    if train_uses_test_policy and test_policy is not None and train_policy is None:
        train_policy = test_policy
    resolved_train_policy, resolved_test_policy = resolve_policy_names(
        dataset,
        train_policy=train_policy,
        test_policy=test_policy,
    )
    test_builder = _resolve_test_builder(dataset, resolved_test_policy)
    common_overrides = _compact_overrides(overrides)
    train_overrides = _compact_overrides(train_overrides or {})
    test_overrides = _compact_overrides(test_overrides or {})

    if train_uses_test_policy:
        test_kwargs = _resolve_builder_kwargs(
            test_builder,
            policy_name=resolved_test_policy,
            policy_defaults={},
            common=common_overrides,
            overrides=test_overrides,
            overrides_label="data.augmentation.test_kwargs",
        )
        if train_overrides:
            warnings.warn(
                f"data.augmentation.train_kwargs {sorted(train_overrides)} are ignored because "
                "train_uses_test_policy=True.",
                UserWarning,
                stacklevel=2,
            )
        _warn_dropped_kwargs(common_overrides, [test_builder], [resolved_test_policy])
        return test_builder(**test_kwargs), test_builder(**test_kwargs)

    train_spec = _resolve_train_spec(dataset, resolved_train_policy)
    train_kwargs = _resolve_builder_kwargs(
        train_spec.build,
        policy_name=resolved_train_policy,
        policy_defaults=train_spec.default_kwargs,
        common=common_overrides,
        overrides=train_overrides,
        overrides_label="data.augmentation.train_kwargs",
    )
    test_kwargs = _resolve_builder_kwargs(
        test_builder,
        policy_name=resolved_test_policy,
        policy_defaults={
            key: value for key, value in train_spec.default_kwargs.items() if key in _SHARED_OUTPUT_KEYS
        },
        common=common_overrides,
        overrides=test_overrides,
        overrides_label="data.augmentation.test_kwargs",
    )
    _warn_dropped_kwargs(
        common_overrides, [train_spec.build, test_builder], [resolved_train_policy, resolved_test_policy]
    )
    _validate_train_test_consistency(
        resolved_train_policy,
        resolved_test_policy,
        train_spec.build,
        test_builder,
        train_kwargs,
        test_kwargs,
    )
    return (
        train_spec.build(**train_kwargs),
        test_builder(**test_kwargs),
    )
