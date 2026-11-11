"""Augmentation policies and encoder preprocessing defaults: sizes, channels, dtypes, 3D geometry, kwarg handling."""

from __future__ import annotations

import pkgutil
import random
import warnings
from importlib import import_module

import numpy as np
import pytest
import torch
from PIL import Image

from glovita.augmentation.policies import registry as R
from glovita.augmentation.policies.adapters import BatchgeneratorsTransformAdapter
from glovita.augmentation.policies.metadata import is_encoder_default, mark_encoder_default
from glovita.augmentation.policies.two_dim.randaugment import Cutout, RandAugment
from glovita.configs.augmentation import AugmentationConfig
from glovita.models.preprocessing import (
    PreprocessingDefaults,
    _extract_patch_size_from_name,
    _hf_processor_sizes,
    resolve_encoder_preprocessing_defaults,
)

pytestmark = pytest.mark.augmentation

DATASETS_2D = [
    "cifar10", "imagenet", "pcam", "rxrx1", "neudet", "zooscannet", "aid", "chestxray14",
    "resisc45", "flowers102", "fgvc_aircraft", "diabetic_retina", "generic_image_dataset",
]

# encoder preprocessing defaults as resolve_encoder_preprocessing_defaults returns them
ENCODERS = {
    "none": PreprocessingDefaults(),
    "timm_resnet50": PreprocessingDefaults(224, 236, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "timm_vit384": PreprocessingDefaults(384, 384, (0.5,) * 3, (0.5,) * 3, token_patch_size=(16, 16)),
    "curia": PreprocessingDefaults(64, 64, (0.0,), (1.0,), token_patch_size=(16, 16)),
}


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _image(dataset: str, mode: str) -> Image.Image:
    h, w = (32, 32) if dataset.startswith("cifar") else (90, 120)
    rng = np.random.default_rng(0)
    if mode == "L":
        return Image.fromarray(rng.integers(0, 256, (h, w), dtype=np.uint8))
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def _small_sizes(enc: PreprocessingDefaults) -> PreprocessingDefaults:
    # keep the sweep cheap: scale encoder sizes down, keeping their relation
    if enc.image_size is None:
        return enc
    return PreprocessingDefaults(enc.image_size // 8, enc.resize_size // 8, enc.mean, enc.std)


def _first_compatible_test_policy(dataset: str, train_policy: str, kwargs: dict) -> str | None:
    for test_policy in R.list_available_policies(dataset)["test"]:
        try:
            R.build_transforms(dataset, train_policy, test_policy, **kwargs)
            return test_policy
        except ValueError:
            continue
    return None


# --------------------------------------------------------------------------- registry sweep


def test_every_policy_module_registers():
    import glovita.augmentation.policies.dataset_specific as package

    for info in pkgutil.iter_modules(package.__path__):
        module = import_module(f"{package.__name__}.{info.name}")
        assert hasattr(module, "SPATIAL_DIM"), info.name
        assert isinstance(getattr(module, "TRAIN_POLICIES", None), dict), info.name
        assert isinstance(getattr(module, "TEST_POLICIES", None), dict), info.name


@pytest.mark.parametrize("encoder", sorted(ENCODERS))
@pytest.mark.parametrize("dataset", DATASETS_2D)
def test_2d_policy_sweep(dataset, encoder):
    """Every train policy builds with a compatible test policy and maps 1- and 3-channel images to float CHW tensors."""
    enc = ENCODERS[encoder]
    if not dataset.startswith("cifar"):
        enc = _small_sizes(enc)
    kwargs = enc.as_kwargs()
    if dataset in ("aid",):
        kwargs["image_size"] = kwargs["image_size"] or 32
    policies = R.list_available_policies(dataset)
    for train_policy in policies["train"]:
        if dataset == "aid" and train_policy == "aid_large_crop":
            extra = {"resize_size": 64, "crop_size": 60}
        else:
            extra = {}
        if dataset not in ("aid", "cifar10") and kwargs["image_size"] is None:
            extra.setdefault("image_size", 24)
        merged = {**kwargs, **extra}
        test_policy = _first_compatible_test_policy(dataset, train_policy, merged)
        assert test_policy is not None, (dataset, train_policy)
        train, test = R.build_transforms(dataset, train_policy, test_policy, **merged)
        for mode, channels in (("RGB", 3), ("L", 1)):
            image = _image(dataset, mode)
            _seed(0)
            out_train = train(image)
            out_test = test(image)
            for out in (out_train, out_test):
                assert isinstance(out, torch.Tensor) and out.dtype == torch.float32
                assert out.ndim == 3 and out.shape[0] == channels, (dataset, train_policy, test_policy, mode)
                assert torch.isfinite(out).all()
            if "image_size" in R._accepted_params(R._resolve_train_spec(dataset, train_policy).build):
                assert out_train.shape == out_test.shape, (dataset, train_policy, test_policy)


@pytest.mark.parametrize("dataset", DATASETS_2D)
def test_2d_test_policies_are_deterministic(dataset):
    for test_policy in R.list_available_policies(dataset)["test"]:
        extra = {} if dataset.startswith("cifar") else {"image_size": 24}
        if dataset == "aid" and test_policy == "default":
            extra.update(resize_size=64, crop_size=60)
        train, test = R.build_transforms(dataset, None, test_policy, train_uses_test_policy=True, **extra)
        image = _image(dataset, "RGB")
        _seed(0)
        a = test(image)
        _seed(1)
        b = test(image)
        _seed(2)
        c = train(image)
        assert torch.equal(a, b) and torch.equal(a, c), (dataset, test_policy)


def test_2d_float_uint16_and_multichannel_inputs():
    rng = np.random.default_rng(0)
    inputs = {
        "float_rgb": (rng.uniform(0, 255, (40, 50, 3)).astype(np.float32), 3),
        "float_5ch": (rng.uniform(0, 255, (40, 50, 5)).astype(np.float32), 5),
        "uint16": (rng.integers(0, 65535, (40, 50), dtype=np.uint16), 1),
        "tensor_chw": (torch.rand(2, 40, 50) * 255, 2),
    }
    for train_policy in ("default_2d_1", "default_2d_2", "default_2d_3", "default_2d_4", "default_2d_5"):
        train, test = R.build_transforms(
            "generic_image_dataset", train_policy, "shared_default_2d", image_size=24
        )
        for name, (image, channels) in inputs.items():
            for transform in (train, test):
                _seed(0)
                out = transform(image)
                assert out.shape == (channels, 24, 24), (train_policy, name)
                assert out.dtype == torch.float32 and torch.isfinite(out).all()


def test_2d_normalization_fits_channels_and_scale():
    _, test = R.build_transforms("generic_image_dataset", None, "shared_default_2d", train_uses_test_policy=True,
                                 image_size=8, resize_size=8)
    zeros_gray = Image.fromarray(np.zeros((8, 8), dtype=np.uint8))
    out = test(zeros_gray)
    mean, std = np.mean((0.485, 0.456, 0.406)), np.mean((0.229, 0.224, 0.225))
    assert out.shape == (1, 8, 8)
    assert torch.allclose(out, torch.full_like(out, -mean / std), atol=1e-5)
    # uint8 and the 0..255 float convention of native loading give the same result
    rgb = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    assert torch.allclose(test(rgb), test(rgb.astype(np.float32)), atol=1e-5)


# --------------------------------------------------------------------------- findings 1, 14: train/test policy selection


def test_train_uses_test_policy_config_flag():
    assert AugmentationConfig().train_uses_test_policy is False
    assert AugmentationConfig(train_uses_test_policy=True).train_uses_test_policy is True


@pytest.mark.parametrize(
    "dataset,train_policy,test_policy",
    [
        ("cifar10", "randaugment", "default"),
        ("pcam", "dataset_specific", "shared_default_2d"),
        ("generic_image_dataset", "default_2d_2", "shared_default_2d"),
        ("imagenet", "randaugment_448", "default_448"),
    ],
)
def test_train_uses_test_policy_2d(dataset, train_policy, test_policy):
    enc = ENCODERS["timm_resnet50"].as_kwargs()
    train, test = R.build_transforms(dataset, train_policy, test_policy, train_uses_test_policy=True, **enc)
    image = _image(dataset, "RGB")
    _seed(0)
    a = train(image)
    _seed(1)
    b = test(image)
    assert torch.equal(a, b)
    assert a.shape == (3, 224, 224)


def test_train_uses_test_policy_3d_is_unaugmented():
    volume = torch.randn(1, 20, 24, 22)
    train, test = R.build_transforms(
        "generic_3d_dataset", "default_nnunet", "default_nnfoundation", train_uses_test_policy=True,
        patch_size=(16, 16, 16),
    )
    outs = []
    for seed in range(3):
        _seed(seed)
        outs.append(train(volume))
    assert all(torch.equal(outs[0], out) for out in outs)
    assert torch.equal(outs[0], test(volume))


def test_cifar_test_policy_follows_train_policy_size():
    train, test = R.build_transforms("cifar10", "dino", "default")
    image = _image("cifar10", "RGB")
    assert train(image).shape == test(image).shape == (3, 224, 224)


def test_mismatched_train_and_test_size_fails_clearly():
    with pytest.raises(ValueError, match="image_size"):
        R.build_transforms("cifar10", "default_2d_3", "default")
    with pytest.raises(ValueError, match="mean"):
        R.build_transforms("cifar10", "default_2d_3", "default", image_size=48)
    # explicit image_size and normalization make them agree
    train, test = R.build_transforms(
        "cifar10", "default_2d_3", "default", image_size=48, mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)
    )
    image = _image("cifar10", "RGB")
    assert train(image).shape == test(image).shape == (3, 48, 48)
    with pytest.raises(ValueError, match="native"):
        R.build_transforms("pcam", "native", "shared_default_2d")


# --------------------------------------------------------------------------- findings 2-6: sizes


@pytest.mark.parametrize("encoder", ["timm_resnet50", "timm_vit384"])
def test_aid_keeps_policy_resize_and_crop_with_encoder(encoder):
    enc = ENCODERS[encoder]
    train, test = R.build_transforms("aid", "aid_large_crop", "default", **enc.as_kwargs())
    image = Image.fromarray(np.zeros((600, 600, 3), dtype=np.uint8))
    _seed(0)
    assert train(image).shape == test(image).shape == (3, enc.image_size, enc.image_size)
    resize = train.transform.transforms[0]
    assert resize.max_size in (640, [640])


def test_aid_explicit_resize_derives_crop_and_validates():
    kwargs = R._resolve_builder_kwargs(
        R._resolve_train_spec("aid", "aid_large_crop").build,
        policy_name="aid_large_crop",
        policy_defaults=R._resolve_train_spec("aid", "aid_large_crop").default_kwargs,
        common={"resize_size": 320},
        overrides={},
        overrides_label="train_kwargs",
    )
    assert kwargs["resize_size"] == 320 and kwargs["crop_size"] == 300
    with pytest.raises(ValueError, match="crop_size"):
        R.build_transforms("aid", "aid_large_crop", "default", resize_size=320, crop_size=400)


@pytest.mark.parametrize("encoder", ["timm_resnet50", "timm_vit384"])
@pytest.mark.parametrize("train_policy", ["baseline", "baseline_cutout", "autoaugment", "randaugment", "albumentations"])
def test_cifar_native_policies_upscale_with_encoder(train_policy, encoder):
    enc = ENCODERS[encoder]
    train, test = R.build_transforms("cifar10", train_policy, "default", **enc.as_kwargs())
    image = _image("cifar10", "RGB")
    _seed(0)
    assert train(image).shape == test(image).shape == (3, enc.image_size, enc.image_size)


def test_cifar_native_size_unchanged_without_encoder():
    train, test = R.build_transforms("cifar10", "randaugment", "default")
    image = _image("cifar10", "RGB")
    assert train(image).shape == test(image).shape == (3, 32, 32)
    assert not any(type(t).__name__ == "Resize" for t in test.transforms)


def test_imagenet_default_448_resizes_before_center_crop():
    _, test = R.build_transforms("imagenet", "randaugment_448", "default_448")
    resize = test.transforms[1]
    assert type(resize).__name__ == "Resize" and list(np.atleast_1d(resize.size)) == [512]
    image = Image.fromarray(np.full((375, 500, 3), 200, dtype=np.uint8))
    out = test(image)
    assert out.shape == (3, 448, 448)
    # no zero padding from cropping beyond the image
    assert torch.allclose(out, out[:, :1, :1].expand_as(out))


def test_explicit_image_size_derives_resize_size():
    enc = ENCODERS["timm_resnet50"].as_kwargs()
    kwargs = {**enc, "image_size": 448}  # explicit, as the dataset factory merges it
    train, test = R.build_transforms("generic_image_dataset", "default_2d_2", "shared_default_2d", **kwargs)
    image = Image.fromarray(np.zeros((300, 400, 3), dtype=np.uint8))
    _seed(0)
    assert train(image).shape == test(image).shape == (3, 448, 448)
    assert test.transform.transforms[0].max_size in (512, [512])
    with pytest.raises(ValueError, match="resize_size"):
        R.build_transforms("generic_image_dataset", "default_2d_2", "shared_default_2d", image_size=448, resize_size=300)


@pytest.mark.parametrize("dataset", ["flowers102", "fgvc_aircraft"])
def test_dataset_specific_train_policies_use_resize_size(dataset):
    train, _ = R.build_transforms(dataset, "dataset_specific", "shared_default_2d", resize_size=300)
    assert train.transform.transforms[0].max_size in (300, [300])


# --------------------------------------------------------------------------- findings 7, 8, 15, 17: encoder defaults


def test_encoder_defaults_are_tagged_and_explicit_values_are_not():
    kwargs = ENCODERS["timm_resnet50"].as_kwargs()
    assert all(is_encoder_default(v) for v in kwargs.values() if v is not None)
    assert "token_patch_size" not in kwargs
    assert not is_encoder_default(224) and is_encoder_default(mark_encoder_default(224))
    assert mark_encoder_default(224) == 224 and isinstance(mark_encoder_default((1, 2)), tuple)


def test_timm_defaults_honour_model_kwargs_channels_and_pretrained():
    from glovita.configs.model import TimmEncoderConfig

    d = resolve_encoder_preprocessing_defaults(
        TimmEncoderConfig(type="vit_tiny_patch16_224", model_kwargs={"img_size": 96})
    )
    assert d.image_size == 96 and d.resize_size >= 96 and d.token_patch_size == (16, 16) and d.patch_size is None
    d = resolve_encoder_preprocessing_defaults(TimmEncoderConfig(type="vit_tiny_patch16_224", pretrained=False))
    assert d.image_size == 224 and d.mean is None and d.std is None
    d = resolve_encoder_preprocessing_defaults(TimmEncoderConfig(type="resnet18", input_channels=1))
    assert d.mean is not None and len(d.mean) == 1 and len(d.std) == 1
    assert d.mean[0] == pytest.approx(np.mean((0.485, 0.456, 0.406)))
    d = resolve_encoder_preprocessing_defaults(TimmEncoderConfig(type="resnet18", input_channels=5))
    assert len(d.mean) == 5


def test_dino_and_curia_defaults():
    from glovita.configs.model import CuriaEncoderConfig, Dinov2EncoderConfig, Dinov3EncoderConfig

    d = resolve_encoder_preprocessing_defaults(Dinov2EncoderConfig(type="dinov2_vits14", input_channels=1))
    assert len(d.mean) == 1 and d.token_patch_size == (14, 14) and d.patch_size is None
    d = resolve_encoder_preprocessing_defaults(Dinov3EncoderConfig(type="dinov3_vit7b16"))
    assert d.token_patch_size == (16, 16)
    d = resolve_encoder_preprocessing_defaults(CuriaEncoderConfig())
    assert d.mean == (0.0,) and d.std == (1.0,) and d.patch_size is None


@pytest.mark.parametrize(
    "name,patch",
    [
        ("dinov3_vit7b16", (16, 16)),
        ("dinov2_vitb14_reg", (14, 14)),
        ("dinov3_vith16plus", (16, 16)),
        ("vit_base_patch16_224", (16, 16)),
        ("dinov3_convnext_tiny", None),
    ],
)
def test_patch_size_from_name(name, patch):
    assert _extract_patch_size_from_name(name) == patch


def test_torchvision_vit_token_patch_is_2d():
    from glovita.configs.model import TorchvisionEncoderConfig

    d = resolve_encoder_preprocessing_defaults(TorchvisionEncoderConfig(type="vit_b_16"))
    assert d.token_patch_size == (16, 16) and d.patch_size is None and d.image_size == 224


def test_hf_processor_sizes_transformers_5_and_dict():
    from transformers import BitImageProcessor, CLIPImageProcessor

    bit = BitImageProcessor(size={"shortest_edge": 256}, crop_size={"height": 224, "width": 224})
    assert _hf_processor_sizes(bit) == (224, 256)
    assert _hf_processor_sizes(CLIPImageProcessor()) == (224, 224)

    class Legacy:  # transformers 4: plain dicts
        size = {"height": 384, "width": 384}
        crop_size = None

    assert _hf_processor_sizes(Legacy()) == (384, 384)

    class LegacyCrop:
        size = {"shortest_edge": 256}
        crop_size = {"height": 224, "width": 224}
        do_center_crop = True

    assert _hf_processor_sizes(LegacyCrop()) == (224, 256)


def test_curia_defaults_do_not_apply_imagenet_stats():
    kwargs = ENCODERS["curia"].as_kwargs()
    _, test = R.build_transforms("generic_image_dataset", None, "shared_default_2d", train_uses_test_policy=True, **kwargs)
    image = Image.fromarray(np.full((64, 64, 3), 255, dtype=np.uint8))
    assert torch.allclose(test(image), torch.ones(3, 64, 64))


def test_2d_encoder_defaults_on_3d_dataset():
    kwargs = ENCODERS["curia"].as_kwargs()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        train, test = R.build_transforms("generic_3d_dataset", "default_3d_2", "shared_default_3d", **kwargs)
    assert test(torch.randn(1, 8, 8, 8)).shape == (1, 8, 8, 8)


# --------------------------------------------------------------------------- findings 9-13: 3D


def _spatial(transform):
    from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform

    return [t for t in transform.transform.transforms if isinstance(t, SpatialTransform)]


@pytest.mark.parametrize("channels", [1, 2])
def test_3d_policy_sweep(channels):
    policies = R.list_available_policies("generic_3d_dataset")
    patch = (12, 16, 14)
    volume = torch.randn(channels, 16, 22, 18)
    for train_policy in policies["train"]:
        train, test = R.build_transforms("generic_3d_dataset", train_policy, "shared_default_3d", patch_size=patch)
        for seed in range(3):
            _seed(seed)
            out = train(volume)
            assert out.shape == (channels, *patch) and out.dtype == torch.float32, train_policy
            assert torch.isfinite(out).all()
        if train_policy != "default_3d_1":
            assert all(t.random_crop for t in _spatial(train)), train_policy
    for test_policy in policies["test"]:
        _, test = R.build_transforms("generic_3d_dataset", "default_3d_1", test_policy, patch_size=patch)
        _seed(0)
        a = test(volume)
        _seed(1)
        assert torch.equal(a, test(volume)) and a.shape == (channels, *patch)


def test_3d_train_crops_are_random():
    train, _ = R.build_transforms("generic_3d_dataset", "default_3d_2", "shared_default_3d", patch_size=(8, 8, 8))
    volume = torch.arange(24 ** 3, dtype=torch.float32).reshape(1, 24, 24, 24)
    corners = set()
    for seed in range(8):
        _seed(seed)
        corners.add(float(train(volume).min()))
    assert len(corners) > 1


def test_shared_default_3d_center_crops_or_is_identity():
    volume = torch.randn(2, 20, 10, 16)
    _, test = R.build_transforms("generic_3d_dataset", "default_3d_1", "shared_default_3d", patch_size=(12, 14, 16))
    out = test(volume)
    assert out.shape == (2, 12, 14, 16)
    assert torch.equal(out[:, :, 2:12, :], volume[:, 4:16, :, :])  # center crop axis 0, pad axis 1
    _, identity = R.build_transforms("generic_3d_dataset", "default_3d_1", "shared_default_3d")
    assert torch.equal(identity(volume), volume)


@pytest.mark.parametrize("dtype", [torch.int16, torch.float16, torch.float64])
def test_3d_adapter_casts_to_float32(dtype):
    train, _ = R.build_transforms("generic_3d_dataset", "default_nnunet", "shared_default_3d", patch_size=(8, 8, 8))
    volume = (torch.randn(1, 10, 10, 10) * 100).to(dtype)
    for seed in range(4):
        _seed(seed)
        assert train(volume).dtype == torch.float32
    assert BatchgeneratorsTransformAdapter(lambda image: image)(volume.numpy()).dtype == torch.float32


def test_3d_anisotropy_mirror_and_padding_kwargs():
    from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform

    train, _ = R.build_transforms(
        "generic_3d_dataset", "default_nnunet", "shared_default_3d", patch_size=(8, 16, 16),
        train_overrides={"spacing": [3.0, 0.7, 0.7], "mirror_axes": [1, 2]},
    )
    (spatial,) = _spatial(train)
    assert [spatial.rotation(dim=d) == 0.0 for d in range(3)] == [False, True, True]
    assert spatial.scaling(dim=0) == 1.0
    low_res = [t.transform for t in train.transform.transforms if type(getattr(t, "transform", None)).__name__ == "SimulateLowResolutionTransform"]
    assert low_res and low_res[0].ignore_axes == (0,)
    mirrors = [t for t in train.transform.transforms if isinstance(t, MirrorTransform)]
    assert mirrors[0].allowed_axes == (1, 2)

    # anisotropic patch without spacing: nnU-Net's dummy-2D rule
    train, _ = R.build_transforms("generic_3d_dataset", "default_3d_3", "shared_default_3d", patch_size=(4, 24, 24))
    assert _spatial(train)[0].rotation.axes == (0,)
    # isotropic: rotation unchanged (plain range)
    train, _ = R.build_transforms("generic_3d_dataset", "default_3d_3", "shared_default_3d", patch_size=(8, 8, 8),
                                  train_overrides={"mirror_axes": []})
    assert isinstance(_spatial(train)[0].rotation, tuple)
    assert not any(isinstance(t, MirrorTransform) for t in train.transform.transforms)

    _, test = R.build_transforms("generic_3d_dataset", "default_3d_1", "shared_default_3d", patch_size=(8, 8, 8),
                                 test_overrides={"padding_value_image": -3.0})
    out = test(torch.zeros(1, 4, 8, 8))
    assert (out[:, :2] == -3.0).all() and (out[:, 2:6] == 0).all()


def test_3d_explicit_mean_warns_and_unknown_kwargs_raise():
    with pytest.warns(UserWarning, match="z-scored"):
        R.build_transforms("generic_3d_dataset", "default_nnunet", "shared_default_3d", mean=(0.5,), std=(0.2,))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R.build_transforms(
            "generic_3d_dataset", "default_nnunet", "shared_default_3d",
            **PreprocessingDefaults(mean=(0.5,), std=(0.2,), patch_size=(8, 8, 8)).as_kwargs(),
        )
    with pytest.raises(ValueError, match="mirror_axis"):
        R.build_transforms("generic_3d_dataset", "default_nnunet", "shared_default_3d", train_overrides={"mirror_axis": [0]})
    with pytest.raises(ValueError, match="cutout_sz"):
        R.build_transforms("cifar10", "randaugment", "default", test_overrides={"cutout_sz": 3})


# --------------------------------------------------------------------------- findings 16, 19, 20


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("size", [0, 1, 2, 16])
def test_cutout_any_mode_and_size(mode, size):
    image = Image.new(mode, (20, 20))
    _seed(0)
    out = Cutout(size)(image)
    assert out.shape == (len(mode), 20, 20) and out.dtype == torch.float32
    assert (out != 0).any() == (size > 0)


def test_randaugment_on_grayscale():
    image = _image("generic", "L")
    policy = RandAugment()
    for seed in range(50):
        _seed(seed)
        out = policy(image)
        assert out.shape == (1, 90, 120) and out.dtype == torch.float32
        assert torch.isfinite(out).all() and out.min() >= 0 and out.max() <= 1


def test_chestxray14_policy_is_anatomically_plausible():
    import albumentations as A

    train, _ = R.build_transforms("chestxray14", "dataset_specific", "shared_default_2d")
    steps = train.transform.transforms
    assert not any(isinstance(step, A.VerticalFlip) for step in steps)
    assert not any(isinstance(step, A.Rotate) for step in steps)
    affine = next(step for step in steps if isinstance(step, A.Affine))
    assert max(abs(v) for v in affine.rotate) <= 10


def test_policy_kwargs_parse_from_cli_as_json():
    from glovita.configs.cli import parse_cli

    config = parse_cli(AugmentationConfig, ["--train_kwargs", '{"mirror_axes": [0, 1]}', "--train_uses_test_policy"])
    assert config.train_kwargs == {"mirror_axes": [0, 1]} and config.test_kwargs == {}
    assert config.train_uses_test_policy is True
    assert AugmentationConfig.model_validate_json(config.model_dump_json()) == config


TENSOR_POLICIES = [
    ("cifar10", "randaugment", "default"),
    ("cifar10", "autoaugment", "default"),
    ("cifar10", "baseline_cutout", "default"),
    ("imagenet", "autoaugment", "default_224"),
    ("imagenet", "randaugment_224", "default_224"),
    ("generic_image_dataset", "default_2d_randaugment", "shared_default_2d"),
]


def _policy_inputs(size):
    rng = np.random.default_rng(0)
    return {
        "uint8_rgb": (Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8)), 3),
        "uint8_gray": (rng.integers(0, 256, size, dtype=np.uint8), 1),
        "uint16_1ch": (rng.integers(0, 65536, size, dtype=np.uint16), 1),
        "float_6ch": (rng.uniform(0, 255, (*size, 6)).astype(np.float32), 6),  # native loading, 0..255 scale
        "tensor_2ch": (torch.rand(2, *size) * 255, 2),
    }


@pytest.mark.parametrize("dataset,train_policy,test_policy", TENSOR_POLICIES)
def test_tensor_policies_take_any_channels_and_bit_depth(dataset, train_policy, test_policy):
    kwargs = {} if dataset.startswith("cifar") else {"image_size": 32}
    train, test = R.build_transforms(dataset, train_policy, test_policy, **kwargs)
    size = (32, 32) if dataset.startswith("cifar") else (40, 48)
    for name, (image, channels) in _policy_inputs(size).items():
        for seed in range(8):
            _seed(seed)
            for out in (train(image), test(image)):
                assert out.dtype == torch.float32 and out.shape == (channels, 32, 32), (train_policy, name)
                assert torch.isfinite(out).all(), (train_policy, name)
    with pytest.raises(ValueError, match="0..255 scale"):
        train(np.random.default_rng(0).uniform(0, 4000, (*size, 1)).astype(np.float32))


def test_timm_randaugment_stays_8bit_gray_or_rgb():
    train, test = R.build_transforms("imagenet", "timm_randaugment", "default_448", image_size=32)
    rng = np.random.default_rng(0)
    for channels in (1, 3):
        _seed(0)
        assert train(rng.uniform(0, 255, (40, 48, channels)).astype(np.float32)).shape[0] == channels
    with pytest.raises(ValueError, match="albumentations-based"):
        train(rng.uniform(0, 255, (40, 48, 5)).astype(np.float32))
    with pytest.raises(ValueError, match="8-bit"):
        train(rng.uniform(0, 4000, (40, 48, 1)).astype(np.float32))


def _ops():
    from glovita.augmentation.policies.two_dim import randaugment as RA

    return {
        "shearx": lambda x: RA.shear(x, 0.3, 0, (128, 128, 128)),
        "sheary": lambda x: RA.shear(x, -0.2, 1, (128, 128, 128)),
        "translatex": lambda x: RA.translate(x, 5.4, 0, (128, 128, 128)),
        "translatey": lambda x: RA.translate(x, -3, 1, (128, 128, 128)),
        "rotate": lambda x: RA.rotate(x, 20),
        "brightness": lambda x: RA.brightness(x, 1.6),
        "contrast": lambda x: RA.contrast(x, 0.4),
        "color": lambda x: RA.color(x, 1.8),
        "sharpness": lambda x: RA.sharpness(x, 1.9),
        "posterize": lambda x: RA.posterize(x, 4),
        "solarize": lambda x: RA.solarize(x, 128),
        "autocontrast": RA.autocontrast,
        "equalize": RA.equalize,
        "invert": RA.invert,
        "cutout": lambda x: RA.Cutout(6)(x),
    }


@pytest.mark.parametrize("channels", [1, 3, 6])
@pytest.mark.parametrize("op", sorted(_ops()))
def test_every_op_on_any_channel_count(op, channels):
    x = torch.rand(channels, 17, 23)
    _seed(0)
    out = _ops()[op](x)
    assert out.shape == x.shape and out.dtype == torch.float32
    assert torch.isfinite(out).all() and out.min() >= 0 and out.max() <= 1, op


def test_point_ops_match_pil_on_8bit():
    from PIL import ImageEnhance, ImageOps

    from glovita.augmentation.policies.two_dim import randaugment as RA

    rng = np.random.default_rng(1)
    rgb = Image.fromarray(rng.integers(20, 236, (30, 40, 3), dtype=np.uint8))
    gray = Image.fromarray(rng.integers(0, 256, (30, 40), dtype=np.uint8))

    def tensor(img):
        return RA._as_tensor(img)

    cases = [
        (rgb, lambda t: RA.invert(t), ImageOps.invert, 0),
        (rgb, lambda t: RA.solarize(t, 128), lambda i: ImageOps.solarize(i, 128), 0),
        (gray, lambda t: RA.solarize(t, 77), lambda i: ImageOps.solarize(i, 77), 0),
        (rgb, lambda t: RA.posterize(t, 4), lambda i: ImageOps.posterize(i, 4), 0),
        (gray, lambda t: RA.posterize(t, 5), lambda i: ImageOps.posterize(i, 5), 0),
        (rgb, RA.autocontrast, ImageOps.autocontrast, 1),
        (rgb, RA.equalize, ImageOps.equalize, 0),
        (gray, RA.equalize, ImageOps.equalize, 0),
        (rgb, lambda t: RA.brightness(t, 1.3), lambda i: ImageEnhance.Brightness(i).enhance(1.3), 1),
        (rgb, lambda t: RA.contrast(t, 0.5), lambda i: ImageEnhance.Contrast(i).enhance(0.5), 1),
        (gray, lambda t: RA.contrast(t, 1.5), lambda i: ImageEnhance.Contrast(i).enhance(1.5), 1),
        # PIL rounds its luma / smoothed image to integers and truncates the blend
        (rgb, lambda t: RA.color(t, 0.3), lambda i: ImageEnhance.Color(i).enhance(0.3), 1.5),
        (rgb, lambda t: RA.sharpness(t, 1.7), lambda i: ImageEnhance.Sharpness(i).enhance(1.7), 1.5),
    ]
    for image, ours, pil, tolerance in cases:
        expected = tensor(pil(image)) * 255
        got = ours(tensor(image)) * 255
        assert (got - expected).abs().max() <= tolerance + 1e-3, (pil, float((got - expected).abs().max()))


def test_ops_keep_16bit_precision_and_skip_color_for_non_rgb():
    from glovita.augmentation.policies.two_dim import randaugment as RA

    ramp = RA._as_tensor(np.arange(0, 65536, 16, dtype=np.uint16).reshape(64, 64))
    for op in (RA.invert, RA.autocontrast, RA.equalize, lambda t: RA.brightness(t, 0.8), lambda t: RA.solarize(t, 200)):
        assert op(ramp).unique().numel() > 256
    six = torch.rand(6, 10, 12)
    assert torch.equal(RA.color(six, 0.1), six)
    assert torch.equal(RA.color(six[:1], 0.1), six[:1])


def test_curia_defaults_without_input_channels():
    from glovita.configs.model import CuriaEncoderConfig

    config = CuriaEncoderConfig()
    assert getattr(config, "input_channels", None) is None or config.input_channels >= 1
    d = resolve_encoder_preprocessing_defaults(config)
    assert d.mean == (0.0,) and d.std == (1.0,)
