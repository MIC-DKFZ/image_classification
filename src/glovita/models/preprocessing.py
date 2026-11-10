from __future__ import annotations

from dataclasses import dataclass
import logging
import re

from glovita.augmentation.policies.metadata import mark_encoder_default

_logger = logging.getLogger(__name__)

from glovita.configs.model import (
    CuriaEncoderConfig,
    Dinov2EncoderConfig,
    Dinov3EncoderConfig,
    EncoderConfig,
    nnFoundationEncoderConfig,
    PytorchvideoEncoderConfig,
    PrecomputedEncoderConfig,
    PrimusEncoderConfig,
    TimmEncoderConfig,
    TorchvisionVideoEncoderConfig,
    TorchvisionEncoderConfig,
    TransformerEncoderConfig,
)


@dataclass(frozen=True)
class PreprocessingDefaults:
    """Augmentation defaults derived from an encoder.

    `patch_size` is the 3D crop/input shape of 3D encoders (Primus,
    nnFoundation) and is passed to the augmentation policies. `token_patch_size`
    is the 2D token patch of ViT-style encoders; it is metadata only and never
    reaches the policies (it is not a crop shape).
    """

    image_size: int | None = None
    resize_size: int | None = None
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    patch_size: tuple[int, ...] | None = None
    token_patch_size: tuple[int, int] | None = None

    def as_kwargs(self) -> dict:
        """Augmentation kwargs, tagged as encoder defaults (explicit settings rank higher)."""
        return {
            "image_size": mark_encoder_default(self.image_size),
            "resize_size": mark_encoder_default(self.resize_size),
            "mean": mark_encoder_default(self.mean),
            "std": mark_encoder_default(self.std),
            "patch_size": mark_encoder_default(self.patch_size),
        }


def _safe_tuple(value) -> tuple | None:
    if value is None:
        return None
    if isinstance(value, int):
        return (value,)
    return tuple(value)


def _safe_int(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        return _safe_int(value[0])
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_2d_patch(value) -> tuple[int, int] | None:
    """Normalize an int, 1-tuple or 2+-tuple patch size to a 2D (h, w) tuple."""
    patch_size = _safe_tuple(value)
    if not patch_size:
        return None
    if len(patch_size) == 1:
        return (int(patch_size[0]), int(patch_size[0]))
    return tuple(int(v) for v in patch_size[-2:])


def fit_stats_to_channels(stats, num_channels: int | None) -> tuple[float, ...] | None:
    """Fit per-channel normalization stats to `num_channels`.

    Matching counts are kept, a single value is repeated, and any other count
    (e.g. RGB statistics for a 1-channel or a 4+-channel encoder) is replaced by
    the average of the given values for every channel.
    """
    stats = _safe_tuple(stats)
    if stats is None or not num_channels:
        return stats
    stats = tuple(float(v) for v in stats)
    if len(stats) == num_channels:
        return stats
    if len(stats) == 1:
        return stats * num_channels
    return (sum(stats) / len(stats),) * num_channels


def _extract_patch_size_from_name(name: str) -> tuple[int, int] | None:
    # "vit_base_patch16_224", "dinov2_vitb14_reg", "dinov3_vit7b16", "dinov3_vith16plus"
    match = re.search(r"patch(\d+)", name)
    if match is None:
        match = re.search(r"vit(?:\d*[a-z]+)?(\d+)", name)
    if match is None:
        match = re.search(r"(?:^|[_-])p(\d+)(?:[_-]|$)", name)
    if match is None:
        return None
    patch = int(match.group(1))
    return (patch, patch)


def _infer_timm_patch_size(model) -> tuple[int, int] | None:
    patch_embed = getattr(model, "patch_embed", None)
    if patch_embed is None:
        return None
    patch_size = getattr(patch_embed, "patch_size", None)
    if patch_size is None and hasattr(patch_embed, "proj"):
        patch_size = getattr(patch_embed.proj, "kernel_size", None)
    return _as_2d_patch(patch_size)


def _infer_transformers_patch_size(config) -> tuple[int, int] | None:
    """Token patch size from a transformers model config (or a model with `.config`)."""
    config = getattr(config, "config", config)
    if config is None:
        return None
    for attr in ("patch_size", "encoder_stride"):
        patch_size = _as_2d_patch(getattr(config, attr, None))
        if patch_size is not None:
            return patch_size
    vision_config = getattr(config, "vision_config", None)
    if vision_config is not None:
        return _as_2d_patch(getattr(vision_config, "patch_size", None))
    return None


def _infer_transformers_patch_size_from_processor(processor) -> tuple[int, int] | None:
    return _as_2d_patch(getattr(processor, "patch_size", None))


def _size_field(size, key: str):
    """Read `key` from an int, dict or transformers SizeDict (transformers 4 and 5)."""
    if size is None:
        return None
    if isinstance(size, (int, float)):
        return int(size)
    value = None
    try:
        value = size[key]
    except (KeyError, TypeError, AttributeError, IndexError):
        value = None
    if value is None:
        value = getattr(size, key, None)
    return _safe_int(value)


def _hf_processor_sizes(processor) -> tuple[int | None, int | None]:
    """(image_size, resize_size) of a Hugging Face image processor."""
    size = getattr(processor, "size", None)
    crop_size = getattr(processor, "crop_size", None)
    do_center_crop = getattr(processor, "do_center_crop", crop_size is not None)
    crop = _size_field(crop_size, "height") if do_center_crop and crop_size is not None else None
    height = _size_field(size, "height")
    shortest_edge = _size_field(size, "shortest_edge")
    image_size = crop or height or shortest_edge
    resize_size = shortest_edge or height or image_size
    if image_size is not None and resize_size is not None:
        resize_size = max(resize_size, image_size)
    return image_size, resize_size


def _create_timm_model(name: str, model_kwargs: dict, input_channels: int):
    """Instantiate a timm model without weights, on the meta device when possible."""
    import timm
    import torch

    kwargs = {"pretrained": False, "num_classes": 0, "in_chans": input_channels, **model_kwargs}
    try:
        with torch.device("meta"):
            return timm.create_model(name, **kwargs)
    except Exception:
        return timm.create_model(name, **kwargs)


def resolve_encoder_preprocessing_defaults(encoder_config: EncoderConfig) -> PreprocessingDefaults:
    if isinstance(encoder_config, TimmEncoderConfig):
        try:
            from timm.data import resolve_model_data_config

            model_kwargs = dict(encoder_config.model_kwargs)
            channels = encoder_config.input_channels
            model = _create_timm_model(encoder_config.type, model_kwargs, channels)
            data_cfg = resolve_model_data_config(model=model)
            input_size = _safe_tuple(model_kwargs.get("img_size")) or _safe_tuple(data_cfg.get("input_size"))
            image_size = int(input_size[-1]) if input_size is not None else None
            crop_pct = float(data_cfg.get("crop_pct", 1.0) or 1.0)
            resize_size = int(round(image_size / crop_pct)) if image_size is not None and crop_pct > 0 else None
            pretrained = encoder_config.pretrained
            return PreprocessingDefaults(
                image_size=image_size,
                resize_size=resize_size,
                # without pretrained weights the pretraining statistics mean nothing
                mean=fit_stats_to_channels(data_cfg.get("mean"), channels) if pretrained else None,
                std=fit_stats_to_channels(data_cfg.get("std"), channels) if pretrained else None,
                token_patch_size=_infer_timm_patch_size(model),
            )
        except Exception as exc:
            _logger.warning(
                "Could not resolve timm preprocessing defaults for %r: %s. "
                "Augmentation will use no encoder-derived defaults.",
                encoder_config.type, exc,
            )
            return PreprocessingDefaults()

    if isinstance(encoder_config, TorchvisionEncoderConfig) and encoder_config.pretrained:
        try:
            import torchvision.models as tvm

            weights = tvm.get_model_weights(encoder_config.type).DEFAULT
            transforms = weights.transforms()
            crop_size = getattr(transforms, "crop_size", None)
            resize_size = getattr(transforms, "resize_size", None)
            mean = getattr(transforms, "mean", None)
            std = getattr(transforms, "std", None)
            crop_size = _safe_int(crop_size)
            resize_size = _safe_int(resize_size)
            model_image_size = _safe_int(encoder_config.model_kwargs.get("image_size"))
            if model_image_size is not None and crop_size:
                # e.g. vit_b_16(image_size=384): keep the weights' resize/crop ratio
                resize_size = int(round(model_image_size * (resize_size or crop_size) / crop_size))
                crop_size = model_image_size
            import torch

            try:
                with torch.device("meta"):
                    model = tvm.get_model(encoder_config.type, weights=None)
            except Exception:
                model = tvm.get_model(encoder_config.type, weights=None)
            token_patch_size = None
            if hasattr(model, "patch_size"):
                token_patch_size = _as_2d_patch(getattr(model, "patch_size"))
            elif hasattr(model, "conv_proj"):
                token_patch_size = _as_2d_patch(getattr(model.conv_proj, "kernel_size", None))
            channels = encoder_config.input_channels
            return PreprocessingDefaults(
                image_size=crop_size,
                resize_size=resize_size,
                mean=fit_stats_to_channels(mean, channels),
                std=fit_stats_to_channels(std, channels),
                token_patch_size=token_patch_size,
            )
        except Exception as exc:
            _logger.warning(
                "Could not resolve torchvision preprocessing defaults for %r: %s. "
                "Augmentation will use no encoder-derived defaults.",
                encoder_config.type, exc,
            )
            return PreprocessingDefaults()

    if isinstance(encoder_config, TorchvisionVideoEncoderConfig) and encoder_config.pretrained:
        try:
            import torchvision.models.video as tvv

            weights = tvv.get_model_weights(encoder_config.type).DEFAULT
            transforms = weights.transforms()
            crop_size = getattr(transforms, "crop_size", None)
            resize_size = getattr(transforms, "resize_size", None)
            mean = getattr(transforms, "mean", None)
            std = getattr(transforms, "std", None)
            crop_size = crop_size[-1] if isinstance(crop_size, (list, tuple)) else crop_size
            resize_size = resize_size[-1] if isinstance(resize_size, (list, tuple)) else resize_size
            return PreprocessingDefaults(
                image_size=int(crop_size) if crop_size is not None else None,
                resize_size=int(resize_size) if resize_size is not None else None,
                mean=_safe_tuple(mean),
                std=_safe_tuple(std),
            )
        except Exception as exc:
            _logger.warning(
                "Could not resolve torchvision-video preprocessing defaults for %r: %s. "
                "Augmentation will use no encoder-derived defaults.",
                encoder_config.type, exc,
            )
            return PreprocessingDefaults()

    if isinstance(encoder_config, PytorchvideoEncoderConfig):
        return PreprocessingDefaults()

    if isinstance(encoder_config, TransformerEncoderConfig) and encoder_config.pretrained:
        try:
            from transformers import AutoConfig, AutoImageProcessor

            processor = AutoImageProcessor.from_pretrained(encoder_config.type)
            image_size, resize_size = _hf_processor_sizes(processor)
            token_patch_size = _infer_transformers_patch_size_from_processor(processor)
            if token_patch_size is None:
                token_patch_size = _infer_transformers_patch_size(AutoConfig.from_pretrained(encoder_config.type))
            channels = encoder_config.input_channels
            return PreprocessingDefaults(
                image_size=image_size,
                resize_size=resize_size,
                mean=fit_stats_to_channels(getattr(processor, "image_mean", None), channels),
                std=fit_stats_to_channels(getattr(processor, "image_std", None), channels),
                token_patch_size=token_patch_size,
            )
        except Exception as exc:
            _logger.warning(
                "Could not resolve transformer preprocessing defaults for %r: %s. "
                "Augmentation will use no encoder-derived defaults.",
                encoder_config.type, exc,
            )
            return PreprocessingDefaults()

    if isinstance(encoder_config, (Dinov2EncoderConfig, Dinov3EncoderConfig)):
        channels = encoder_config.input_channels
        return PreprocessingDefaults(
            mean=fit_stats_to_channels((0.485, 0.456, 0.406), channels),
            std=fit_stats_to_channels((0.229, 0.224, 0.225), channels),
            token_patch_size=_extract_patch_size_from_name(encoder_config.type),
        )

    if isinstance(encoder_config, CuriaEncoderConfig):
        # Curia z-scores every image itself, so the policies must not apply fixed
        # (ImageNet) statistics: mean 0 / std 1 only scales 8-bit input to [0, 1].
        return PreprocessingDefaults(
            image_size=512,
            resize_size=512,
            mean=(0.0,),
            std=(1.0,),
            token_patch_size=(16, 16),
        )

    if isinstance(encoder_config, PrimusEncoderConfig):
        return PreprocessingDefaults(
            patch_size=tuple(int(v) for v in encoder_config.input_shape),
        )

    if isinstance(encoder_config, nnFoundationEncoderConfig):
        if encoder_config.input_shape is not None:
            return PreprocessingDefaults(patch_size=tuple(int(v) for v in encoder_config.input_shape))

        from glovita.models.img_encoder.nnfoundation import load_nnfoundation_checkpoint

        plan = load_nnfoundation_checkpoint(encoder_config.checkpoint_path)["nnssl_adaptation_plan"]
        return PreprocessingDefaults(
            patch_size=tuple(int(v) for v in plan["recommended_downstream_patchsize"]),
        )

    if isinstance(encoder_config, PrecomputedEncoderConfig):
        return PreprocessingDefaults()

    return PreprocessingDefaults()
