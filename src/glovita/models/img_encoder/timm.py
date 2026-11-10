from __future__ import annotations

import timm
import torch
import torch.nn as nn

from glovita.models.img_encoder.common import parameters_to_buffers


def _first_tensor(features):
    if isinstance(features, (list, tuple)):
        features = features[0]
    if isinstance(features, dict):
        for key in ("x", "features", "last_hidden_state"):
            if key in features:
                features = features[key]
                break
    if not isinstance(features, torch.Tensor):
        raise TypeError(f"Unsupported timm feature output type: {type(features)!r}")
    return features


def _probe_input_size(model: nn.Module) -> tuple[int, int]:
    patch_embed = getattr(model, "patch_embed", None)
    img_size = getattr(patch_embed, "img_size", None)
    if img_size is not None:
        return tuple(int(v) for v in (img_size if isinstance(img_size, (tuple, list)) else (img_size, img_size)))
    input_size = (getattr(model, "pretrained_cfg", None) or {}).get("input_size", (3, 224, 224))
    return int(input_size[-2]), int(input_size[-1])


class _ProbeStep(nn.Module):
    """forward_features or forward_head of a timm model as a module forward, for torch.func.functional_call."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, head: bool) -> torch.Tensor:
        if head:
            pooled = self.model.forward_head(x, pre_logits=True)
            return pooled[0] if isinstance(pooled, (tuple, list)) else pooled
        return _first_tensor(self.model.forward_features(x))


def _probe_outputs(model: nn.Module, input_channels: int, device: torch.device) -> dict:
    """Shapes of forward_features / forward_head and the parameters each leaves without a gradient.

    On the meta device this costs no compute and no memory (the model's weights are swapped for meta tensors).
    """
    step = _ProbeStep(model)
    named_params = [(name, p) for name, p in step.named_parameters() if p.requires_grad]
    params = {name: torch.empty_like(p, device=device).requires_grad_() for name, p in named_params}
    buffers = {name: b.to(device) for name, b in step.named_buffers()}
    tensors = {**params, **buffers}
    x = torch.zeros(1, input_channels, *_probe_input_size(model), device=device)

    def unused(output: torch.Tensor) -> list[str]:
        if not params:
            return []
        grads = torch.autograd.grad(output.float().sum(), list(params.values()), retain_graph=True, allow_unused=True)
        return [name.removeprefix("model.") for name, grad in zip(params, grads) if grad is None]

    with torch.enable_grad():
        features = torch.func.functional_call(step, tensors, (x, False))
        result = {"features_shape": tuple(features.shape), "features_unused": unused(features)}
        if features.ndim == 3 and not result["features_unused"]:
            return result
        if not hasattr(model, "forward_head"):
            raise ValueError(f"timm model {type(model).__name__} has no forward_head to pool its features.")
        pooled = torch.func.functional_call(step, tensors, (features, True))
        result.update(pooled_shape=tuple(pooled.shape), pooled_unused=unused(pooled))
        return result


def _probe(model: nn.Module, input_channels: int) -> dict:
    """Run forward_features (and, if needed, forward_head) once on a dummy image and record the output format.

    Returns whether forward_features already yields usable tokens, the feature dim and the parameters
    that the chosen forward path never uses (they would break DDP with find_unused_parameters=False).
    Token outputs are kept for glovita's token aggregation, unless the model has its own trainable
    pooling (attention pool, fc_norm after pooling): then its pretrained head pools.
    """
    was_training = model.training
    model.eval()
    try:
        try:
            outputs = _probe_outputs(model, input_channels, torch.device("meta"))
        except Exception:  # ops without meta support: probe with real (zero) inputs
            outputs = _probe_outputs(model, input_channels, next(model.parameters(), torch.empty(0)).device)
    finally:
        model.train(was_training)
    if "pooled_shape" not in outputs:
        return {"tokens": True, "dim": int(outputs["features_shape"][-1]), "unused": []}
    if len(outputs["pooled_shape"]) != 2:
        raise ValueError(
            f"timm model {type(model).__name__} returns unpooled features {outputs['pooled_shape']} from forward_head; "
            "do not set model_kwargs global_pool='' (glovita needs pooled features or tokens)."
        )
    return {"tokens": False, "dim": int(outputs["pooled_shape"][-1]), "unused": outputs["pooled_unused"]}


class TimmEncoder(nn.Module):
    """timm image encoder.

    Models whose `forward_features` returns tokens (ViT, DeiT, Mixer, ...) return the token sequence
    (B, N, D) for glovita's feature aggregation; `num_prefix_tokens` is the number of class, distillation
    and register tokens before the patch tokens (0: no class token). All other models (CNNs, Swin,
    MaxViT, PVT, ViTs with an attention pool or fc_norm head) return their pretrained pooled pre-logits
    features (B, D) from `forward_head(..., pre_logits=True)`.
    """

    def __init__(
        self,
        type: str,
        pretrained: bool,
        input_channels: int,
        model_kwargs: dict | None = None,
    ):
        super().__init__()
        build_kwargs = dict(model_kwargs or {})
        build_kwargs["pretrained"] = pretrained
        build_kwargs["in_chans"] = input_channels
        build_kwargs["num_classes"] = 0
        self.model = timm.create_model(
            type,
            **build_kwargs,
        )
        probe = _probe(self.model, input_channels)
        self.features_are_tokens = probe["tokens"]
        self.output_dim = probe["dim"]
        self.num_prefix_tokens = int(getattr(self.model, "num_prefix_tokens", 0)) if self.features_are_tokens else 0
        # parameters the forward never uses (e.g. heads of the other pooling modes) would stall DDP
        parameters_to_buffers(self.model, probe["unused"])

    def forward_features(self, x):
        features = _first_tensor(self.model.forward_features(x))
        if self.features_are_tokens:
            return features
        pooled = self.model.forward_head(features, pre_logits=True)
        return pooled[0] if isinstance(pooled, (tuple, list)) else pooled
