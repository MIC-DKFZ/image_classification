"""Conservative LRP for end-to-end networks, computed as gradient x input on a locally linearised network.

Inside `conservative_lrp(model)` the forward pass is unchanged, but the backward pass treats the parts
of the network that are not linear in the input as constants, following the conservative rules of
Ali et al. (ICML 2022) that AttnLRP (Achtibat et al., ICML 2024) builds on:

- attention (AH-rule): the attention weights are held constant, so relevance flows through the values only;
- normalisation (LN-rule): LayerNorm / RMSNorm / GroupNorm / InstanceNorm divide by a constant;
- element-wise activations (identity rule): GELU / SiLU (torch and Hugging Face classes) act as a constant
  per-element gain;
- gated products such as SwiGLU (uniform rule, timm and Hugging Face DINOv2): the product splits its
  relevance half and half.

ReLU-type activations and linear, convolution and pooling layers need no change: gradient x input is
LRP-0 for them. With these rules `(x * grad).sum()` equals the explained score up to the share that
the biases (and other constants such as absolute position embeddings) absorb.

Attention is computed with `F.scaled_dot_product_attention` on detached queries and keys, which keeps
the memory-efficient kernels: timm attention modules are switched to that path, and head sizes that
the efficient kernels reject (e.g. 66) are zero-padded, which leaves the result unchanged. Models
that compute attention without that function or without timm modules are not covered by the AH-rule.
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

_NORMS = (nn.LayerNorm, nn.GroupNorm, nn.modules.instancenorm._InstanceNorm)
_BLOCK_LISTS = ("blocks", "layer", "layers")  # transformer block lists of timm/DNA and Hugging Face models
_ACTIVATIONS = (nn.GELU, nn.SiLU)


def _ah_attention(sdpa, detach: bool = True):
    def attention(query, key, value, *args, scale=None, **kwargs):
        dim = query.shape[-1]
        pad = (-dim) % 8
        if detach:
            query, key = query.detach(), key.detach()
        if pad:
            query, key, value = (F.pad(t, (0, pad)) for t in (query, key, value))
        out = sdpa(query, key, value, *args, scale=scale if scale is not None else 1.0 / math.sqrt(dim), **kwargs)
        return out[..., :dim] if pad else out

    return attention


def _layer_norm(self, x):
    dims = tuple(range(-len(self.normalized_shape), 0))
    mean = x.mean(dim=dims, keepdim=True)
    std = torch.sqrt(x.var(dim=dims, keepdim=True, unbiased=False) + self.eps).detach()
    out = (x - mean) / std
    if self.weight is not None:
        out = out * self.weight
    if getattr(self, "bias", None) is not None:
        out = out + self.bias
    return out


def _rms_norm(self, x):
    dims = tuple(range(-len(self.normalized_shape), 0))
    eps = self.eps if self.eps is not None else torch.finfo(x.dtype).eps
    out = x / torch.sqrt(x.pow(2).mean(dim=dims, keepdim=True) + eps).detach()
    return out * self.weight if self.weight is not None else out


def _group_norm(self, x):
    shape = x.shape
    grouped = x.reshape(shape[0], self.num_groups, -1)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = torch.sqrt(grouped.var(dim=-1, keepdim=True, unbiased=False) + self.eps).detach()
    out = ((grouped - mean) / std).reshape(shape)
    if self.affine:
        view = (1, -1) + (1,) * (x.ndim - 2)
        out = out * self.weight.view(view) + self.bias.view(view)
    return out


def _instance_norm(self, x):
    if not self.training and self.track_running_stats:
        return self._glovita_forward(x)  # running statistics: already affine in x
    dims = tuple(range(2, x.ndim))
    mean = x.mean(dim=dims, keepdim=True)
    std = torch.sqrt(x.var(dim=dims, keepdim=True, unbiased=False) + self.eps).detach()
    out = (x - mean) / std
    if self.affine:
        view = (1, -1) + (1,) * (x.ndim - 2)
        out = out * self.weight.view(view) + self.bias.view(view)
    return out


def _identity_rule(self, x):
    out = self._glovita_forward(x)
    small = x.abs() < 1e-6
    gain = torch.where(small, torch.full_like(x, 0.5), out / torch.where(small, torch.ones_like(x), x))
    return x * gain.detach()


def _half_product(a, b):
    return 0.5 * (a * b.detach() + a.detach() * b)


def _gain(activation, x):
    """The identity rule as a function: activation(x) with its per-element gain held constant."""
    out = activation(x)
    small = x.abs() < 1e-6
    return x * torch.where(small, torch.full_like(x, 0.5), out / torch.where(small, torch.ones_like(x), x)).detach()


def _dinov2_swiglu(self, x):
    """Hugging Face DINOv2 SwiGLU FFN (gate_proj/up_proj/down_proj, or the older weights_in/weights_out layout)."""
    if hasattr(self, "gate_proj"):
        return self.down_proj(_half_product(self.act_fn(self.gate_proj(x)), self.up_proj(x)))
    x1, x2 = self.weights_in(x).chunk(2, dim=-1)
    return self.weights_out(_half_product(_gain(F.silu, x1), x2))


def _is_hf_activation(module: nn.Module) -> bool:
    return type(module).__module__.startswith("transformers.activations")


def _swiglu(self, x):
    gate, value = self.act(self.fc1_g(x)), self.fc1_x(x)
    return self.drop2(self.fc2(self.norm(self.drop1(_half_product(gate, value)))))


def _glu_mlp(self, x):
    x1, x2 = self.fc1(x).chunk(2, dim=self.chunk_dim)
    x = _half_product(x1, self.act(x2)) if self.gate_last else _half_product(self.act(x1), x2)
    return self.drop2(self.fc2(self.norm(self.drop1(x))))


def _checkpointed(forward):
    def wrapped(*args, **kwargs):
        return checkpoint(forward, *args, use_reentrant=False, **kwargs)

    return wrapped


def _patch_forward(module: nn.Module, new_forward, restore: list) -> None:
    had_own = "forward" in module.__dict__
    old = module.__dict__.get("forward")
    module._glovita_forward = module.forward
    module.forward = new_forward.__get__(module)
    restore.append((module, had_own, old))


def autocast_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """auto: bf16 on GPUs with native bf16 (Ampere and newer), fp16 on older GPUs (efficient attention kernels), fp32 on CPU."""
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "auto":
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.bfloat16 if precision == "bf16" else torch.float16


@contextlib.contextmanager
def efficient_attention():
    """Zero-pad attention head sizes that the memory-efficient SDPA kernels reject (e.g. 66), for every forward pass.

    Without it such models fall back to the math kernel, which materialises the full attention matrix
    (11 GiB for PRIMUS-X at 192^3). The result is unchanged.
    """
    sdpa = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _ah_attention(sdpa, detach=False)
    try:
        yield
    finally:
        F.scaled_dot_product_attention = sdpa


@contextlib.contextmanager
def conservative_lrp(model: nn.Module, grad_checkpointing: bool = True, rules: bool = True):
    """Apply the conservative rules to `model` (and `F.scaled_dot_product_attention`) for the duration of the block.

    `grad_checkpointing` recomputes the members of every `blocks`/`layer`/`layers` ModuleList (transformer blocks) in the
    backward pass, so the input gradient of a large 3D ViT fits on one GPU. `rules=False` keeps the true
    gradients (for integrated gradients) and only applies the memory measures.
    """
    from timm.layers.mlp import GluMlp, SwiGLU

    restore: list = []
    fused: list = []
    try:
        for module in model.modules():
            if not rules:
                pass
            elif isinstance(module, nn.LayerNorm):
                _patch_forward(module, _layer_norm, restore)
            elif hasattr(nn, "RMSNorm") and isinstance(module, nn.RMSNorm):
                _patch_forward(module, _rms_norm, restore)
            elif isinstance(module, nn.GroupNorm):
                _patch_forward(module, _group_norm, restore)
            elif isinstance(module, nn.modules.instancenorm._InstanceNorm):
                _patch_forward(module, _instance_norm, restore)
            elif isinstance(module, _ACTIVATIONS) or _is_hf_activation(module):
                _patch_forward(module, _identity_rule, restore)
            elif type(module).__name__ == "Dinov2SwiGLUFFN":
                _patch_forward(module, _dinov2_swiglu, restore)
            elif isinstance(module, SwiGLU):
                _patch_forward(module, _swiglu, restore)
            elif isinstance(module, GluMlp):
                _patch_forward(module, _glu_mlp, restore)
            if hasattr(module, "fused_attn"):
                fused.append((module, module.fused_attn))
                module.fused_attn = True
        if grad_checkpointing:
            for name, module in model.named_modules():
                if name.split(".")[-1] in _BLOCK_LISTS and isinstance(module, nn.ModuleList):
                    for block in module:
                        block._glovita_checkpoint_forward = block.__dict__.get("forward")
                        block.forward = _checkpointed(block.forward)
        sdpa = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = _ah_attention(sdpa, detach=rules)
        try:
            yield model
        finally:
            F.scaled_dot_product_attention = sdpa
    finally:
        for module, had_own, old in reversed(restore):
            if had_own:
                module.forward = old
            else:
                del module.forward
            del module._glovita_forward
        for module, value in fused:
            module.fused_attn = value
        if grad_checkpointing:
            for name, module in model.named_modules():
                if name.split(".")[-1] in _BLOCK_LISTS and isinstance(module, nn.ModuleList):
                    for block in module:
                        if hasattr(block, "_glovita_checkpoint_forward"):
                            old = block._glovita_checkpoint_forward
                            if old is None:
                                del block.forward
                            else:
                                block.forward = old
                            del block._glovita_checkpoint_forward


@contextlib.contextmanager
def _frozen(model: nn.Module):
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in params:
            p.requires_grad_(True)


def _input_gradient(model, x, target, autocast_dtype, grad_checkpointing, rules) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.detach().float().requires_grad_()
    with conservative_lrp(model, grad_checkpointing, rules):
        with torch.autocast(x.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            logits = model(x)
        score = (logits.float() * target.to(x.device)).sum()
        (grad,) = torch.autograd.grad(score, x)
    return grad.detach(), logits.detach().float()


def input_relevance(model: nn.Module, x: torch.Tensor, target: torch.Tensor, autocast_dtype: torch.dtype | None = None,
                    grad_checkpointing: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Conservative LRP of `target @ logits` for one input (1, C, *spatial): returns (relevance (C, *spatial), logits (K,))."""
    with _frozen(model):
        grad, logits = _input_gradient(model, x, target, autocast_dtype, grad_checkpointing, rules=True)
    return (x.float() * grad)[0], logits[0]


def integrated_gradients(model: nn.Module, x: torch.Tensor, target: torch.Tensor, steps: int, autocast_dtype: torch.dtype | None = None,
                         grad_checkpointing: bool = True, baseline: float = 0.0) -> torch.Tensor:
    """Integrated gradients of `target @ logits` from a constant baseline (midpoint rule): (C, *spatial)."""
    x = x.detach().float()
    reference = torch.full_like(x, baseline)
    total = torch.zeros_like(x)
    with _frozen(model):
        for k in range(steps):
            alpha = (k + 0.5) / steps
            grad, _ = _input_gradient(model, reference + alpha * (x - reference), target, autocast_dtype, grad_checkpointing, rules=False)
            total += grad
    return ((x - reference) * total / steps)[0]
