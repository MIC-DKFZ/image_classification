"""Conservative LRP for end-to-end networks, computed as gradient x input on a locally linearised network.

Inside `conservative_lrp(model)` the forward pass is unchanged, but the backward pass treats the parts
of the network that are not linear in the input as constants, following the conservative rules of
Ali et al. (ICML 2022) that AttnLRP (Achtibat et al., ICML 2024) builds on:

- attention (AH-rule): the attention weights are held constant, so relevance flows through the values only;
- normalisation (LN-rule): LayerNorm (channels-last and channels-first variants such as ConvNeXt's
  LayerNorm2d), RMSNorm, GroupNorm and InstanceNorm divide by a constant;
- element-wise activations (identity rule): GELU, SiLU, Mish, Hardswish, ELU, Softplus, Tanh, ... (torch, timm
  and Hugging Face classes) act as a constant per-element gain;
- gates (gate rule): sigmoid-type modules (squeeze-and-excitation gates in EfficientNet, MobileNetV3, ...)
  are held constant like attention weights, so relevance flows through the gated features only;
- gated products such as SwiGLU (uniform rule, timm and Hugging Face DINOv2): the product splits its
  relevance half and half.

ReLU-type activations and linear, convolution and pooling layers need no change: gradient x input is
LRP-0 for them. With these rules `(x * grad).sum()` equals the explained score up to the share that
the biases (and other constants such as absolute position embeddings) absorb; `rule_check` measures
this on the model with its constants zeroed.

Every patched module is checked once per `conservative_lrp` block: if its rule does not reproduce the
module's own output (e.g. a LayerNorm subclass that normalises other axes), the module keeps its own
forward and is reported, so a rule can never change the prediction. Modules without a rule are reported
too (`report["unhandled"]`), as are attention modules that do not go through
`F.scaled_dot_product_attention` (`report["attention_calls"] == 0`).

Attention is computed with `F.scaled_dot_product_attention` on detached queries and keys, which keeps
the memory-efficient kernels: timm attention modules are switched to that path, Hugging Face models are
asked for the `sdpa` implementation, and head sizes that the efficient kernels reject (e.g. 66) are
zero-padded, which leaves the result unchanged.
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

_BLOCK_LISTS = ("blocks", "layer", "layers")  # transformer block lists of timm/DNA and Hugging Face models
_ACTIVATION_MODULES = ("torch.nn.modules.activation", "timm.layers.activations", "transformers.activations")
# piecewise linear without a bias (gradient x input is already exact) or not element-wise
_NO_IDENTITY_RULE = {
    "relu", "relu6", "leakyrelu", "prelu", "rrelu", "hardtanh", "threshold", "identity",
    "softmax", "softmin", "logsoftmax", "softmax2d", "multiheadattention", "glu", "hardshrink", "softshrink", "tanhshrink",
}
_CHANNELS_FIRST_NORMS = {"layernorm2d", "layernorm3d", "layernormnd", "layernormchannelsfirst"}
# leaf modules that are linear (or ReLU-like) in their input and need no rule
_LINEAR_LEAVES = (
    nn.Linear, nn.Identity, nn.Flatten, nn.Unflatten, nn.Embedding, nn.Upsample, nn.PixelShuffle, nn.PixelUnshuffle,
    nn.modules.conv._ConvNd, nn.modules.batchnorm._BatchNorm, nn.modules.dropout._DropoutNd,
    nn.modules.pooling._AvgPoolNd, nn.modules.pooling._AdaptiveAvgPoolNd, nn.modules.pooling._MaxPoolNd,
    nn.modules.pooling._AdaptiveMaxPoolNd, nn.modules.padding._ConstantPadNd, nn.modules.padding._ReflectionPadNd,
    nn.modules.padding._ReplicationPadNd, nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.PReLU, nn.Hardtanh,
)
_LINEAR_NAME_PARTS = (
    "layerscale", "droppath", "dropout", "stochasticdepth", "identity", "rotary", "rope", "posembed", "permute", "avgpool", "maxpool",
)


# ---------------------------------------------------------------------------
# rules (each is installed as the module's forward; `self._glovita_forward` is the original)


def _ah_attention(sdpa, detach: bool = True, counter: dict | None = None):
    def attention(query, key, value, *args, scale=None, **kwargs):
        if counter is not None:
            counter["attention_calls"] = counter.get("attention_calls", 0) + 1
        dim = query.shape[-1]
        pad = (-dim) % 8
        if detach:
            query, key = query.detach(), key.detach()
        if pad:
            query, key, value = (F.pad(t, (0, pad)) for t in (query, key, value))
        out = sdpa(query, key, value, *args, scale=scale if scale is not None else 1.0 / math.sqrt(dim), **kwargs)
        return out[..., :dim] if pad else out

    return attention


def _out_dtype(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # normalisation layers run in fp32 under autocast, as the original ones do
    return out if torch.is_autocast_enabled() else out.to(x.dtype)


def _layer_norm(self, x):
    dims = tuple(range(-len(self.normalized_shape), 0))
    xf = x.float()
    mean = xf.mean(dim=dims, keepdim=True)
    std = torch.sqrt(xf.var(dim=dims, keepdim=True, unbiased=False) + self.eps).detach()
    out = (xf - mean) / std
    if getattr(self, "weight", None) is not None:
        out = out * self.weight
    if getattr(self, "bias", None) is not None:
        out = out + self.bias
    return _out_dtype(out, x)


def _layer_norm_channels_first(self, x):
    """LayerNorm over the channel axis of (B, C, *spatial) (ConvNeXt LayerNorm2d, DNA LayerNormNd, ...)."""
    xf = x.float()
    mean = xf.mean(dim=1, keepdim=True)
    std = torch.sqrt(xf.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
    out = (xf - mean) / std
    view = (1, -1) + (1,) * (x.ndim - 2)
    if getattr(self, "weight", None) is not None:
        out = out * self.weight.view(view)
    if getattr(self, "bias", None) is not None:
        out = out + self.bias.view(view)
    return _out_dtype(out, x)


def _rms_norm(self, x):
    dims = tuple(range(-len(self.normalized_shape), 0))
    xf = x.float()
    eps = self.eps if self.eps is not None else torch.finfo(x.dtype).eps
    out = xf / torch.sqrt(xf.pow(2).mean(dim=dims, keepdim=True) + eps).detach()
    return _out_dtype(out * self.weight if self.weight is not None else out, x)


def _group_norm(self, x):
    shape = x.shape
    grouped = x.float().reshape(shape[0], self.num_groups, -1)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = torch.sqrt(grouped.var(dim=-1, keepdim=True, unbiased=False) + self.eps).detach()
    out = ((grouped - mean) / std).reshape(shape)
    if self.affine:
        view = (1, -1) + (1,) * (x.ndim - 2)
        out = out * self.weight.view(view) + self.bias.view(view)
    return _out_dtype(out, x)


def _instance_norm(self, x):
    if not self.training and self.track_running_stats:
        return self._glovita_forward(x)  # running statistics: already affine in x
    dims = tuple(range(2, x.ndim))
    xf = x.float()
    mean = xf.mean(dim=dims, keepdim=True)
    std = torch.sqrt(xf.var(dim=dims, keepdim=True, unbiased=False) + self.eps).detach()
    out = (xf - mean) / std
    if self.affine:
        view = (1, -1) + (1,) * (x.ndim - 2)
        out = out * self.weight.view(view) + self.bias.view(view)
    return _out_dtype(out, x)


def _gain(activation, x):
    """The identity rule as a function: activation(x) with its per-element gain held constant."""
    out = activation(x)
    small = x.abs() < 1e-6
    return x * torch.where(small, torch.full_like(x, 0.5), out / torch.where(small, torch.ones_like(x), x)).detach()


def _identity_rule(self, x):
    return _gain(self._glovita_forward, x)


def _gate_rule(self, x):
    return self._glovita_forward(x).detach()


def _half_product(a, b):
    return 0.5 * (a * b.detach() + a.detach() * b)


def _dinov2_swiglu(self, x):
    """Hugging Face DINOv2 SwiGLU FFN (gate_proj/up_proj/down_proj, or the older weights_in/weights_out layout)."""
    if hasattr(self, "gate_proj"):
        return self.down_proj(_half_product(self.act_fn(self.gate_proj(x)), self.up_proj(x)))
    x1, x2 = self.weights_in(x).chunk(2, dim=-1)
    return self.weights_out(_half_product(_gain(F.silu, x1), x2))


def _swiglu(self, x):
    gate, value = self.act(self.fc1_g(x)), self.fc1_x(x)
    return self.drop2(self.fc2(self.norm(self.drop1(_half_product(gate, value)))))


def _glu_mlp(self, x):
    x1, x2 = self.fc1(x).chunk(2, dim=self.chunk_dim)
    x = _half_product(x1, self.act(x2)) if self.gate_last else _half_product(self.act(x1), x2)
    return self.drop2(self.fc2(self.norm(self.drop1(x))))


def _rule_for(module: nn.Module):
    """The rule of a module, or None if it needs none (or none is known)."""
    from timm.layers.mlp import GluMlp, SwiGLU

    name = type(module).__name__.lower()
    if name in _CHANNELS_FIRST_NORMS or getattr(module, "data_format", None) == "channels_first":
        return _layer_norm_channels_first if hasattr(module, "eps") else None
    if isinstance(module, nn.LayerNorm) or (name.endswith("layernorm") and hasattr(module, "normalized_shape")):
        return _layer_norm
    if hasattr(nn, "RMSNorm") and isinstance(module, nn.RMSNorm):
        return _rms_norm
    if isinstance(module, nn.GroupNorm):
        return _group_norm
    if isinstance(module, nn.modules.instancenorm._InstanceNorm):
        return _instance_norm
    if type(module).__name__ == "Dinov2SwiGLUFFN":
        return _dinov2_swiglu
    if isinstance(module, SwiGLU):
        return _swiglu
    if isinstance(module, GluMlp):
        return _glu_mlp
    if type(module).__module__.startswith(_ACTIVATION_MODULES) or isinstance(module, (nn.GELU, nn.SiLU)):
        if "sigmoid" in name:
            return _gate_rule
        if name not in _NO_IDENTITY_RULE:
            return _identity_rule
    return None


def _needs_no_rule(module: nn.Module) -> bool:
    name = type(module).__name__.lower()
    return isinstance(module, _LINEAR_LEAVES) or any(part in name for part in _LINEAR_NAME_PARTS)


def _checked(rule, report: dict):
    """The rule, compared once with the module's own forward; on a mismatch the module keeps its forward."""

    def forward(self, *args, **kwargs):
        if getattr(self, "_glovita_fallback", False):
            return self._glovita_forward(*args, **kwargs)
        if getattr(self, "_glovita_checked", False):
            return rule(self, *args, **kwargs)
        try:
            out = rule(self, *args, **kwargs)
        except (RuntimeError, ValueError, TypeError, AttributeError, IndexError):  # the rule does not fit this module
            self._glovita_checked = self._glovita_fallback = True
            report.setdefault("fallback", set()).add(type(self).__name__)
            return self._glovita_forward(*args, **kwargs)
        if not getattr(self, "_glovita_checked", False):
            self._glovita_checked = True
            with torch.no_grad():
                reference = self._glovita_forward(*args, **kwargs)
            half = out.dtype in (torch.float16, torch.bfloat16) or reference.dtype in (torch.float16, torch.bfloat16)
            tolerance = 3e-2 if half else 1e-3
            same = out.shape == reference.shape and float((out.detach().float() - reference.float()).abs().max()) <= tolerance * (
                float(reference.float().abs().max()) + 1e-6
            )
            if not same:
                self._glovita_fallback = True
                report.setdefault("fallback", set()).add(type(self).__name__)
                return self._glovita_forward(*args, **kwargs) if torch.is_grad_enabled() else reference
        return out

    return forward


def _checkpointed(forward):
    def wrapped(*args, **kwargs):
        return checkpoint(forward, *args, use_reentrant=False, **kwargs)

    return wrapped


def _patch_forward(module: nn.Module, new_forward, restore: list) -> None:
    had_own = "forward" in module.__dict__
    old = module.__dict__.get("forward")
    inplace = getattr(module, "inplace", None)
    if inplace:  # the rules and their check read the module input after the original forward
        module.inplace = False
    module._glovita_forward = module.forward
    module.forward = new_forward.__get__(module)
    restore.append((module, had_own, old, inplace))


def _unpatch(restore: list) -> None:
    for module, had_own, old, inplace in reversed(restore):
        if had_own:
            module.forward = old
        else:
            del module.forward
        if inplace:
            module.inplace = inplace
        for attribute in ("_glovita_forward", "_glovita_checked", "_glovita_fallback"):
            module.__dict__.pop(attribute, None)


def autocast_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """auto: bf16 on GPUs with native bf16 (Ampere and newer), fp16 on older GPUs (efficient attention kernels), fp32 on CPU."""
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "auto":
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.bfloat16 if precision == "bf16" else torch.float16


def prefer_sdpa(model: nn.Module) -> None:
    """Ask Hugging Face models for the `sdpa` attention implementation (the AH-rule acts on it)."""
    for module in model.modules():
        config = getattr(module, "config", None)
        if not hasattr(module, "set_attn_implementation") or getattr(config, "_attn_implementation", "sdpa") == "sdpa":
            continue
        try:
            module.set_attn_implementation("sdpa")
        except (ValueError, ImportError, AttributeError, NotImplementedError):
            pass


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


def _attention_modules(model: nn.Module) -> list[str]:
    names = set()
    for module in model.modules():
        name = type(module).__name__
        if ("Attention" in name or name.endswith("Attn")) and any(isinstance(m, nn.Linear) for m in module.children()):
            names.add(name)
    return sorted(names)


@contextlib.contextmanager
def conservative_lrp(model: nn.Module, grad_checkpointing: bool = True, rules: bool = True, report: dict | None = None):
    """Apply the conservative rules to `model` (and `F.scaled_dot_product_attention`) for the duration of the block.

    `grad_checkpointing` recomputes the members of every `blocks`/`layer`/`layers` ModuleList (transformer blocks) in the
    backward pass, so the input gradient of a large 3D ViT fits on one GPU. `rules=False` keeps the true
    gradients (for integrated gradients) and only applies the memory measures. `report` (a dict) receives the
    module types without a rule (`unhandled`), those whose rule did not reproduce their output and kept their
    own forward (`fallback`), the attention module types (`attention_modules`) and the number of
    `scaled_dot_product_attention` calls (`attention_calls`).
    """
    report = report if report is not None else {}
    restore: list = []
    checkpoint_restore: list = []
    fused: list = []
    hooks: list = []
    try:
        if rules:
            prefer_sdpa(model)
            report.setdefault("unhandled", set())
            report["attention_modules"] = _attention_modules(model)
        for module in model.modules():
            if rules:
                rule = _rule_for(module)
                if rule is not None:
                    _patch_forward(module, _checked(rule, report), restore)
                elif not list(module.children()) and not _needs_no_rule(module):
                    # reported only if it runs (models often hold unused modules, e.g. a softmax beside fused attention)
                    hooks.append(module.register_forward_pre_hook(lambda m, args: report["unhandled"].add(type(m).__name__)))
            if hasattr(module, "fused_attn"):
                fused.append((module, module.fused_attn))
                module.fused_attn = True
        if grad_checkpointing:
            for name, module in model.named_modules():
                if name.split(".")[-1] in _BLOCK_LISTS and isinstance(module, nn.ModuleList):
                    for block in module:
                        checkpoint_restore.append((block, "forward" in block.__dict__, block.__dict__.get("forward")))
                        block.forward = _checkpointed(block.forward)
        sdpa = F.scaled_dot_product_attention
        report["attention_calls"] = 0
        F.scaled_dot_product_attention = _ah_attention(sdpa, detach=rules, counter=report)
        try:
            yield model
        finally:
            F.scaled_dot_product_attention = sdpa
    finally:
        # undo in the reverse order of patching: checkpoint wrappers first, then the rules
        for block, had_own, old in reversed(checkpoint_restore):
            if had_own:
                block.forward = old
            else:
                del block.forward
        _unpatch(restore)
        for hook in hooks:
            hook.remove()
        for module, value in fused:
            module.fused_attn = value


def rule_warnings(report: dict) -> list[str]:
    """Human-readable warnings from a `conservative_lrp` report."""
    warnings = []
    if report.get("fallback"):
        warnings.append(f"LRP rules did not fit {', '.join(sorted(report['fallback']))}: these modules kept their own forward (not conservative)")
    if report.get("unhandled"):
        warnings.append(f"no LRP rule for {', '.join(sorted(report['unhandled']))}: relevance may not be conservative there")
    if report.get("attention_modules") and report.get("attention_calls", 0) == 0:
        warnings.append(
            f"attention modules ({', '.join(report['attention_modules'])}) do not use F.scaled_dot_product_attention: the AH-rule is not applied"
        )
    return warnings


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


_CONSTANT_NAMES = ("pos_embed", "position_embedding", "cls_token", "reg_token", "register_token", "mask_token", "absolute_pos")


@contextlib.contextmanager
def zeroed_constants(*modules: nn.Module):
    """Temporarily zero every bias, BatchNorm running mean and position/class/register token of `modules`."""
    saved = []
    with torch.no_grad():
        for module in modules:
            for name, tensor in list(module.named_parameters()) + list(module.named_buffers()):
                leaf = name.split(".")[-1]
                if leaf.endswith("bias") or leaf == "running_mean" or any(c in name for c in _CONSTANT_NAMES):
                    if tensor.is_floating_point():
                        saved.append((tensor, tensor.detach().clone()))
                        tensor.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for tensor, value in saved:
                tensor.copy_(value)


def _input_gradient(model, x, target, autocast_dtype, grad_checkpointing, rules, report=None) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.detach().float().requires_grad_()
    with conservative_lrp(model, grad_checkpointing, rules, report):
        with torch.autocast(x.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            logits = model(x)
        score = (logits.float() * target.to(x.device)).sum()
        (grad,) = torch.autograd.grad(score, x)
    return grad.detach(), logits.detach().float()


def input_relevance(model: nn.Module, x: torch.Tensor, target: torch.Tensor, autocast_dtype: torch.dtype | None = None,
                    grad_checkpointing: bool = True, report: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Conservative LRP of `target @ logits` for one input (1, C, *spatial): returns (relevance (C, *spatial), logits (K,))."""
    with _frozen(model):
        grad, logits = _input_gradient(model, x, target, autocast_dtype, grad_checkpointing, rules=True, report=report)
    return (x.float() * grad)[0], logits[0]


def rule_check(model: nn.Module, x: torch.Tensor, target: torch.Tensor, autocast_dtype: torch.dtype | None = None,
               grad_checkpointing: bool = True) -> dict:
    """Do the rules cover `model`? LRP on the model with its constants zeroed must sum to the score.

    Returns the ratio sum(relevance) / score (1 if every non-linearity is covered), the warnings of the
    rule report and the score (a ratio of a score near 0 is not meaningful).
    """
    report: dict = {}
    with zeroed_constants(model):
        relevance, logits = input_relevance(model, x, target, autocast_dtype, grad_checkpointing, report)
    score = float((logits * target.to(logits)).sum())
    return {"ratio": float(relevance.sum()) / score if score != 0 else math.nan, "score": score, "warnings": rule_warnings(report)}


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
