"""Backbone structure lookup shared by the PEFT methods.

The methods do not keep per-architecture tables. Transformer blocks and their sublayers are found
by structure: a block is a module with a pre-attention norm, an attention module, a pre-MLP norm
and an MLP (or the split ``intermediate``/``output`` MLP of transformers < 5 ViTs). The linear
layers of the attention and the MLP are then classified by their names (q/k/v, fused qkv, output
projection; MLP inputs, gated pairs, output). The attribute names below are hints covering timm
(ViT, Eva/EVA-02, Swin, ...), the torch-hub DINOv2/DINOv3, Hugging Face (ViT, ViTMAE, DINOv2 incl.
Curia, DINOv3; both the transformers 4 and 5 naming), torchvision ViT and the
dynamic-network-architectures PRIMUS; a new family only needs its names added here.

Generic target names (used by the LoRA-family configs) map to roles in every block:

    attn.q_proj / attn.k_proj / attn.v_proj  -> the q/k/v projection (the fused qkv where q/k/v are fused)
    attn.proj                                -> the attention output projection
    mlp.fc1                                  -> every MLP input projection (fc1, or both halves of a gated MLP)
    mlp.fc1_g / mlp.fc1_x                    -> gate / value input of a gated MLP with separate projections
                                                (the single fc1 otherwise)
    mlp.fc2                                  -> the MLP output projection

Any other name is a raw module name inside a block, matched as a suffix (e.g. ``attn.qkv``,
``attention.query``, ``mlp.up_proj``).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Iterable, Optional

import torch
import torch.nn as nn

NORM1_NAMES = ("norm1", "layernorm_before", "ln_1", "input_layernorm", "attention_norm")
NORM2_NAMES = ("norm2", "layernorm_after", "ln_2", "post_attention_layernorm", "ffn_norm")
ATTN_NAMES = ("attn", "attention", "self_attention", "self_attn")
MLP_NAMES = ("mlp", "ffn", "feed_forward")
LS1_NAMES = ("ls1", "layer_scale1", "layer_scale_1")
LS2_NAMES = ("ls2", "layer_scale2", "layer_scale_2")
# Applied after a layer-scale *parameter* (Eva/PRIMUS gamma_1/gamma_2), so their output is the scaled branch.
DROP_PATH1_NAMES = ("drop_path1",)
DROP_PATH2_NAMES = ("drop_path2",)

QKV_LEAVES = ("qkv", "query_key_value", "qkv_proj", "in_proj")
Q_LEAVES = ("q_proj", "query", "q")
K_LEAVES = ("k_proj", "key", "k")
V_LEAVES = ("v_proj", "value", "v")
GATE_LEAVES = ("fc1_g", "gate_proj", "w1")
VALUE_LEAVES = ("fc1_x", "up_proj", "w2")

GENERIC_TARGETS = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc1_g", "mlp.fc1_x", "mlp.fc2")

NORM_TYPES = (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._NormBase) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())


@dataclass
class BlockLayout:
    """Paths (relative to the block) of the sublayers of one transformer block."""
    norm1: str
    norm2: str
    attn: str
    mlp: Optional[str]                  # None for the split intermediate/output MLP of transformers < 5
    proj: Optional[str] = None          # attention output projection
    qkv: Optional[str] = None           # fused q/k/v projection
    q: Optional[str] = None
    k: Optional[str] = None
    v: Optional[str] = None
    fc1: tuple = ()                     # MLP input projection(s), in registration order
    fc2: Optional[str] = None
    gate: Optional[str] = None          # separate gate / value inputs of a gated MLP
    value: Optional[str] = None
    attn_anchor: Optional[str] = None   # module whose output is the (layer-scaled) attention branch
    mlp_anchor: Optional[str] = None    # module whose output is the (layer-scaled) MLP branch
    linears: dict = field(default_factory=dict)  # every linear in attention + MLP: rel path -> module

    def attn_projections(self) -> list[tuple[str, str]]:
        """(key, path) of the q/k/v projections: one fused entry or three separate ones."""
        if self.qkv is not None:
            return [("qkv", self.qkv)]
        return [(key, path) for key, path in (("q", self.q), ("k", self.k), ("v", self.v)) if path is not None]

    def mlp_inputs(self) -> list[tuple[str, str]]:
        """(key, path) of the MLP input projections; keys stay "fc1" for one input, "fc1_g"/"fc1_x" style otherwise."""
        if len(self.fc1) == 1:
            return [("fc1", self.fc1[0])]
        keys = []
        for path in self.fc1:
            leaf = path.rsplit(".", 1)[-1]
            keys.append((leaf if leaf.startswith("fc1") else f"fc1_{leaf}", path))
        return keys

    def sublayers(self, include_norms: bool) -> list[tuple[str, str]]:
        """(key, path) of the sublayers adapted by the hook-based methods (SSF, DiffFit, RepAdapter, FacT)."""
        out = [("norm1", self.norm1)] if include_norms else []
        out += self.attn_projections()
        if self.proj is not None:
            out.append(("proj", self.proj))
        if include_norms:
            out.append(("norm2", self.norm2))
        out += self.mlp_inputs()
        out.append(("fc2", self.fc2))
        return out


def get_module(module: nn.Module, name: str) -> nn.Module:
    """Traverse a module hierarchy by dot-separated name and return the submodule."""
    current = module
    for attr in name.split("."):
        if attr in current._modules:
            current = current._modules[attr]
        else:
            current = getattr(current, attr)
    return current


def _first_child(module: nn.Module, names: Iterable[str]) -> Optional[str]:
    for name in names:
        if isinstance(module._modules.get(name), nn.Module):
            return name
    return None


def _linears(module: nn.Module, prefix: str) -> dict:
    return {f"{prefix}.{name}" if name else prefix: mod for name, mod in module.named_modules() if isinstance(mod, nn.Linear)}


def _leaf(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def block_layout(block: nn.Module) -> Optional[BlockLayout]:
    """Describe *block* if it is a transformer block (attention + MLP sublayers), else None."""
    norm1 = _first_child(block, NORM1_NAMES)
    norm2 = _first_child(block, NORM2_NAMES)
    attn = _first_child(block, ATTN_NAMES)
    if norm1 is None or norm2 is None or attn is None:
        return None

    mlp = _first_child(block, MLP_NAMES)
    if mlp is not None:
        mlp_linears = _linears(block._modules[mlp], mlp)
        mlp_anchor = mlp
    elif "intermediate" in block._modules and "output" in block._modules:  # transformers < 5 ViT / BERT style
        mlp_linears = {**_linears(block._modules["intermediate"], "intermediate"), **_linears(block._modules["output"], "output")}
        mlp_anchor = "output.dropout" if isinstance(getattr(block._modules["output"], "dropout", None), nn.Module) else None
    else:
        return None
    if len(mlp_linears) < 2:
        return None

    attn_module = block._modules[attn]
    attn_linears = {} if isinstance(attn_module, nn.MultiheadAttention) else _linears(attn_module, attn)
    if not attn_linears and not isinstance(attn_module, nn.MultiheadAttention):
        return None

    layout = BlockLayout(norm1=norm1, norm2=norm2, attn=attn, mlp=mlp)
    rest = []
    for path in attn_linears:
        leaf = _leaf(path)
        if leaf in QKV_LEAVES and layout.qkv is None:
            layout.qkv = path
        elif leaf in Q_LEAVES and layout.q is None:
            layout.q = path
        elif leaf in K_LEAVES and layout.k is None:
            layout.k = path
        elif leaf in V_LEAVES and layout.v is None:
            layout.v = path
        else:
            rest.append(path)
    layout.proj = rest[-1] if rest else None

    mlp_paths = list(mlp_linears)
    layout.fc2 = mlp_paths[-1]
    layout.fc1 = tuple(mlp_paths[:-1])
    if len(layout.fc1) >= 2:
        layout.gate = next((p for p in layout.fc1 if _leaf(p) in GATE_LEAVES), layout.fc1[0])
        layout.value = next((p for p in layout.fc1 if _leaf(p) in VALUE_LEAVES and p != layout.gate), layout.fc1[1])
    layout.linears = {**attn_linears, **mlp_linears}

    # The attention / MLP branch as added to the residual stream: after a layer-scale module, after
    # drop_path when the scale is a parameter (Eva gamma), else the sublayer output itself.
    layout.attn_anchor = _first_child(block, LS1_NAMES) or _first_child(block, DROP_PATH1_NAMES) or attn
    layout.mlp_anchor = _first_child(block, LS2_NAMES) or _first_child(block, DROP_PATH2_NAMES) or mlp_anchor
    return layout


def find_blocks(backbone: nn.Module) -> list[tuple[str, nn.Module, BlockLayout]]:
    """All transformer blocks of *backbone* in registration (= execution) order: (name, block, layout)."""
    found = []
    inside = None
    for name, module in backbone.named_modules():
        if inside is not None and (name == inside or name.startswith(inside + ".")):
            continue
        layout = block_layout(module)
        if layout is not None:
            found.append((name, module, layout))
            inside = name
    return found


def require_blocks(backbone: nn.Module, method: str) -> list[tuple[str, nn.Module, BlockLayout]]:
    blocks = find_blocks(backbone)
    if not blocks:
        raise ValueError(
            f"PEFT method {method!r} needs a transformer backbone (blocks with attention and MLP), but "
            f"{type(backbone).__name__} has none. Methods for any backbone, including CNNs: "
            f"{', '.join(sorted(ANY_BACKBONE_METHODS))}."
        )
    return blocks


# Methods that only freeze/unfreeze existing parameters and so work on any backbone (CNNs included).
ANY_BACKBONE_METHODS = {"linear_probing", "full_finetuning", "bitfit", "ln_tuning", "gps"}


def _role_paths(layout: BlockLayout, name: str) -> Optional[list[str]]:
    """Block-relative paths of a generic target name; [] if the role does not exist in this block."""
    one = lambda path: [path] if path is not None else []  # noqa: E731
    if name in ("attn.q_proj", "attn.k_proj", "attn.v_proj"):
        if layout.qkv is not None:
            return [layout.qkv]
        return one({"attn.q_proj": layout.q, "attn.k_proj": layout.k, "attn.v_proj": layout.v}[name])
    if name == "attn.proj":
        return one(layout.proj)
    if name == "mlp.fc1":
        return list(layout.fc1)
    if name == "mlp.fc1_g":
        return [layout.gate] if layout.gate is not None else list(layout.fc1)
    if name == "mlp.fc1_x":
        return [layout.value] if layout.value is not None else list(layout.fc1)
    if name == "mlp.fc2":
        return one(layout.fc2)
    return None


def resolve_target_modules(backbone: nn.Module, names, method: str = "peft") -> list[str]:
    """Full module names (from the backbone root) of the target names in every transformer block.

    Generic names (see the module docstring) map to roles; any other name is a raw module name
    matched as a suffix of the block-relative module names. A generic role missing from this
    architecture (e.g. separate q/k/v in nn.MultiheadAttention) is skipped with a warning; a name
    that matches nothing raises.
    """
    blocks = require_blocks(backbone, method)
    resolved, missing_roles = [], []
    for name in names:
        hits = []
        for block_name, block, layout in blocks:
            rel_paths = _role_paths(layout, name)
            if rel_paths is None:  # raw module name
                rel_paths = [rel for rel, _ in block.named_modules() if rel and (rel == name or rel.endswith("." + name))]
            hits.extend(f"{block_name}.{rel}" if block_name else rel for rel in rel_paths)
        if hits:
            resolved.extend(hits)
        elif name in GENERIC_TARGETS:
            missing_roles.append(name)
        else:
            example = blocks[0][2]
            raise ValueError(
                f"{method}: target module {name!r} matches no module in the transformer blocks of "
                f"{type(backbone).__name__}. Use the generic names {', '.join(GENERIC_TARGETS)} or module names of a "
                f"block, e.g. {', '.join(example.linears)}."
            )
    if missing_roles:
        warnings.warn(f"{method}: {type(backbone).__name__} has no {', '.join(missing_roles)}; skipped.")
    if not resolved:
        raise ValueError(f"{method}: no target modules found in {type(backbone).__name__} for {list(names)}.")
    return list(dict.fromkeys(resolved))


def route_linears_through_modules(backbone: nn.Module) -> None:
    """Make attention modules call their projection modules instead of using the weights directly.

    timm Eva / EVA-02 attention with a fused qkv and separate q/v biases computes
    ``F.linear(x, qkv.weight, cat(q_bias, k_bias, v_bias))``, bypassing ``qkv.forward``, so hooks
    and peft wrappers on ``qkv`` would never run. Its ``qkv_bias_separate`` path, ``qkv(x) + bias``,
    is numerically the same and calls the module.
    """
    for module in backbone.modules():
        if (
            isinstance(getattr(module, "qkv", None), nn.Linear)
            and module.qkv.bias is None
            and isinstance(getattr(module, "q_bias", None), torch.Tensor)
            and getattr(module, "qkv_bias_separate", None) is False
        ):
            module.qkv_bias_separate = True


# ---------------------------------------------------------------------------
# Token layout: patch grid and prefix tokens
# ---------------------------------------------------------------------------

def find_patch_embed_conv(backbone: nn.Module) -> Optional[nn.Module]:
    """The convolution that embeds the patches (its output is [B, C, *grid]); None if there is none."""
    convs = [(n, m) for n, m in backbone.named_modules() if isinstance(m, (nn.Conv2d, nn.Conv3d))]
    for name, module in convs:
        if "patch" in name or "down_projection" in name or name.endswith("conv_proj"):
            return module
    return convs[0][1] if convs else None


def declared_num_prefix_tokens(model: nn.Module) -> Optional[int]:
    """Number of CLS/register/distillation tokens in front of the patch tokens *inside the blocks*.

    Read from the backbone: timm ``num_prefix_tokens``, PRIMUS ``register_tokens``, Hugging Face
    embeddings (CLS, distillation and register tokens), torch-hub DINOv2/DINOv3 (CLS +
    ``num_register_tokens`` / ``n_storage_tokens``). None if the backbone declares nothing; callers
    then infer it from the patch grid. The encoder's own ``num_prefix_tokens`` describes its
    *output* (e.g. hub DINOv2 drops the registers, PRIMUS all prefix tokens) and is not used.
    """
    backbone = unwrap_peft(getattr(model, "model", model))
    value = getattr(backbone, "num_prefix_tokens", None)
    if isinstance(value, int):
        return value
    register_tokens = getattr(backbone, "register_tokens", None)
    if isinstance(register_tokens, torch.Tensor) and hasattr(backbone, "eva"):  # PRIMUS
        return int(register_tokens.shape[1])
    embeddings = getattr(backbone, "embeddings", None)
    if hasattr(backbone, "config") and isinstance(embeddings, nn.Module):  # Hugging Face ViT-style
        if not isinstance(getattr(embeddings, "cls_token", None), torch.Tensor):
            return 0
        count = 1 + isinstance(getattr(embeddings, "distillation_token", None), torch.Tensor)
        register_tokens = getattr(embeddings, "register_tokens", None)
        if isinstance(register_tokens, torch.Tensor):
            count += int(register_tokens.shape[1])
        return count
    if isinstance(getattr(backbone, "cls_token", None), torch.Tensor):  # torch-hub DINOv2 / DINOv3
        for attr in ("num_register_tokens", "n_storage_tokens"):
            if isinstance(getattr(backbone, attr, None), int):
                return 1 + getattr(backbone, attr)
    return None


def attach_grid_recorder(backbone: nn.Module) -> SimpleNamespace:
    """Record the patch grid of every forward from the patch-embedding convolution; ctx.grid is a tuple."""
    conv = find_patch_embed_conv(backbone)
    if conv is None:
        raise ValueError(f"{type(backbone).__name__}: no patch-embedding convolution found to read the token grid from.")
    ctx = SimpleNamespace(grid=None)

    def _hook(_module, _inputs, output):
        ctx.grid = tuple(output.shape[2:])

    conv.register_forward_hook(_hook)
    return ctx


# ---------------------------------------------------------------------------
# Shared freezing helpers
# ---------------------------------------------------------------------------

def unwrap_peft(backbone: nn.Module) -> nn.Module:
    """The plain backbone inside a Hugging Face PEFT wrapper (PeftModel -> tuner -> model)."""
    if hasattr(backbone, "peft_config") and hasattr(backbone, "base_model"):
        backbone = backbone.base_model
    if hasattr(backbone, "peft_config") and hasattr(backbone, "model"):
        backbone = backbone.model
    return backbone


def head_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters of the classification head of a ComposedModel (by module, never by name)."""
    head = getattr(model, "cls_head", None)
    if head is None:
        head = getattr(model, "head", None)
    return list(head.parameters()) if isinstance(head, nn.Module) else []


def unfreeze_head(model: nn.Module) -> None:
    for param in head_parameters(model):
        param.requires_grad = True


def freeze_backbone(model: nn.Module) -> None:
    """Freeze the backbone (``model.model``) and any other parameters of the encoder wrapper."""
    modules = [getattr(model, "model", model)]
    if isinstance(getattr(model, "encoder", None), nn.Module):
        modules.append(model.encoder)
    for module in modules:
        for param in module.parameters():
            param.requires_grad = False


def is_bias(param_name: str) -> bool:
    """Bias vectors (``bias``, ``q_bias``, ...), not learned bias tables such as ``relative_position_bias_table``."""
    leaf = param_name.rsplit(".", 1)[-1]
    return leaf == "bias" or leaf.endswith("_bias")


def unused_parameters(backbone: nn.Module) -> list[nn.Parameter]:
    """Backbone parameters that never take part in a classification forward pass.

    Mask tokens (only used for masked-image modelling) and the Hugging Face pooler (its output is
    not used; glovita reads ``last_hidden_state``). Trainable unused parameters break DDP.
    """
    backbone = unwrap_peft(backbone)
    params = [p for n, p in backbone.named_parameters() if n.rsplit(".", 1)[-1] == "mask_token"]
    pooler = getattr(backbone, "pooler", None)
    if isinstance(pooler, nn.Module) and hasattr(backbone, "config"):
        params.extend(pooler.parameters())
    return params
