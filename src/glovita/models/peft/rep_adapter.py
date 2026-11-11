"""RepAdapter (Luo et al. 2023, arXiv 2302.08106), following the official implementation
(github.com/luogen1996/RepAdapter, ``repadapter.py``).

Each adapter is a purely linear bottleneck with an identity path,

    x' = x + s * B(dropout(A x))

with A a dense projection d -> bottleneck (Xavier-uniform weight, zero bias), B a grouped projection
bottleneck -> d (``groups`` groups, zero weight and bias, so the adapter starts as the identity), dropout 0.1
on the bottleneck and a fixed scale ``s`` (a hyperparameter, tuned per dataset in the paper; the official
configs use e.g. 0.1 for CIFAR-100). There is no activation and no normalisation.

Placement ("repblock", the official default): one adapter after the pre-attention norm (input of the
attention) and one after the pre-MLP norm (input of the MLP) of every transformer block; "repattn" uses the
attention adapter only. The adapters act on the norm outputs through forward hooks, which works for every
block family found by ``glovita.models.peft.arch``.

Because the adapter is linear, ``merge_rep_adapters`` folds it into the following input projections
(q/k/v or fused qkv, and the MLP input projection(s)) after training: W' = W M, b' = W c + b with
M = I + s * B_dense A and c = s * (B_dense a + b_B), giving the backbone's cost at inference.

Paper: https://arxiv.org/abs/2302.08106
"""
from __future__ import annotations

import torch
import torch.nn as nn

from glovita.models.peft.arch import freeze_backbone, get_module, require_blocks, unfreeze_head

PLACEMENTS = ("block", "attn")


class RepAdapterModule(nn.Module):
    """x + scale * B(dropout(A x)) over the last axis; A dense, B grouped (official ``RepAdapter``)."""

    def __init__(self, dim: int, bottleneck: int = 8, groups: int = 2, scale: float = 1.0, dropout: float = 0.1):
        super().__init__()
        if bottleneck % groups or dim % groups:
            raise ValueError(f"RepAdapter: groups={groups} must divide the bottleneck ({bottleneck}) and the width ({dim}).")
        self.dim, self.bottleneck, self.groups, self.scale = int(dim), int(bottleneck), int(groups), float(scale)
        self.conv_A = nn.Linear(dim, bottleneck)  # official: Conv1d(dim, bottleneck, 1, groups=1)
        self.conv_B = nn.Conv1d(bottleneck, dim, 1, groups=groups)
        self.dropout = nn.Dropout(dropout)
        # saved with the model: a merged model must not apply the adapter again after loading
        self.register_buffer("is_merged", torch.zeros((), dtype=torch.bool))
        nn.init.xavier_uniform_(self.conv_A.weight)
        nn.init.zeros_(self.conv_A.bias)
        nn.init.zeros_(self.conv_B.weight)
        nn.init.zeros_(self.conv_B.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if bool(self.is_merged):
            return x
        h = self.dropout(self.conv_A(x))
        out = self.conv_B(h.reshape(-1, self.bottleneck, 1)).reshape(*x.shape[:-1], self.dim)
        return x + out * self.scale

    def dense_B(self) -> torch.Tensor:
        """B as a dense (dim, bottleneck) matrix (block diagonal over the groups)."""
        weight = self.conv_B.weight.squeeze(-1)  # (dim, bottleneck / groups)
        out_per, in_per = self.dim // self.groups, self.bottleneck // self.groups
        dense = weight.new_zeros(self.dim, self.bottleneck)
        for g in range(self.groups):
            dense[g * out_per:(g + 1) * out_per, g * in_per:(g + 1) * in_per] = weight[g * out_per:(g + 1) * out_per]
        return dense

    def affine(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(M, c) with adapter(x) = M x + c (dropout off)."""
        dense_b = self.dense_B()
        eye = torch.eye(self.dim, dtype=dense_b.dtype, device=dense_b.device)
        return eye + self.scale * dense_b @ self.conv_A.weight, self.scale * (dense_b @ self.conv_A.bias + self.conv_B.bias)


class RepAdapter:
    """Official RepAdapter on every transformer block (see the module docstring); backbone frozen, head trained."""

    def __init__(
        self,
        repadapter_bottleneck: int = 8,
        repadapter_groups: int = 2,
        repadapter_scale: float = 1.0,
        repadapter_dropout: float = 0.1,
        repadapter_placement: str = "block",
        *args, **kwargs,
    ):
        adapters = attach_rep_adapters(
            self.model,
            bottleneck=repadapter_bottleneck,
            groups=repadapter_groups,
            scale=repadapter_scale,
            dropout=repadapter_dropout,
            placement=repadapter_placement,
        )
        freeze_backbone(self)
        for adapter in adapters:
            for param in adapter.parameters():
                param.requires_grad = True
        unfreeze_head(self)


def _norm_width(norm: nn.Module) -> int:
    for attr in ("normalized_shape", "num_features", "num_channels"):
        value = getattr(norm, attr, None)
        if value is not None:
            return int(value[-1] if isinstance(value, (tuple, list)) else value)
    weight = getattr(norm, "weight", None)
    if weight is not None:
        return int(weight.shape[-1])
    raise ValueError(f"RepAdapter: cannot tell the width of {type(norm).__name__}")


def attach_rep_adapters(
    model: nn.Module,
    bottleneck: int = 8,
    groups: int = 2,
    scale: float = 1.0,
    dropout: float = 0.1,
    placement: str = "block",
) -> list[RepAdapterModule]:
    """Add the adapters after norm1 (and norm2 for placement "block") of every block; returns them."""
    if placement not in PLACEMENTS:
        raise ValueError(f"repadapter_placement must be one of {PLACEMENTS}, got {placement!r}")
    adapters = []
    for _, blk, layout in require_blocks(model, "rep_adapter"):
        sites = [("adapter_attn", layout.norm1)] + ([("adapter_mlp", layout.norm2)] if placement == "block" else [])
        for name, norm_path in sites:
            norm = get_module(blk, norm_path)
            adapter = RepAdapterModule(_norm_width(norm), bottleneck, groups, scale, dropout)
            setattr(blk, name, adapter)  # registers in blk._modules (saved with the model)
            norm.register_forward_hook(_make_hook(adapter))
            adapters.append(adapter)
    return adapters


def _make_hook(adapter: RepAdapterModule):
    def hook(module, inputs, output):
        return adapter(output)
    return hook


@torch.no_grad()
def merge_rep_adapters(model: nn.Module) -> int:
    """Fold every RepAdapter into the linear layers that read its output; returns the number merged.

    The attention adapter is folded into q/k/v (or the fused qkv), the MLP adapter into the MLP input
    projection(s). Afterwards the adapters are identities (``is_merged``), so the model computes the same
    function (in eval mode) at the backbone's cost. Blocks whose attention has no separate linear input
    projections (e.g. ``nn.MultiheadAttention``) keep their attention adapter. Projections without a bias get one
    (the folded offset), so a merged state dict loads into a model that was merged as well.
    """
    merged = 0
    for _, blk, layout in require_blocks(getattr(model, "model", model), "rep_adapter"):
        for name, targets in (("adapter_attn", [p for _, p in layout.attn_projections()]),
                              ("adapter_mlp", [p for _, p in layout.mlp_inputs()])):
            adapter = blk._modules.get(name)
            if not isinstance(adapter, RepAdapterModule) or bool(adapter.is_merged) or not targets:
                continue
            linears = [get_module(blk, path) for path in targets]
            if not all(isinstance(lin, nn.Linear) for lin in linears):
                continue
            matrix, offset = adapter.affine()
            for lin in linears:
                weight = lin.weight.float()
                bias = lin.bias.float() if lin.bias is not None else torch.zeros(lin.out_features, device=weight.device)
                new_bias = weight @ offset.float() + bias
                lin.weight.copy_((weight @ matrix.float()).to(lin.weight.dtype))
                if lin.bias is None:
                    lin.bias = nn.Parameter(new_bias.to(lin.weight.dtype), requires_grad=lin.weight.requires_grad)
                else:
                    lin.bias.copy_(new_bias.to(lin.bias.dtype))
            adapter.is_merged.fill_(True)
            merged += 1
    return merged
