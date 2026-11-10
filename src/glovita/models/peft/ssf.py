import torch
import torch.nn as nn

from glovita.models.peft.arch import freeze_backbone, get_module, require_blocks, unfreeze_head


class SSF:
    """
    Scale & Shift Features (SSF, NeurIPS 2022).

    Learns a per-channel scale γ and shift β applied after each key operation
    in every transformer block:  SSF(x) = γ ⊙ x + β
    (after norm1, the q/k/v or fused qkv projection, the attention output projection,
    norm2, the MLP input projection(s) and the MLP output projection).

    All backbone parameters are frozen; only SSF parameters and the head
    are trained. SSF parameters can be merged into preceding linear/norm
    weights at inference for zero overhead.

    Paper: https://arxiv.org/abs/2210.08823
    """

    def __init__(self, *args, **kwargs):
        layers = attach_ssf_with_hooks(self.model)
        freeze_backbone(self)
        for layer in layers:
            for param in layer.parameters():
                param.requires_grad = True
        unfreeze_head(self)


class SSFLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.shift = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.shift


def output_dim(module: nn.Module) -> int:
    """Channel count of the output of a linear or normalization layer."""
    if isinstance(module, nn.Linear):
        return module.out_features
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 1:
        return weight.shape[0]
    ns = getattr(module, "normalized_shape", None)
    if ns is not None:
        return ns[-1] if isinstance(ns, (list, tuple)) else int(ns)
    raise TypeError(f"Cannot infer the output dim of {type(module).__name__}")


def _make_output_hook(layer: nn.Module):
    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (layer(output[0]),) + output[1:]
        return layer(output)
    return hook


def attach_ssf_with_hooks(model: nn.Module) -> list[SSFLayer]:
    layers = []
    for _, blk, layout in require_blocks(model, "ssf"):
        for key, path in layout.sublayers(include_norms=True):
            submod = get_module(blk, path)
            layer = SSFLayer(output_dim(submod))
            setattr(blk, f"ssf_{key}", layer)  # registered on the block, so it is part of the state dict
            submod.register_forward_hook(_make_output_hook(layer))
            layers.append(layer)
    return layers
