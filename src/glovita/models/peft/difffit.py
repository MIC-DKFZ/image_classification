import torch
import torch.nn as nn

from glovita.models.peft.arch import freeze_backbone, get_module, is_bias, require_blocks, unfreeze_head
from glovita.models.peft.ssf import _make_output_hook, output_dim


class DiffFit:
    """
    DiffFit (ICCV 2023): BitFit + per-channel learnable scale γ on sublayer outputs.

    Two complementary components:
      • Bias tuning  — all bias terms of the backbone kept trainable (same as BitFit).
      • Scale tuning — a per-channel scale γ (init=1) is applied after each key
                       sublayer output via a forward hook: output = γ ⊙ output.

    Together these add slightly more capacity than BitFit alone while remaining
    far below LoRA / adapter methods in parameter count. The scale component
    can be merged into the preceding linear weight at inference (zero overhead).

    Paper: https://arxiv.org/abs/2304.06648
    """

    def __init__(self, *args, **kwargs):
        layers = attach_difffit_with_hooks(self.model)
        freeze_backbone(self)
        for name, param in self.model.named_parameters():
            if is_bias(name):
                param.requires_grad = True
        for layer in layers:
            for param in layer.parameters():
                param.requires_grad = True
        unfreeze_head(self)


class DiffFitScaleLayer(nn.Module):
    """Per-channel scale γ initialized to 1 (identity). No shift."""

    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


def attach_difffit_with_hooks(model: nn.Module) -> list[DiffFitScaleLayer]:
    layers = []
    for _, blk, layout in require_blocks(model, "difffit"):
        for key, path in layout.sublayers(include_norms=True):
            submod = get_module(blk, path)
            layer = DiffFitScaleLayer(output_dim(submod))
            setattr(blk, f"dff_{key}", layer)
            submod.register_forward_hook(_make_output_hook(layer))
            layers.append(layer)
    return layers
