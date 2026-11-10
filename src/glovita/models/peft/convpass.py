import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from glovita.models.peft.adapt_former import add_to_branch, first_tensor, mlp_anchor
from glovita.models.peft.arch import attach_grid_recorder, find_patch_embed_conv, get_module, require_blocks, unfreeze_head
from glovita.models.peft.ssf import output_dim


class QuickGELU(nn.Module):
    """x · sigmoid(1.702 x), the activation of the official Convpass."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ConvpassModule(nn.Module):
    """
    Convolutional bypass (official PETL-ViT design), 2D or 3D:

      1. Linear down-projection of all tokens: D → bottleneck, QuickGELU
      2. Patch tokens: reshaped to their grid [B, bottleneck, *grid], 3×3(×3) conv, flattened back
      3. Prefix tokens (CLS / registers): the same conv applied to a 1×1 map, i.e. only its
         centre tap (as the official code does for the CLS token)
      4. QuickGELU, dropout, linear up-projection: bottleneck → D

    The grid is read from `grid_ctx.grid`, which a hook on the patch embedding sets on every
    forward; the number of prefix tokens is the token count minus the grid size, so any input
    shape, non-square grids and models with or without CLS / register tokens work.
    """

    def __init__(self, d_model: int, bottleneck: int, dropout: float, spatial_dims: int, grid_ctx):
        super().__init__()
        conv = nn.Conv2d if spatial_dims == 2 else nn.Conv3d
        self.down = nn.Linear(d_model, bottleneck)
        self.conv = conv(bottleneck, bottleneck, kernel_size=3, padding=1)
        self.up = nn.Linear(bottleneck, d_model)
        self.act = QuickGELU()
        self.drop = nn.Dropout(dropout)
        self.grid_ctx = grid_ctx

        # Official init: Xavier down-projection, conv starts as identity, zero up-projection (no-op at start)
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[(slice(None), slice(None)) + self._center()] += torch.eye(bottleneck)
        nn.init.zeros_(self.conv.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def _center(self) -> tuple:
        return tuple(k // 2 for k in self.conv.kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Convpass needs token sequences [B, L, D], got shape {tuple(x.shape)}.")
        B, L, _ = x.shape
        grid = self.grid_ctx.grid
        n_patch = math.prod(grid)
        n_prefix = L - n_patch
        if n_prefix < 0:
            raise RuntimeError(f"Convpass: {L} tokens but a patch grid of {grid} ({n_patch} tokens); token dropping is not supported.")

        h = self.act(self.down(x))                                           # [B, L, bottleneck]
        patch_h = h[:, n_prefix:].transpose(1, 2).reshape(B, -1, *grid)     # [B, bottleneck, *grid]
        patch_h = self.conv(patch_h).flatten(2).transpose(1, 2)             # [B, N_patch, bottleneck]
        prefix_h = F.linear(h[:, :n_prefix], self.conv.weight[(slice(None), slice(None)) + self._center()], self.conv.bias)

        h = self.drop(self.act(torch.cat([prefix_h, patch_h], dim=1)))
        return self.up(h)                                                    # [B, L, D]


class Convpass:
    """
    Convpass (PETL-ViT, Jie & Deng 2022): convolutional bypasses for ViTs.

    As in the official implementation, every transformer block gets two bypasses, one beside the
    attention and one beside the MLP, each fed with the *normalised* block input:

        x = x + Attn_branch(x) + s · Convpass_attn(norm1(x))
        x = x + MLP_branch(x)  + s · Convpass_mlp(norm2(x))

    inserted with forward hooks (no backbone edits). The branches are what the block adds to the
    residual stream (after LayerScale where present), so the bypass is never scaled by the layer
    scale. PRIMUS (3D patch grid) gets 3D convolutions.

    Differences from the official code: the bottleneck, dropout and scale s are configurable
    (official: 8, 0.1, per-dataset s), and in blocks with stochastic depth the bypass is added
    after drop_path where the block applies drop_path after its layer scale parameter (Eva/PRIMUS).

    Paper / repo: https://arxiv.org/abs/2207.07039, https://github.com/JieShibo/PETL-ViT
    """

    def __init__(
        self,
        bottleneck: int = 8,
        dropout: float = 0.0,
        scale: float = 1.0,
        freeze_backbone: bool = True,
        *args, **kwargs,
    ):
        attach_convpass_with_hooks(self.model, bottleneck, dropout, scale, freeze_backbone)
        unfreeze_head(self)


def attach_convpass_with_hooks(
    model: nn.Module,
    bottleneck: int,
    dropout: float,
    scale: float,
    freeze_backbone: bool,
):
    blocks = require_blocks(model, "convpass")
    spatial_dims = 3 if isinstance(find_patch_embed_conv(model), nn.Conv3d) else 2
    grid_ctx = attach_grid_recorder(model)
    adapters = []

    for _, blk, layout in blocks:
        for branch, norm_path in (("attn", layout.norm1), ("mlp", layout.norm2)):
            norm = get_module(blk, norm_path)
            adapter = ConvpassModule(output_dim(norm), bottleneck, dropout, spatial_dims, grid_ctx)
            setattr(blk, f"convpass_{branch}", adapter)
            adapters.append(adapter)
            if branch == "attn":
                anchor = get_module(blk, layout.attn_anchor)
            else:
                anchor = mlp_anchor(blk, layout, "Convpass")
            state = {}

            def norm_hook(_mod, _inputs, output, adapter=adapter, state=state):
                state["delta"] = adapter(first_tensor(output)) * scale

            def branch_hook(_mod, _inputs, output, state=state):
                delta = state.pop("delta", None)
                if delta is None:
                    raise RuntimeError("Convpass: a block branch ran without its normalised input.")
                return add_to_branch(output, delta, "Convpass")

            norm.register_forward_hook(norm_hook)
            anchor.register_forward_hook(branch_hook)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for adapter in adapters:
            for p in adapter.parameters():
                p.requires_grad = True
    return adapters
