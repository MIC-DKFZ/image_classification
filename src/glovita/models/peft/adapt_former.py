import torch
import torch.nn as nn

from glovita.models.peft.arch import BlockLayout, get_module, require_blocks, unfreeze_head
from glovita.models.peft.ssf import output_dim


class AdaptFormer:
    """
    AdaptFormer (NeurIPS 2022): a bottleneck MLP adapter beside (parallel) or after (sequential)
    the MLP of every transformer block, inserted with forward hooks (no backbone edits).

      parallel:    x = x + MLP_branch(x) + s · Adapter(x)          (Adapter input: x before norm2)
      sequential:  x = x + Adapter(MLP_branch(x))                  (Adapter adds its own residual)

    MLP_branch is what the block adds to the residual stream, i.e. after LayerScale where the
    block has one (timm ls2, DINOv2/DINOv3 layer_scale2, Eva/PRIMUS gamma_2), so the adapter
    output is never scaled by the layer scale, on every backbone.

    Paper: https://arxiv.org/abs/2205.13535
    """

    def __init__(self,
                 mode: str = "parallel",       # "sequential" | "parallel"
                 bottleneck: int = 64,
                 dropout: float = 0.0,
                 init_option: str = "lora",
                 adapter_scalar="1.0",         # float or "learnable_scalar"
                 adapter_layernorm_option: str = "in",
                 freeze_backbone: bool = True,
                 *args, **kwargs):
        attach_adapters_with_hooks(self.model, mode, bottleneck, dropout, init_option, adapter_scalar, adapter_layernorm_option, freeze_backbone)
        unfreeze_head(self)


class AdapterModule(nn.Module):
    def __init__(self,
                 d_model: int,
                 bottleneck: int,
                 dropout=0.0,
                 init_option="lora",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in"):
        super().__init__()
        self.n_embd = d_model
        self.down_size = bottleneck

        self.adapter_layernorm_option = adapter_layernorm_option
        self.adapter_layer_norm_before = None
        if adapter_layernorm_option in ("in", "out"):
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)
        self.dropout = dropout

        if init_option != "lora":
            raise ValueError(f"Unknown AdaptFormer init_option {init_option!r}; only 'lora' is supported.")
        # "lora" init: Kaiming down-projection, zero up-projection -> the adapter starts as a no-op
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.down_proj.weight, a=5**0.5)
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == "in":
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)
        up = up * self.scale

        if self.adapter_layernorm_option == "out":
            up = self.adapter_layer_norm_before(up)

        up = up + residual if add_residual else up

        return up


def first_tensor(output):
    """The hidden states of a sublayer output (a tensor, or the first element of a tuple / list)."""
    return output[0] if isinstance(output, (tuple, list)) else output


def replace_first_tensor(output, value):
    if isinstance(output, tuple):
        return (value,) + output[1:]
    if isinstance(output, list):
        return [value] + output[1:]
    return value


def add_to_branch(output, delta: torch.Tensor, method: str):
    """Add *delta* to the hidden states of a branch output, checking that the shapes agree."""
    hidden = first_tensor(output)
    if hidden.shape != delta.shape:
        raise RuntimeError(
            f"{method}: the block branch has shape {tuple(hidden.shape)} but the adapter output has "
            f"{tuple(delta.shape)} (e.g. stochastic-depth subsets of torch-hub DINOv2/v3 blocks, drop_path > 0.1, "
            f"are not supported)."
        )
    return replace_first_tensor(output, hidden + delta)


def mlp_anchor(blk: nn.Module, layout: BlockLayout, method: str) -> nn.Module:
    if layout.mlp_anchor is None:
        raise ValueError(f"{method}: cannot find where the MLP branch of {type(blk).__name__} ends.")
    return get_module(blk, layout.mlp_anchor)


def attach_adapters_with_hooks(
    model: nn.Module,
    mode: str = "parallel",      # "sequential" | "parallel"
    bottleneck: int = 64,
    dropout: float = 0.0,
    init_option: str = "lora",
    adapter_scalar="1.0",
    adapter_layernorm_option: str = "in",
    freeze_backbone: bool = True,
):
    assert mode in ("sequential", "parallel")
    adapters = []

    for _, blk, layout in require_blocks(model, "adapt_former"):
        norm2 = get_module(blk, layout.norm2)
        blk.adapter = AdapterModule(
            d_model=output_dim(norm2),
            bottleneck=bottleneck,
            dropout=dropout,
            init_option=init_option,
            adapter_scalar=adapter_scalar,
            adapter_layernorm_option=adapter_layernorm_option,
        )
        adapters.append(blk.adapter)
        anchor = mlp_anchor(blk, layout, "AdaptFormer")

        if mode == "sequential":
            def seq_hook(_mod, _inputs, output, adapter=blk.adapter):
                return replace_first_tensor(output, adapter(first_tensor(output)))
            anchor.register_forward_hook(seq_hook)
        else:
            state = {}

            def norm2_pre_hook(_mod, inputs, adapter=blk.adapter, state=state):
                state["delta"] = adapter(first_tensor(inputs), add_residual=False)

            def branch_hook(_mod, _inputs, output, state=state):
                delta = state.pop("delta", None)
                if delta is None:
                    raise RuntimeError("AdaptFormer: the MLP branch ran without its norm2 input.")
                return add_to_branch(output, delta, "AdaptFormer")

            norm2.register_forward_pre_hook(norm2_pre_hook)
            anchor.register_forward_hook(branch_hook)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for adapter in adapters:
            for p in adapter.parameters():
                p.requires_grad = True

    return adapters
