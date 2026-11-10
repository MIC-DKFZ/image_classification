import math
import torch
import torch.nn as nn

from glovita.models.peft.arch import freeze_backbone, get_module, require_blocks, unfreeze_head


class RepAdapterModule(nn.Module):
    """
    Bottleneck without activation: down → GroupNorm → up → learnable scale.

    GroupNorm over the [B, bottleneck, tokens] layout normalises every channel group over the
    channels *and all tokens of the sample*, so the adapter output depends on the whole token
    sequence. It is therefore NOT re-parameterisable into the adapted linear layer (unlike the
    official RepAdapter, whose adapter is purely linear); it is kept as a parallel adapter.
    """

    def __init__(self, d_in: int, d_out: int, bottleneck: int, groups: int = 2, scale_init: float = 1e-3):
        super().__init__()

        # Ensure groups evenly divides bottleneck
        while bottleneck % groups != 0 and groups > 1:
            groups -= 1

        self.down  = nn.Linear(d_in, bottleneck)
        self.gn    = nn.GroupNorm(num_groups=groups, num_channels=bottleneck)
        self.up    = nn.Linear(bottleneck, d_out)
        self.scale = nn.Parameter(torch.full((1,), scale_init))

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)    # zero-init → ΔW = 0 at start
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, d_in]
        h = self.down(x)                         # [B, N, bottleneck]
        h = self.gn(h.transpose(-2, -1))         # GroupNorm expects [B, C, *]
        h = h.transpose(-2, -1)                  # [B, N, bottleneck]
        return self.up(h) * self.scale           # [B, N, d_out]


class RepAdapter:
    """
    Parallel bottleneck adapter inspired by RepAdapter (arXiv 2302.08106).

    A bottleneck (down → GroupNorm → up, learnable scale, zero-initialised up-projection) is
    added in parallel to every linear layer of the attention (q/k/v or qkv, output projection)
    and the MLP of each transformer block, via a forward post-hook:

        output = W₀ · x  +  scale · up(GN(down(x)))

    Differences from the official RepAdapter: the official adapter is a purely linear,
    group-wise bottleneck placed sequentially before the attention and the MLP, which can be
    merged into the following linear layer after training. Here the GroupNorm normalises over
    the tokens of each sample, so the adapter is data-dependent and cannot be merged (no
    zero-overhead inference); it also adapts every linear layer rather than two per block.

    Paper: https://arxiv.org/abs/2302.08106
    """

    def __init__(
        self,
        repadapter_bottleneck: int = 8,
        repadapter_groups: int = 2,
        repadapter_scale_init: float = 1e-3,
        *args, **kwargs,
    ):
        adapters = attach_repadapters_with_hooks(
            self.model,
            bottleneck=repadapter_bottleneck,
            groups=repadapter_groups,
            scale_init=repadapter_scale_init,
        )
        freeze_backbone(self)
        for adapter in adapters:
            for param in adapter.parameters():
                param.requires_grad = True
        unfreeze_head(self)


def attach_repadapters_with_hooks(
    model: nn.Module,
    bottleneck: int,
    groups: int,
    scale_init: float,
) -> list[RepAdapterModule]:
    adapters = []
    for _, blk, layout in require_blocks(model, "rep_adapter"):
        for key, path in layout.sublayers(include_norms=False):
            submod = get_module(blk, path)
            adapter = RepAdapterModule(submod.in_features, submod.out_features, bottleneck, groups, scale_init)
            setattr(blk, f"repa_{key}", adapter)   # registers in blk._modules

            def _make_hook(adp):
                def hook(mod, inputs, output):
                    if isinstance(output, tuple):
                        return (output[0] + adp(inputs[0]),) + output[1:]
                    return output + adp(inputs[0])
                return hook

            submod.register_forward_hook(_make_hook(adapter))
            adapters.append(adapter)
    return adapters
