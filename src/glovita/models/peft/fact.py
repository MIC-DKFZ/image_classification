import math
import torch
import torch.nn as nn

from glovita.models.peft.arch import freeze_backbone, get_module, require_blocks


class FacTContainer(nn.Module):
    """
    Holds all trainable FacT parameters outside the frozen backbone:
      - One shared (up, down) linear pair per weight type
      - One per-layer scale vector sᵢ ∈ R^r per weight type
    """

    def __init__(self, dims: dict, n_layers: int, r: int):
        super().__init__()

        for lt, (d_out, d_in) in dims.items():
            up = nn.Linear(d_in, r, bias=False)
            down = nn.Linear(r, d_out, bias=False)
            nn.init.kaiming_uniform_(up.weight, a=math.sqrt(5))
            nn.init.kaiming_uniform_(down.weight, a=math.sqrt(5))
            setattr(self, f"up_{lt}", up)
            setattr(self, f"down_{lt}", down)
            # Zero-init scales → ΔWᵢ = 0 at initialisation for all layers
            setattr(self, f"scales_{lt}", nn.Parameter(torch.zeros(n_layers, r)))

    def compute(self, logical_type: str, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        up    = getattr(self, f"up_{logical_type}")
        down  = getattr(self, f"down_{logical_type}")
        scale = getattr(self, f"scales_{logical_type}")[layer_idx]  # [r]
        return down(up(x) * scale)                                   # [B, N, d_out]


class FacT:
    """
    FacT — Factor-Tuning (AAAI 2023).

    Decomposes ALL weight updates across ALL layers of the same type into a
    shared compact factorisation:

        ΔWᵢ · x  =  down · (sᵢ ⊙ (up · x))

    where:
      • up   ∈ R^{r × d_in}  — shared across every layer of that weight type
      • down ∈ R^{d_out × r} — shared across every layer of that weight type
      • sᵢ  ∈ R^r            — layer-specific scale vector (the only per-layer params)

    The shared up/down matrices amortise parameter cost across depth; the entire
    ViT-B/16 update for r=4 costs ~49K parameters vs ~1.2M for LoRA at rank 16.

    All FacT parameters live in self.fact_container (outside self.model), so
    freezing self.model.parameters() is sufficient to freeze the backbone.

    Paper: https://arxiv.org/abs/2212.03145
    """

    def __init__(self, fact_r, *args, **kwargs):
        self.fact_container = _attach_fact(self.model, fact_r)

        freeze_backbone(self)
        # self.fact_container and the head live outside self.model and remain trainable


def _attach_fact(model: nn.Module, r: int) -> FacTContainer:
    blocks = require_blocks(model, "fact")

    # Dims per weight type from the first block; layers sharing a type share one (up, down) pair
    first_block, first_layout = blocks[0][1], blocks[0][2]
    dims = {}
    for lt, path in first_layout.sublayers(include_norms=False):
        submod = get_module(first_block, path)
        dims[lt] = (submod.out_features, submod.in_features)

    container = FacTContainer(dims=dims, n_layers=len(blocks), r=r)

    # One forward hook per (block, weight_type) pair
    for layer_idx, (_, blk, layout) in enumerate(blocks):
        for lt, path in layout.sublayers(include_norms=False):
            submod = get_module(blk, path)
            if dims.get(lt) != (submod.out_features, submod.in_features):
                raise ValueError(f"FacT: {path} of block {layer_idx} has a different shape than in block 0.")

            def _make_hook(ct, logical_type, li):
                def hook(_, inputs, output):
                    delta = ct.compute(logical_type, li, inputs[0])
                    if isinstance(output, tuple):
                        return (output[0] + delta,) + output[1:]
                    return output + delta
                return hook

            submod.register_forward_hook(_make_hook(container, lt, layer_idx))

    return container
