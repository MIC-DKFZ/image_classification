from peft import IA3Config

from glovita.models.peft.arch import require_blocks
from glovita.models.peft.hf_peft import apply_hf_peft


class IA3:
    """
    IA³ — Infused Adapter by Inhibiting and Amplifying Inner Activations (NeurIPS 2022).

    Learns one scaling vector per adapted layer:
      • keys and values: the output of the K and V projections is scaled, l_k ⊙ K, l_v ⊙ V
        (with a fused qkv projection the whole qkv output, i.e. also Q, is scaled);
      • feed-forward: the hidden activation of the MLP is scaled, i.e. the *input* of the MLP output
        projection (fc2 / down_proj / output.dense), as in the paper and peft's own mappings.
    Typically <0.1% of ViT-B parameters.

    Paper: https://arxiv.org/abs/2205.05638
    """

    def __init__(self, *args, **kwargs):
        attn_modules, ff_modules = [], []
        for block_name, _, layout in require_blocks(self.model, "ia3"):
            prefix = f"{block_name}." if block_name else ""
            if layout.qkv is not None:
                attn_modules.append(prefix + layout.qkv)
            else:
                attn_modules.extend(prefix + path for path in (layout.k, layout.v) if path is not None)
            ff_modules.append(prefix + layout.fc2)

        ia3_config = IA3Config(
            target_modules=attn_modules + ff_modules,
            feedforward_modules=ff_modules,
        )
        apply_hf_peft(self, ia3_config)
