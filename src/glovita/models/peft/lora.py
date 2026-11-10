from peft import LoraConfig as PeftLoraConfig

from glovita.models.peft.hf_peft import apply_hf_peft, resolve_targets


class LoRA:
    """
    LoRA (ICLR 2022) / DoRA (ICML 2024): low-rank weight updates W = W0 + (alpha / r) * B A.

    Target names are generic (see glovita.models.peft.arch) or raw block module names.

    Papers: https://arxiv.org/abs/2106.09685, https://arxiv.org/abs/2402.09353
    """

    def __init__(self, lora_rank, lora_alpha, lora_dropout, lora_target_modules, use_dora,
                 use_rslora, init_lora_weights, lora_bias, *args, **kwargs):
        lora_config = PeftLoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=resolve_targets(self, lora_target_modules, "lora"),
            use_dora=use_dora,
            use_rslora=use_rslora,
            init_lora_weights=init_lora_weights,
            bias=lora_bias,
        )
        apply_hf_peft(self, lora_config)
