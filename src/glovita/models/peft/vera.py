from peft import VeraConfig

from glovita.models.peft.hf_peft import apply_hf_peft, resolve_targets


class Vera:
    """
    VeRA (ICLR 2024): frozen random low-rank matrices shared across layers, with trainable
    per-layer scaling vectors (lambda_b, lambda_d).

    Paper: https://arxiv.org/abs/2310.11454
    """

    def __init__(self, vera_rank, vera_dropout, vera_target_modules, vera_projection_prng_key, *args, **kwargs):
        vera_config = VeraConfig(
            r=vera_rank,
            vera_dropout=vera_dropout,
            target_modules=resolve_targets(self, vera_target_modules, "vera"),
            projection_prng_key=vera_projection_prng_key,
        )
        apply_hf_peft(self, vera_config)
