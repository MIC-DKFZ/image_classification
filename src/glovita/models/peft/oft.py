from peft import OFTConfig

from glovita.models.peft.hf_peft import apply_hf_peft, resolve_targets


class OFT:
    """
    OFT — Orthogonal Fine-Tuning (NeurIPS 2023).

    Adapts pre-trained weights by multiplying with a block-diagonal orthogonal
    matrix R: W' = R · W₀. Because R is orthogonal, the pairwise angles
    (hyperspherical energy) between weight vectors are preserved, keeping the
    pre-trained feature geometry intact while allowing task-specific rotation.

    r controls the number of blocks; block size = out_features / r.
    Larger r → smaller blocks → fewer parameters but less expressive.

    Paper: https://arxiv.org/abs/2306.07280
    """

    def __init__(
        self,
        oft_r,                 # number of OFT blocks (block size = out_dim / r)
        oft_dropout,
        oft_target_modules,
        oft_coft,
        oft_eps,
        oft_bias,
        oft_use_cayley_neumann,
        *args, **kwargs,
    ):
        oft_config = OFTConfig(
            r=oft_r,
            oft_block_size=0,  # peft accepts only one of r / oft_block_size; block size follows from r
            module_dropout=oft_dropout,
            target_modules=resolve_targets(self, oft_target_modules, "oft"),
            coft=oft_coft,
            eps=oft_eps,
            bias=oft_bias,
            use_cayley_neumann=oft_use_cayley_neumann,
        )
        apply_hf_peft(self, oft_config)
