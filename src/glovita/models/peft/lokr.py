from peft import LoKrConfig

from glovita.models.peft.hf_peft import apply_hf_peft, resolve_targets


class LoKr:
    """
    LoKr — Low-rank Kronecker Adaptation (LyCORIS / ICLR 2024).

    Decomposes the weight update using a Kronecker product:

        ΔW = W₁ ⊗ W₂

    where W₁ and W₂ are small factor matrices. The Kronecker product
    produces a structured high-rank matrix from two small matrices,
    making it especially efficient for large square weight matrices
    (e.g. 768×768 attention projections) where a full Kronecker product
    covers the entire matrix with fewer parameters than LoHA.

    Complementary to LoHa: LoKr uses multiplicative (Kronecker) structure;
    LoHa uses element-wise (Hadamard) structure.

    Paper: https://arxiv.org/abs/2309.14859
    """

    def __init__(
        self,
        lokr_rank,
        lokr_alpha,
        lokr_dropout,
        lokr_rank_dropout,
        lokr_decompose_factor,
        lokr_target_modules,
        *args, **kwargs,
    ):
        lokr_config = LoKrConfig(
            r=lokr_rank,
            alpha=lokr_alpha,
            module_dropout=lokr_dropout,
            rank_dropout=lokr_rank_dropout,
            decompose_factor=lokr_decompose_factor,
            target_modules=resolve_targets(self, lokr_target_modules, "lokr"),
        )
        apply_hf_peft(self, lokr_config)
