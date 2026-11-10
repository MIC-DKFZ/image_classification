from peft import LoHaConfig

from glovita.models.peft.hf_peft import apply_hf_peft, resolve_targets


class LoHa:
    """
    LoHa — Low-rank Hadamard Adaptation (LyCORIS / ICLR 2024).

    Decomposes the weight update as a Hadamard (element-wise) product of two
    independent low-rank matrix products:

        ΔW = (W₁ₐ W₁ᵦ) ⊙ (W₂ₐ W₂ᵦ)

    where W₁ₐ, W₂ₐ ∈ R^{d×r} and W₁ᵦ, W₂ᵦ ∈ R^{r×k}.

    The Hadamard product of two rank-r matrices can have effective rank up to
    r², giving LoHa more expressive power than LoRA at the same r while using
    roughly twice as many parameters (~2× LoRA).

    Paper: https://arxiv.org/abs/2309.14859
    """

    def __init__(
        self,
        loha_rank,
        loha_alpha,
        loha_dropout,
        loha_rank_dropout,
        loha_target_modules,
        *args, **kwargs,
    ):
        loha_config = LoHaConfig(
            r=loha_rank,
            alpha=loha_alpha,
            module_dropout=loha_dropout,
            rank_dropout=loha_rank_dropout,
            target_modules=resolve_targets(self, loha_target_modules, "loha"),
        )
        apply_hf_peft(self, loha_config)
