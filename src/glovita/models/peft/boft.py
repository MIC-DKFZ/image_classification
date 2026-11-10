from peft import BOFTConfig

from glovita.models.peft.hf_peft import apply_hf_peft, resolve_targets


class BOFT:
    """
    BOFT — Butterfly Orthogonal Fine-Tuning (ICLR 2024).

    Extends OFT by factorising the orthogonal transformation using butterfly
    matrices, dramatically reducing parameter count while preserving the
    geometric structure-preservation property of OFT.

    The orthogonal matrix is expressed as a product of m butterfly factors,
    each operating on non-overlapping blocks of size boft_block_size.
    boft_n_butterfly_factor controls the depth (m) of this factorisation:
    higher m → more expressive but more parameters.

    Paper: https://arxiv.org/abs/2311.06243
    """

    def __init__(
        self,
        boft_block_size,        # size of each butterfly block (e.g. 8)
        boft_n_butterfly_factor,  # depth of butterfly factorisation (e.g. 1 or 2)
        boft_dropout,
        boft_target_modules,
        boft_bias,
        *args, **kwargs,
    ):
        boft_config = BOFTConfig(
            boft_block_size=boft_block_size,
            boft_n_butterfly_factor=boft_n_butterfly_factor,
            boft_dropout=boft_dropout,
            target_modules=resolve_targets(self, boft_target_modules, "boft"),
            bias=boft_bias,
        )
        apply_hf_peft(self, boft_config)
