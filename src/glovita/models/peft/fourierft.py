from peft import FourierFTConfig

from glovita.models.peft.hf_peft import apply_hf_peft, resolve_targets


class FourierFT:
    """
    FourierFT — Fourier-domain Parameter-Efficient Fine-Tuning (ICML 2024).

    Learns the weight update in the discrete Fourier frequency domain:

        ΔW = scaling · IDFT( sparse_spectrum )

    Only `n_frequency` frequency components (out of d_out × d_in total, at random fixed
    positions) are learned. The inverse DFT reconstructs the full-rank ΔW at each forward pass.

    Initialisation: by default (as in the paper and peft) the learned spectrum starts random, so
    the model is *not* identical to the backbone at the start (ΔW ≠ 0, scaled by `scaling`).
    `fourierft_init_weights=True` starts from a zero spectrum (ΔW = 0).

    Paper: https://arxiv.org/abs/2405.03003
    """

    def __init__(
        self,
        fourierft_n_frequency,
        fourierft_scaling,
        fourierft_target_modules,
        fourierft_init_weights=False,
        *args, **kwargs,
    ):
        fourierft_config = FourierFTConfig(
            n_frequency=fourierft_n_frequency,
            scaling=fourierft_scaling,
            target_modules=resolve_targets(self, fourierft_target_modules, "fourierft"),
            init_weights=fourierft_init_weights,
        )
        apply_hf_peft(self, fourierft_config)
