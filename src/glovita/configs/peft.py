from __future__ import annotations

from typing import Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Simple freeze / unfreeze methods
# ---------------------------------------------------------------------------

class LinearProbingConfig(BaseModel):
    """Train only the classification head; freeze the entire backbone."""
    method: Literal["linear_probing"] = "linear_probing"


class FullFinetuningConfig(BaseModel):
    """Train all parameters. Supports layer-wise LR decay via OptimizerConfig.

    Parameters that never take part in the forward pass (mask tokens, the Hugging Face pooler)
    stay frozen.
    """
    method: Literal["full_finetuning"] = "full_finetuning"


class PartialFinetuningConfig(BaseModel):
    """Freeze the embeddings and the first N transformer blocks; fine-tune the remaining blocks,
    the final norm and the head. Blocks are found by structure (timm, torch-hub DINOv2/v3,
    Hugging Face ViT/DINOv2/DINOv3, PRIMUS, ...)."""
    method: Literal["partial_finetuning"] = "partial_finetuning"
    num_frozen_layers: int = Field(default=6, ge=0)


class BitFitConfig(BaseModel):
    """BitFit (ACL 2022): train only the bias vectors of the backbone and the classification head.
    Works on any backbone, CNNs included."""
    method: Literal["bitfit"] = "bitfit"


class LNTuningConfig(BaseModel):
    """Norm tuning: train only the affine parameters of the backbone's normalization layers and the
    classification head. LayerNorm / RMSNorm / GroupNorm in transformers; on CNNs the BatchNorm /
    InstanceNorm affine parameters (BatchNorm running statistics keep updating in training mode)."""
    method: Literal["ln_tuning"] = "ln_tuning"


class SSFConfig(BaseModel):
    """SSF: per-channel scale & shift after the norms and linear layers of every transformer block."""
    method: Literal["ssf"] = "ssf"


class DiffFitConfig(BaseModel):
    """DiffFit: bias terms + per-channel gamma scales."""
    method: Literal["difffit"] = "difffit"


# ---------------------------------------------------------------------------
# Low-rank decomposition methods (via HuggingFace PEFT library)
#
# Target modules are generic names, mapped to every transformer block of any supported backbone:
#   attn.q_proj / attn.k_proj / attn.v_proj -> q / k / v projection (the fused qkv where fused)
#   attn.proj -> attention output projection
#   mlp.fc1   -> every MLP input projection (fc1, or both halves of a gated / SwiGLU MLP)
#   mlp.fc1_g / mlp.fc1_x -> gate / value input of a gated MLP with separate projections
#   mlp.fc2   -> MLP output projection
# Any other name is a raw module name inside a block, matched as a suffix (e.g. "attn.qkv",
# "attention.query", "mlp.up_proj"); a name that matches nothing is an error.
# ---------------------------------------------------------------------------

DEFAULT_TARGET_MODULES = [
    "attn.q_proj", "attn.k_proj", "attn.v_proj",
    "attn.proj", "mlp.fc1", "mlp.fc2",
]

class LoraConfig(BaseModel):
    """LoRA / DoRA (ICLR 2022 / 2024): low-rank weight updates.

    Set use_dora=True to activate DoRA (weight decomposition LoRA).
    """
    method: Literal["lora"] = "lora"
    lora_rank: int = Field(default=8, ge=1)
    lora_alpha: float = Field(default=16.0, gt=0.0)
    lora_dropout: float = Field(default=0.01, ge=0.0, lt=1.0)
    lora_target_modules: List[str] = list(DEFAULT_TARGET_MODULES)
    use_dora: bool = False
    use_rslora: bool = False
    init_lora_weights: bool = True
    lora_bias: Literal["none", "all", "lora_only"] = "none"


class AdaLoraConfig(BaseModel):
    """AdaLoRA: adaptive rank allocation via singular value decomposition."""
    method: Literal["adalora"] = "adalora"
    adalora_rank: int = Field(default=4, ge=1)
    adalora_init_rank: int = Field(default=12, ge=1)
    adalora_alpha: float = Field(default=32.0, gt=0.0)
    adalora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    adalora_target_modules: List[str] = list(DEFAULT_TARGET_MODULES)
    use_rslora: bool = False
    init_lora_weights: bool = True
    lora_bias: Literal["none", "all", "lora_only"] = "none"
    adalora_orth_reg_weight: float = 0.5
    adalora_beta1: float = 0.85
    adalora_beta2: float = 0.85
    # Steps with the full init rank before pruning starts / with the final allocation at the end;
    # None: 10% / 20% of the optimizer steps.
    adalora_tinit: Optional[int] = Field(default=None, ge=0)
    adalora_tfinal: Optional[int] = Field(default=None, ge=0)
    adalora_deltaT: int = Field(default=1, ge=1)


class LoHaConfig(BaseModel):
    """LoHa: Low-rank Hadamard product adaptation."""
    method: Literal["loha"] = "loha"
    loha_rank: int = Field(default=4, ge=1)
    loha_alpha: float = Field(default=1.0, gt=0.0)
    loha_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    loha_rank_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    loha_target_modules: List[str] = list(DEFAULT_TARGET_MODULES)


class LoKrConfig(BaseModel):
    """LoKr: Low-rank Kronecker product adaptation."""
    method: Literal["lokr"] = "lokr"
    lokr_rank: int = Field(default=4, ge=1)
    lokr_alpha: float = Field(default=1.0, gt=0.0)
    lokr_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    lokr_rank_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    lokr_decompose_factor: int = -1
    lokr_target_modules: List[str] = list(DEFAULT_TARGET_MODULES)


class OFTConfig(BaseModel):
    """OFT: Orthogonal Fine-Tuning via orthogonal matrices."""
    method: Literal["oft"] = "oft"
    oft_r: int = Field(default=8, ge=1)
    oft_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    oft_target_modules: List[str] = list(DEFAULT_TARGET_MODULES)
    oft_coft: bool = False
    oft_eps: float = 6e-5
    oft_bias: Literal["none", "all", "oft_only"] = "none"
    oft_use_cayley_neumann: bool = True


class BOFTConfig(BaseModel):
    """BOFT: Butterfly Orthogonal Fine-Tuning."""
    method: Literal["boft"] = "boft"
    boft_block_size: int = Field(default=8, ge=1)
    boft_n_butterfly_factor: int = Field(default=1, ge=1)
    boft_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    boft_target_modules: List[str] = list(DEFAULT_TARGET_MODULES)
    boft_bias: Literal["none", "all", "boft_only"] = "none"


class VeRAConfig(BaseModel):
    """VeRA: Very lightweight LoRA variant with shared random matrices."""
    method: Literal["vera"] = "vera"
    vera_rank: int = Field(default=8, ge=1)
    vera_dropout: float = Field(default=0.01, ge=0.0, lt=1.0)
    vera_target_modules: List[str] = list(DEFAULT_TARGET_MODULES)
    vera_projection_prng_key: int = 0


class IA3Config(BaseModel):
    """IA³: learned scaling of the attention keys / values (the whole fused qkv output where q/k/v
    are fused) and of the MLP hidden activation (input of the MLP output projection)."""
    method: Literal["ia3"] = "ia3"


class FourierFTConfig(BaseModel):
    """FourierFT: fine-tuning in the Fourier frequency domain.

    As in the paper / peft, the learned spectrum starts random, so the model does not equal the
    backbone at the start (ΔW ≠ 0, scaled by fourierft_scaling); set fourierft_init_weights=True to
    start from a zero spectrum (ΔW = 0).
    """
    method: Literal["fourierft"] = "fourierft"
    fourierft_n_frequency: int = Field(default=1000, ge=1)
    fourierft_scaling: float = Field(default=150.0, gt=0.0)
    fourierft_init_weights: bool = False
    fourierft_target_modules: List[str] = list(DEFAULT_TARGET_MODULES)


# ---------------------------------------------------------------------------
# Adapter-based methods
# ---------------------------------------------------------------------------

class AdaptFormerConfig(BaseModel):
    """AdaptFormer: bottleneck MLP adapter beside (parallel) or after (sequential) the MLP of every
    block, added to the MLP branch after layer scale where the block has one."""
    method: Literal["adapt_former"] = "adapt_former"
    mode: Literal["parallel", "sequential"] = "parallel"
    bottleneck: int = Field(default=64, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    init_option: Literal["lora"] = "lora"  # Kaiming down / zero up projection: identity at start
    adapter_scalar: Union[float, Literal["learnable_scalar"]] = 1.0
    adapter_layernorm_option: Literal["in", "out", "none"] = "in"
    freeze_backbone: bool = True


class ConvpassConfig(BaseModel):
    """ConvPass (official PETL-ViT design): two convolutional bypasses per block, beside the
    attention and the MLP, fed with norm1(x) / norm2(x); 3×3 conv over the patch grid (3D for
    PRIMUS), prefix tokens through the conv's centre tap. Official defaults: bottleneck 8,
    dropout 0.1, scale tuned per dataset."""
    method: Literal["convpass"] = "convpass"
    bottleneck: int = Field(default=8, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    scale: float = 1.0
    freeze_backbone: bool = True


class RepAdapterConfig(BaseModel):
    """RepAdapter as in the official implementation: a linear bottleneck x + s * B(dropout(A x)) (A dense,
    B grouped, zero-initialised) after the pre-attention and the pre-MLP norm of every block; re-parameterisable
    into q/k/v and the MLP input after training (glovita.models.peft.rep_adapter.merge_rep_adapters)."""
    method: Literal["rep_adapter"] = "rep_adapter"
    repadapter_bottleneck: int = Field(default=8, ge=1, description="Bottleneck width (official: 8).")
    repadapter_groups: int = Field(default=2, ge=1, description="Groups of the up-projection B (official: 2); must divide the bottleneck and the width.")
    repadapter_scale: float = Field(
        default=1.0,
        description="Fixed scale s of the adapter branch, a per-dataset hyperparameter in the paper (official configs e.g. 0.1 for CIFAR-100; 1 is the module default).",
    )
    repadapter_dropout: float = Field(default=0.1, ge=0.0, lt=1.0, description="Dropout on the bottleneck (official: 0.1).")
    repadapter_placement: Literal["block", "attn"] = Field(
        default="block",
        description="'block' (official RepBlock): adapters before the attention and the MLP; 'attn' (RepAttn): before the attention only.",
    )

    @model_validator(mode="after")
    def _groups_divide_bottleneck(self):
        if self.repadapter_bottleneck % self.repadapter_groups:
            raise ValueError("repadapter_groups must divide repadapter_bottleneck.")
        return self


# ---------------------------------------------------------------------------
# Structured / specialist methods
# ---------------------------------------------------------------------------

class FacTConfig(BaseModel):
    """FacT: Factor-Tuning via Tucker decomposition."""
    method: Literal["fact"] = "fact"
    fact_r: int = Field(default=4, ge=1)


class GPSConfig(BaseModel):
    """GPS: Gradient-based Parameter Selection.

    Selects the top-k elements per row (of each weight matrix) to train based
    on gradient magnitude computed over the first `gps_calib_batches` training batches.
    Only the selected elements change: gradients are masked and weight decay is applied
    to the selected elements only.
    """
    method: Literal["gps"] = "gps"
    gps_topk_per_row: int = Field(default=1, ge=1)
    gps_calib_batches: int = Field(default=1, ge=1)


class VisualPromptTuningConfig(BaseModel):
    """VPT: Visual Prompt Tuning — prepend learnable tokens to patch sequences.

    Set deep=True for deep VPT (new prompts at every block in deep_layers).
    Set deep=False for shallow VPT (prompts inserted once, before the first block).
    Prompts sit after the CLS / register tokens and are removed after the last block.
    """
    method: Literal["visual_prompt_tuning"] = "visual_prompt_tuning"
    num_tokens: int = Field(default=20, ge=1)
    deep: bool = True
    project_dim: Optional[int] = None
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    init_scale: float = 1.0
    # Which transformer blocks receive new prompts (None = all; indices must exist). Only used when deep=True.
    deep_layers: Optional[List[int]] = None


# ---------------------------------------------------------------------------
# Discriminated union — the single type used everywhere
# ---------------------------------------------------------------------------

PeftConfig = Annotated[
    Union[
        LinearProbingConfig,
        FullFinetuningConfig,
        PartialFinetuningConfig,
        BitFitConfig,
        LNTuningConfig,
        SSFConfig,
        DiffFitConfig,
        LoraConfig,
        AdaLoraConfig,
        LoHaConfig,
        LoKrConfig,
        OFTConfig,
        BOFTConfig,
        VeRAConfig,
        IA3Config,
        FourierFTConfig,
        AdaptFormerConfig,
        ConvpassConfig,
        RepAdapterConfig,
        FacTConfig,
        GPSConfig,
        VisualPromptTuningConfig,
    ],
    Field(discriminator="method"),
]
