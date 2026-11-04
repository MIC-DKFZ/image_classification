import torch
from peft import get_peft_model, AdaLoraConfig
from glovita.models.peft.arch import PRIMUS_MODULE_MAPPING, backbone_arch_name, resolve_target_modules


MODEL_TO_ARCH_MAPPING = {
    "VisionTransformer": "VisionTransformer",
    "DinoVisionTransformer": "DinoVisionTransformer",
    "DINOv3ViTModel": "DINOv3ViTModel",
    "ViTModel": "ViTModel",
    "ViTMAEModel": "ViTModel",
    "Eva": "Eva",
    "Primus": "Primus",
}

MODULE_MAPPING = {
    "VisionTransformer": {
        "attn.proj":  "attn.proj",
        "attn.q_proj": "attn.qkv",  # only exists as qkv, q/k/v usually fused in timm
        "attn.k_proj": "attn.qkv",  # only exists as qkv, q/k/v usually fused in timm
        "attn.v_proj": "attn.qkv",  # only exists as qkv, q/k/v usually fused in timm
        "mlp.fc1":    "mlp.fc1",
        "mlp.fc1_g":  "mlp.fc1_g",  # exists only in gated variants
        "mlp.fc1_x":  "mlp.fc1_x",  # exists only in gated variants
        "mlp.fc2":    "mlp.fc2",
    },
    "DinoVisionTransformer": {
        "attn.proj":  "attn.proj",
        "attn.q_proj": "attn.qkv",
        "attn.k_proj": "attn.qkv",
        "attn.v_proj": "attn.qkv",
        "mlp.fc1":    "mlp.fc1",
        "mlp.fc1_g":  "mlp.fc1_g",
        "mlp.fc1_x":  "mlp.fc1_x",
        "mlp.fc2":    "mlp.fc2",
    },
    "DINOv3ViTModel": {
        "attn.proj":  "attention.o_proj",
        "attn.q_proj": "attention.q_proj",
        "attn.k_proj": "attention.k_proj",
        "attn.v_proj": "attention.v_proj",
        "mlp.fc1":    "mlp.up_proj",
        "mlp.fc1_g":  "mlp.up_proj",
        "mlp.fc1_x":  "mlp.up_proj",
        "mlp.fc2":    "mlp.down_proj",
    },
    "ViTModel": {
        "attn.proj":  "attention.output.dense",
        "attn.q_proj": "attention.attention.query",
        "attn.k_proj": "attention.attention.key",
        "attn.v_proj": "attention.attention.value",
        "mlp.fc1":    "intermediate.dense",
        "mlp.fc1_g":  "intermediate.dense",
        "mlp.fc1_x":  "intermediate.dense",
        "mlp.fc2":    "output.dense",
    },
    "Eva": {
        "attn.proj":  "attn.proj",
        "attn.q_proj": "attn.q_proj",
        "attn.k_proj": "attn.k_proj",
        "attn.v_proj": "attn.v_proj",
        "mlp.fc1":    "mlp.fc1",
        "mlp.fc1_g":  "mlp.fc1_g",
        "mlp.fc1_x":  "mlp.fc1_x",
        "mlp.fc2":    "mlp.fc2",
    },
    "Primus": PRIMUS_MODULE_MAPPING,
}


class AdaLoRA:
    """
    AdaLoRA — Adaptive Low-Rank Adaptation (ICLR 2023).

    Extends LoRA by parameterising weight updates in SVD form (P·Λ·Q) and
    dynamically pruning singular values based on importance scores, so rank
    budget is redistributed across layers during training rather than fixed.

    Training: `maybe_setup_adalora` (called by the trainer before the first step)
    sets the step budget and runs `update_and_allocate` after every optimizer
    step, so importance scores are updated and rank is reallocated. The
    orthogonal regularization of P and Q is added to the model's auxiliary loss.

    Paper: https://arxiv.org/abs/2303.10512
    """

    def __init__(
        self,
        adalora_rank,         # target rank after pruning
        adalora_init_rank,    # initial rank before pruning (should be >= adalora_rank)
        adalora_alpha,
        adalora_dropout,
        adalora_target_modules,
        use_rslora,
        init_lora_weights,
        lora_bias,
        adalora_orth_reg_weight,
        adalora_beta1,
        adalora_beta2,
        adalora_tinit,
        adalora_deltaT,
        *args, **kwargs,
    ):
        target_arch = MODEL_TO_ARCH_MAPPING[backbone_arch_name(self.model)]
        module_mapping = MODULE_MAPPING[target_arch]
        adalora_target_modules = resolve_target_modules(module_mapping, adalora_target_modules)

        adalora_config = AdaLoraConfig(
            target_r=adalora_rank,
            init_r=adalora_init_rank,
            lora_alpha=adalora_alpha,
            lora_dropout=adalora_dropout,
            target_modules=adalora_target_modules,
            use_rslora=use_rslora,
            init_lora_weights=init_lora_weights,
            bias=lora_bias,
            orth_reg_weight=adalora_orth_reg_weight,
            beta1=adalora_beta1,
            beta2=adalora_beta2,
            tinit=adalora_tinit,
            deltaT=adalora_deltaT,
            # Placeholder: AdaLoraConfig requires total_step > tinit + tfinal (tfinal defaults to 0);
            # maybe_setup_adalora sets the real value.
            total_step=adalora_tinit + 1,
        )

        self.model = get_peft_model(self.model, adalora_config)

        for param in self.model.parameters():
            param.requires_grad = False

        unfreeze_subs = ["head", "classifier", "cls_head", "lora"]
        if lora_bias == "all":
            unfreeze_subs.append(".bias")
        elif lora_bias == "lora_only":
            unfreeze_subs.append("base_layer.bias")

        for name, param in self.model.named_parameters():
            if any(sub in name for sub in unfreeze_subs):
                param.requires_grad = True

        self._adalora_orth_reg_weight = adalora_orth_reg_weight
        self.register_forward_hook(_add_orth_reg_loss)


def _add_orth_reg_loss(module, inputs, output):
    """Add AdaLoRA's orthogonal regularization of P (lora_A) and Q (lora_B) to the auxiliary loss while training."""
    weight = module._adalora_orth_reg_weight
    if not module.training or weight == 0:
        return
    regs = []
    for name, param in module.model.named_parameters():
        if ("lora_A" in name or "lora_B" in name) and param.requires_grad:
            cov = param @ param.T if "lora_A" in name else param.T @ param
            regs.append(torch.norm(cov - torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype), p="fro"))
    if regs:
        reg = weight * torch.stack(regs).mean()
        module.latest_aux_loss = reg if module.latest_aux_loss is None else module.latest_aux_loss + reg


def maybe_setup_adalora(model, optimizer, total_steps: int, accelerator) -> None:
    """Set AdaLoRA's step budget and run its rank allocation after every optimizer step."""
    base_model = accelerator.unwrap_model(model)
    if not hasattr(base_model, "_adalora_orth_reg_weight"):
        return
    peft_model = base_model.model
    for config in peft_model.peft_config.values():
        if total_steps <= config.tinit + config.tfinal:
            raise ValueError(f"AdaLoRA needs more than tinit + tfinal = {config.tinit + config.tfinal} steps, got {total_steps}.")
        config.total_step = total_steps

    step = 0

    def _after_step(optimizer, args, kwargs):
        nonlocal step
        # kthvalue has no deterministic CUDA impl; disable briefly if needed
        det = torch.are_deterministic_algorithms_enabled()
        if det:
            torch.use_deterministic_algorithms(False)
        try:
            peft_model.base_model.update_and_allocate(step)
        finally:
            if det:
                torch.use_deterministic_algorithms(True)
        step += 1

    # Hook the wrapped torch optimizer: Accelerate only calls its step() on real (synced) steps,
    # and the hook runs before zero_grad(), so the gradients for the importance scores are still there.
    getattr(optimizer, "optimizer", optimizer).register_step_post_hook(_after_step)

    if accelerator.is_main_process:
        print(f"[AdaLoRA] Rank allocation over {total_steps} optimizer steps.")
