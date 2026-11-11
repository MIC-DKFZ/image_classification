import warnings

import torch
from peft import AdaLoraConfig

from glovita.models.peft.hf_peft import apply_hf_peft, resolve_targets

# Default schedule as fractions of the optimizer steps: full init rank for the first 10% (warm-up),
# rank budget reduced cubically until the last 20%, which train with the final allocation.
DEFAULT_TINIT_FRACTION = 0.1
DEFAULT_TFINAL_FRACTION = 0.2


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
        adalora_tfinal=None,
        *args, **kwargs,
    ):
        adalora_config = AdaLoraConfig(
            target_r=adalora_rank,
            init_r=adalora_init_rank,
            lora_alpha=adalora_alpha,
            lora_dropout=adalora_dropout,
            target_modules=resolve_targets(self, adalora_target_modules, "adalora"),
            use_rslora=use_rslora,
            init_lora_weights=init_lora_weights,
            bias=lora_bias,
            orth_reg_weight=adalora_orth_reg_weight,
            beta1=adalora_beta1,
            beta2=adalora_beta2,
            tinit=adalora_tinit or 0,
            tfinal=adalora_tfinal or 0,
            deltaT=adalora_deltaT,
            # Placeholder: AdaLoraConfig requires total_step > tinit + tfinal;
            # maybe_setup_adalora sets the real value (and the default tinit / tfinal).
            total_step=(adalora_tinit or 0) + (adalora_tfinal or 0) + 1,
        )
        apply_hf_peft(self, adalora_config)
        # None: derived from the number of optimizer steps in maybe_setup_adalora
        self._adalora_schedule = (adalora_tinit, adalora_tfinal)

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
    tinit, tfinal = getattr(base_model, "_adalora_schedule", (None, None))
    for config in peft_model.peft_config.values():
        if tinit is None:
            config.tinit = int(DEFAULT_TINIT_FRACTION * total_steps)
        if tfinal is None:
            config.tfinal = int(DEFAULT_TFINAL_FRACTION * total_steps)
        if total_steps <= config.tinit + config.tfinal:
            raise ValueError(f"AdaLoRA needs more than tinit + tfinal = {config.tinit + config.tfinal} steps, got {total_steps}.")
        config.total_step = total_steps

    # the step counter lives on the model so last.pt can save it (adalora_state_dict / load_adalora_state)
    base_model._adalora_step = 0

    def _after_step(optimizer, args, kwargs):
        # kthvalue has no deterministic CUDA impl; disable briefly if needed
        det = torch.are_deterministic_algorithms_enabled()
        if det:
            torch.use_deterministic_algorithms(False)
        try:
            peft_model.base_model.update_and_allocate(base_model._adalora_step)
        finally:
            if det:
                torch.use_deterministic_algorithms(True)
        base_model._adalora_step += 1

    # Hook the wrapped torch optimizer: Accelerate only calls its step() on real (synced) steps,
    # and the hook runs before zero_grad(), so the gradients for the importance scores are still there.
    getattr(optimizer, "optimizer", optimizer).register_step_post_hook(_after_step)

    if accelerator.is_main_process:
        config = next(iter(peft_model.peft_config.values()))
        print(f"[AdaLoRA] Rank allocation over {total_steps} optimizer steps (tinit={config.tinit}, tfinal={config.tfinal}).")


_ALLOCATOR_STATS = ("ipt", "exp_avg_ipt", "exp_avg_unc")


def adalora_state_dict(model, accelerator) -> dict | None:
    """AdaLoRA's schedule position, importance statistics and rank pattern (None without AdaLoRA)."""
    base_model = accelerator.unwrap_model(model)
    if not hasattr(base_model, "_adalora_step"):
        return None
    peft_model = base_model.model
    allocator = peft_model.base_model.rankallocator
    state = {"step": int(base_model._adalora_step)}
    for key in _ALLOCATOR_STATS:
        state[key] = {name: value.detach().cpu() for name, value in getattr(allocator, key).items()}
    state["rank_pattern"] = {
        adapter: config.rank_pattern for adapter, config in peft_model.peft_config.items()
    }
    return state


def load_adalora_state(model, accelerator, state: dict | None) -> None:
    """Restore ``adalora_state_dict`` output after ``maybe_setup_adalora`` (rank allocation continues where it stopped)."""
    base_model = accelerator.unwrap_model(model)
    if not hasattr(base_model, "_adalora_step"):
        return
    if state is None:
        warnings.warn("The resumed checkpoint has no AdaLoRA state: the rank-allocation schedule restarts at step 0.")
        return
    peft_model = base_model.model
    allocator = peft_model.base_model.rankallocator
    params = dict(peft_model.base_model.model.named_parameters())  # the names the allocator uses
    for key in _ALLOCATOR_STATS:
        setattr(allocator, key, {
            name: value.to(params[name].device) if name in params else value
            for name, value in state[key].items()
        })
    for adapter, pattern in state.get("rank_pattern", {}).items():
        if adapter in peft_model.peft_config:
            peft_model.peft_config[adapter].rank_pattern = pattern
    base_model._adalora_step = int(state["step"])
