"""Optimizer factory: parameter groups (weight decay, layer-wise LR decay) and the Muon/AdamW hybrid."""
from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn as nn

from glovita.configs.optimizer import OptimizerConfig

# Parameters that are not weight matrices although they may have ndim > 1: learned tokens and position embeddings.
_TOKEN_PATTERN = re.compile(
    r"(^|\.)(cls_token|reg_token|register_tokens|dist_token|mask_token|pos_embed\w*|position_embeddings?|absolute_pos_embed|"
    r"relative_position_bias_table)$"
)


def is_token_or_pos_embed(name: str) -> bool:
    """Whether a parameter is a learned token (cls / register / distillation / mask) or a position embedding."""
    return _TOKEN_PATTERN.search(name) is not None


def is_no_decay(name: str, param: nn.Parameter) -> bool:
    """Parameters excluded from weight decay by ``undecay_norm``: 1-D ones (biases, norm scales), tokens, position embeddings."""
    return param.ndim <= 1 or is_token_or_pos_embed(name)


def build_optimizer(model: nn.Module, config: OptimizerConfig) -> torch.optim.Optimizer:
    """Construct an optimizer from *config*.

    Parameter grouping (only trainable parameters):
    1. **layer_wise_lr_decay** — decaying LR with block depth in the backbone (``model.model``, or the model itself);
       head and other parameters outside the backbone get the base LR. Combines with ``undecay_norm``.
    2. **undecay_norm** — zero weight decay for 1-D parameters, tokens and position embeddings.
    3. **default** — all trainable parameters in a single group.
    Muon splits every group into its 2-D backbone weight matrices (Muon) and the rest (AdamW).
    """
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if config.layer_wise_lr_decay is not None:
        groups = _get_layerwise_lr_params(
            model,
            base_lr=config.lr,
            weight_decay=config.weight_decay,
            layer_decay=config.layer_wise_lr_decay,
            undecay_norm=config.undecay_norm,
        )
    elif config.undecay_norm:
        groups = [
            {"params": [p for n, p in named if not is_no_decay(n, p)], "weight_decay": config.weight_decay},
            {"params": [p for n, p in named if is_no_decay(n, p)], "weight_decay": 0.0},
        ]
    else:
        groups = [{"params": [p for _, p in named]}]
    groups = [g for g in groups if g["params"]]

    kwargs: dict[str, Any] = {"lr": config.lr, "weight_decay": config.weight_decay}

    if config.name == "SGD":
        kwargs["momentum"] = 0.9
        kwargs["nesterov"] = config.nesterov
        return torch.optim.SGD(groups, **kwargs)
    if config.name == "Adam":
        return torch.optim.Adam(groups, **kwargs)
    if config.name == "AdamW":
        return torch.optim.AdamW(groups, **kwargs)
    if config.name == "RMSprop":
        from timm.optim import RMSpropTF
        return RMSpropTF(groups, **kwargs)
    if config.name == "Madgrad":
        from madgrad import MADGRAD
        kwargs["momentum"] = 0.9
        return MADGRAD(groups, **kwargs)
    if config.name == "Muon":
        return _build_muon_hybrid(model, groups, config)

    raise ValueError(f"Unknown optimizer: {config.name!r}")


def _backbone(model: nn.Module) -> nn.Module:
    return getattr(model, "model", model)


def _get_layerwise_lr_params(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    layer_decay: float,
    undecay_norm: bool = False,
) -> list[dict[str, Any]]:
    """BERT-style layer-wise LR decay for transformer backbones (timm, Hugging Face, PRIMUS/Eva, torch-hub DINO).

    The transformer blocks are found by structure (glovita.models.peft.arch.find_blocks), also inside PEFT
    wrappers. Depth in the backbone (``model.model`` if present, else ``model``):
      parameters before the first block (patch embedding), class / register tokens, position embeddings → 0
      parameters of block i                                                                         → i + 1
      everything after the last block (final norm, fc_norm, ...)                                    → n_blocks + 1
    Parameters outside the backbone (classification head, adapters such as FacT / VPT) get the base LR.

    LR = base_lr × layer_decay^(n_blocks + 1 - depth)
    """
    from glovita.models.peft.arch import find_blocks

    backbone = _backbone(model)
    block_names = [name for name, _, _ in find_blocks(backbone)]
    if not block_names:
        raise ValueError(
            f"layer_wise_lr_decay needs a transformer backbone; no transformer blocks were found in {type(backbone).__name__}."
        )
    n_blocks = len(block_names)
    max_depth = n_blocks + 1
    depths: dict[int, int] = {}
    seen_block = False
    for backbone_name, param in backbone.named_parameters():
        index = next((i for i, prefix in enumerate(block_names) if backbone_name.startswith(prefix + ".")), None)
        if index is not None:
            depths[id(param)] = index + 1
            seen_block = True
        elif is_token_or_pos_embed(backbone_name) or not seen_block:
            depths[id(param)] = 0
        else:
            depths[id(param)] = max_depth
    backbone_names = {id(p): name for name, p in backbone.named_parameters()}

    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        backbone_name = backbone_names.get(id(param))
        scale = 1.0 if backbone_name is None else layer_decay ** (max_depth - depths[id(param)])
        decay = 0.0 if undecay_norm and is_no_decay(backbone_name or name, param) else weight_decay
        groups.setdefault((scale, decay), []).append(param)

    return [
        {"params": params, "lr": base_lr * scale, "lr_scale": scale, "weight_decay": decay}
        for (scale, decay), params in sorted(groups.items())
    ]


def _build_muon_hybrid(model: nn.Module, groups: list[dict[str, Any]], config: OptimizerConfig) -> torch.optim.Optimizer:
    """Muon for the 2-D weight matrices of the backbone, AdamW for all other parameters (head, embeddings, 1-D)."""
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError(
            "Optimizer 'Muon' needs torch.optim.Muon (torch >= 2.9), which the installed torch "
            f"({torch.__version__}) does not provide. Upgrade torch or choose another optimizer."
        )
    backbone_names = {id(p): name for name, p in _backbone(model).named_parameters()}

    def use_muon(param: nn.Parameter) -> bool:
        name = backbone_names.get(id(param))
        return name is not None and param.ndim == 2 and not is_token_or_pos_embed(name) and "embed" not in name

    muon_groups, adamw_groups = [], []
    for group in groups:
        options = {k: v for k, v in group.items() if k != "params"}
        muon_params = [p for p in group["params"] if use_muon(p)]
        other_params = [p for p in group["params"] if not use_muon(p)]
        if muon_params:
            muon_groups.append({**options, "params": muon_params})
        if other_params:
            adamw_groups.append({**options, "params": other_params})
    if not muon_groups:
        raise ValueError("Optimizer 'Muon' found no trainable 2-D weight matrices in the backbone; use AdamW instead.")

    muon = torch.optim.Muon(
        muon_groups,
        lr=config.lr,
        weight_decay=config.weight_decay,
        momentum=config.muon_momentum,
        nesterov=config.nesterov,
        ns_coefficients=config.muon_ns_coefficients,
        eps=config.muon_eps,
        ns_steps=config.muon_ns_steps,
        adjust_lr_fn=config.muon_adjust_lr_fn,
    )
    adamw = torch.optim.AdamW(adamw_groups, lr=config.lr, weight_decay=config.weight_decay) if adamw_groups else None
    return HybridOptimizer([muon] + ([adamw] if adamw is not None else []))


class HybridOptimizer(torch.optim.Optimizer):
    """Several optimizers over disjoint parameters acting as one (shared param_groups for LR schedulers)."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]):
        self.optimizers = optimizers
        params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
        super().__init__([{"params": params}], defaults={})
        # the inner optimizers' own group dicts, so schedulers that change group["lr"] reach them
        self.param_groups = [group for opt in optimizers for group in opt.param_groups]
        self.defaults = {}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self.optimizers:
            opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for opt, state in zip(self.optimizers, state_dict["optimizers"], strict=True):
            opt.load_state_dict(state)
        self.param_groups = [group for opt in self.optimizers for group in opt.param_groups]
