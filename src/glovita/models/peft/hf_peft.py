"""Shared wrapping for the methods implemented by the Hugging Face ``peft`` library.

LoRA/DoRA, AdaLoRA, LoHa, LoKr, OFT, BOFT, VeRA, IA3 and FourierFT all replace ``model.model``
with a ``PeftModel``. Target names are resolved to full module names of the transformer blocks
(see :mod:`glovita.models.peft.arch`), so only block layers are adapted, never e.g. a pooler.
peft marks the adapter parameters (and the configured biases) trainable and freezes the rest of
the backbone; the classification head is unfrozen by module.
"""
from __future__ import annotations

import torch.nn as nn
from peft import get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer

from glovita.models.peft.arch import resolve_target_modules, unfreeze_head


def resolve_targets(model: nn.Module, names, method: str) -> list[str]:
    return resolve_target_modules(model.model, names, method)


def apply_hf_peft(model: nn.Module, peft_config) -> None:
    """Wrap ``model.model`` with *peft_config*; everything but adapters and head is frozen."""
    model.model = get_peft_model(model.model, peft_config)
    _patch_peft_linear_compat(model.model)
    unfreeze_head(model)


def _patch_peft_linear_compat(peft_model: nn.Module) -> None:
    """Proxy in_features/out_features onto PEFT-wrapped layers that omit them.

    Some wrappers (LoHa, LoKr) do not delegate nn.Linear attributes, and some backbones read
    e.g. ``self.qkv.in_features`` inside their forward pass.
    """
    for module in peft_model.modules():
        if isinstance(module, BaseTunerLayer) and hasattr(module, "base_layer"):
            base = module.base_layer
            if not hasattr(module, "in_features") and hasattr(base, "in_features"):
                module.in_features = base.in_features
            if not hasattr(module, "out_features") and hasattr(base, "out_features"):
                module.out_features = base.out_features
