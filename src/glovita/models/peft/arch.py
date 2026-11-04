"""Backbone lookup shared by the PEFT methods."""
from __future__ import annotations

import torch.nn as nn

# PRIMUS (nnFoundation ViT): timm EvaBlocks under `.eva.blocks` with separate q/k/v
# projections and a SwiGLU MLP (fc1_g, fc1_x -> fc2).
PRIMUS_MODULE_MAPPING = {
    "attn.proj": "attn.proj",
    "attn.q_proj": "attn.q_proj",
    "attn.k_proj": "attn.k_proj",
    "attn.v_proj": "attn.v_proj",
    "mlp.fc1": ("mlp.fc1_g", "mlp.fc1_x"),  # SwiGLU: both input projections
    "mlp.fc1_g": "mlp.fc1_g",
    "mlp.fc1_x": "mlp.fc1_x",
    "mlp.fc2": "mlp.fc2",
}


def backbone_arch_name(model: nn.Module) -> str:
    """Name used to look up *model* in the PEFT mapping tables; every PRIMUS variant maps to "Primus"."""
    try:
        from dynamic_network_architectures.architectures.primus import Primus
    except ImportError:
        Primus = None
    if Primus is not None and isinstance(model, Primus):
        return "Primus"
    return model.__class__.__name__


def resolve_target_modules(module_mapping: dict, names) -> list[str]:
    """Map generic target names to the backbone's module names; a name may map to several modules."""
    resolved = []
    for name in names:
        target = module_mapping[name]
        resolved.extend([target] if isinstance(target, str) else target)
    return list(dict.fromkeys(resolved))
