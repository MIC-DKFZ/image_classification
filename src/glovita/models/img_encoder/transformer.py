from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

from glovita.models.img_encoder.common import adapt_hf_input_channels, hf_num_prefix_tokens, parameters_to_buffers


def disable_unused_hf_parameters(model: nn.Module) -> None:
    """Turn the parts of a Hugging Face vision model that glovita's forward never uses into buffers (DDP).

    The pooler of ViT-style models (glovita pools last_hidden_state itself) and the mask token of the
    embeddings (only used with bool_masked_pos, i.e. masked-image-modelling pretraining).
    """
    unused = []
    pooler = getattr(model, "pooler", None)
    if isinstance(pooler, nn.Module):
        unused += [f"pooler.{name}" for name, _ in pooler.named_parameters()]
    embeddings = getattr(model, "embeddings", None)
    if isinstance(getattr(embeddings, "mask_token", None), nn.Parameter):
        unused.append("embeddings.mask_token")
    parameters_to_buffers(model, unused)


class TransformerEncoder(nn.Module):
    """Hugging Face vision encoder (ViT, DeiT, DINOv2, ViT-MAE, ...) returning last_hidden_state tokens.

    Random patch masking is switched off for models that have it (ViT-MAE: mask_ratio=0 and patches in
    their original order), so all patch tokens are returned, deterministically.
    """

    def __init__(
        self,
        type: str,
        pretrained: bool,
        input_channels: int,
        model_kwargs: dict | None = None,
    ):
        super().__init__()
        model_kwargs = dict(model_kwargs or {})
        config, unused_kwargs = AutoConfig.from_pretrained(type, return_unused_kwargs=True, **model_kwargs)
        self.random_masking = hasattr(config, "mask_ratio")
        if self.random_masking:
            config.mask_ratio = 0.0
        if pretrained:
            self.model = AutoModel.from_pretrained(type, config=config, **unused_kwargs)
        else:
            self.model = AutoModel.from_config(config, **unused_kwargs)
        if hasattr(self.model.config, "num_channels") and input_channels != self.model.config.num_channels:
            adapt_hf_input_channels(self.model, input_channels)
        disable_unused_hf_parameters(self.model)

        self.output_dim = self._infer_embed_dim()
        self.features_are_tokens = True
        self.num_prefix_tokens = hf_num_prefix_tokens(self.model)

    def _infer_embed_dim(self) -> int:
        if hasattr(self.model, "config") and hasattr(self.model.config, "hidden_size"):
            return int(self.model.config.hidden_size)
        if hasattr(self.model, "norm"):
            return int(self.model.norm.normalized_shape[0])
        if hasattr(self.model, "layernorm"):
            return int(self.model.layernorm.normalized_shape[0])
        raise RuntimeError(
            "Could not infer embedding dimension from transformer encoder."
        )

    def _identity_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Masking noise that keeps the patches in order (ViT-MAE shuffles them by argsort(noise))."""
        patch_size = self.model.config.patch_size
        patch_size = patch_size if isinstance(patch_size, (tuple, list)) else (patch_size, patch_size)
        num_patches = (x.shape[-2] // patch_size[0]) * (x.shape[-1] // patch_size[1])
        return torch.arange(num_patches, device=x.device, dtype=torch.float32).expand(x.shape[0], -1)

    def forward_features(self, x):
        if self.random_masking:
            return self.model(x, noise=self._identity_noise(x)).last_hidden_state
        return self.model(x).last_hidden_state
