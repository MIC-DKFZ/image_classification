from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from glovita.models.img_encoder.common import parameter_to_buffer, replace_first_conv


def dinov3_hub_name(type: str) -> str:
    """torch.hub entry point of a DINOv3 model id: `dinov3_vitb16_pretrain_lvd1689m` -> `dinov3_vitb16`,
    `dinov3_convnext_tiny` -> `dinov3_convnext_tiny` (the weight-file suffix after `_pretrain` is dropped)."""
    return type.split("_pretrain")[0]


class Dinov3Encoder(nn.Module):
    """DINOv3 (ViT or ConvNeXt) from torch.hub; returns the normed CLS token followed by the normed patch tokens."""

    def __init__(self, type: str, pretrained: bool = True, weight_dir: Path | None = None, input_channels: int = 3):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov3", dinov3_hub_name(type), pretrained=pretrained)
        if weight_dir is not None:
            state_dict = torch.load(Path(weight_dir) / f"{type}.pth", map_location="cpu")
            self.model.load_state_dict(state_dict, strict=True)
        # only used for masked-image-modelling pretraining: not a trainable parameter here (DDP)
        parameter_to_buffer(self.model, "mask_token")
        if input_channels != 3:
            if not replace_first_conv(self.model, input_channels, (nn.Conv2d,), 3):
                raise ValueError(f"Could not adapt {type!r} to {input_channels} input channels.")
            if hasattr(getattr(self.model, "patch_embed", None), "in_chans"):
                self.model.patch_embed.in_chans = input_channels
        self.output_dim = int(self.model.embed_dim)
        self.features_are_tokens = True
        self.num_prefix_tokens = 1

    def forward_features(self, x):
        features = self.model.forward_features(x)
        cls_token = features["x_norm_clstoken"]
        patch_tokens = features["x_norm_patchtokens"]
        return torch.cat([cls_token.unsqueeze(1), patch_tokens], dim=1)
