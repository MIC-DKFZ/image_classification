from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from glovita.models.img_encoder.common import replace_first_conv


class Dinov2Encoder(nn.Module):
    """DINOv2 from torch.hub; returns the normed CLS token followed by the normed patch tokens (registers left out)."""

    def __init__(self, type: str, pretrained: bool = True, weight_dir: Path | None = None, input_channels: int = 3):
        super().__init__()
        load_kwargs = {"pretrained": pretrained}
        self.model = torch.hub.load("facebookresearch/dinov2", type, **load_kwargs)
        if weight_dir is not None:
            state_dict = torch.load(Path(weight_dir) / f"{type}.pth", map_location="cpu")
            self.model.load_state_dict(state_dict, strict=True)
        if hasattr(self.model, "mask_token"):
            del self.model.mask_token
        if input_channels != 3:
            if not replace_first_conv(self.model.patch_embed, input_channels, (nn.Conv2d,), 3):
                raise ValueError(f"Could not adapt {type!r} to {input_channels} input channels.")
            if hasattr(self.model.patch_embed, "in_chans"):
                self.model.patch_embed.in_chans = input_channels
        self.output_dim = int(self.model.embed_dim)
        self.features_are_tokens = True
        self.num_prefix_tokens = 1

    def forward_features(self, x):
        features = self.model.forward_features(x)
        cls_token = features["x_norm_clstoken"]
        patch_tokens = features["x_norm_patchtokens"]
        return torch.cat([cls_token.unsqueeze(1), patch_tokens], dim=1)
