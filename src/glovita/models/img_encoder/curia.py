from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class CuriaEncoder(nn.Module):
    """Curia / Curia-2 radiology ViT (DINOv2 architecture, 1-channel 2D slices) from Hugging Face."""

    def __init__(
        self,
        type: str = "raidium/curia-2",
        pretrained: bool = True,
        input_channels: int = 1,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        if pretrained:
            self.model = AutoModel.from_pretrained(type, drop_path_rate=drop_path_rate)
        else:
            cfg = AutoConfig.from_pretrained(type, drop_path_rate=drop_path_rate)
            self.model = AutoModel.from_config(cfg)
        if input_channels != self.model.config.num_channels:
            self._adapt_input_channels(input_channels)
        self.output_dim = int(self.model.config.hidden_size)
        self.features_are_tokens = True

    def _adapt_input_channels(self, input_channels: int) -> None:
        # spread the pretrained 1-channel patch embedding evenly over all input channels
        proj = self.model.embeddings.patch_embeddings.projection
        weight = proj.weight.data.mean(dim=1, keepdim=True).repeat(1, input_channels, 1, 1) / input_channels
        new_proj = nn.Conv2d(input_channels, proj.out_channels, proj.kernel_size, proj.stride, bias=proj.bias is not None)
        new_proj.weight.data.copy_(weight)
        if proj.bias is not None:
            new_proj.bias.data.copy_(proj.bias.data)
        self.model.embeddings.patch_embeddings.projection = new_proj
        self.model.embeddings.patch_embeddings.num_channels = input_channels
        self.model.config.num_channels = input_channels

    def forward_features(self, x):
        # (B, 1 + num_patches, D): layer-normed CLS token followed by the patch tokens
        return self.model(pixel_values=x).last_hidden_state


def preprocess_curia_slices(
    slices: torch.Tensor,
    size: int = 512,
    clip_below_air: bool = True,
    eps: float = 1e-6,
    hold_std: bool = False,
) -> torch.Tensor:
    """Batched GPU version of the CuriaImageProcessor for 2D slices.

    `slices` is (B, H, W) in HU (CT), already in the plane orientation Curia expects (PL axial,
    IL coronal, IP sagittal). Same steps as the processor: bicubic antialiased resize to
    (size, size), optional clip at -1000 HU, per-slice z-score. Returns (B, 1, size, size).
    The HF processor scales int16 inputs to [-1, 1] before its clip, which makes the clip a no-op
    there; here it is applied in HU, as in the pretraining pipeline its docstring describes.
    `hold_std` detaches the z-score denominator (LN-rule of LRP, used by glovita.explain); the values are unchanged.
    """
    x = slices.float().unsqueeze(1)
    if x.shape[-2:] != (size, size):
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
    if clip_below_air:
        x = x.clamp_min(-1000.0)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True)
    if hold_std:
        std = std.detach()
    # constant slices are only centred, as in the processor
    return torch.where(std < eps, x - mean, (x - mean) / std.clamp_min(eps))
