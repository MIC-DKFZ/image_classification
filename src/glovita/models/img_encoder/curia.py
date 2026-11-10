from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from glovita.models.img_encoder.common import adapt_hf_input_channels, hf_num_prefix_tokens
from glovita.models.img_encoder.transformer import disable_unused_hf_parameters


class CuriaEncoder(nn.Module):
    """Curia / Curia-2 radiology ViT (DINOv2 architecture, 1-channel 2D slices) from Hugging Face.

    `normalize="zscore"` z-scores every image over all its channels and pixels inside the forward
    pass, as Curia's preprocessing does per slice (preprocess_curia_slices without the resize and the
    HU clip), so end-to-end training sees inputs like pretraining. "none" expects inputs that are
    already normalised (e.g. by preprocess_curia_slices). With `input_channels=None` any channel
    count is accepted: multi-channel images (e.g. RGB) are averaged into Curia's single channel, which
    equals the pretrained patch embedding spread evenly over the channels. An explicit
    `input_channels` instead adapts the patch embedding to that many channels (trainable per channel).
    """

    def __init__(
        self,
        type: str = "raidium/curia-2",
        pretrained: bool = True,
        input_channels: int | None = None,
        drop_path_rate: float = 0.0,
        normalize: Literal["zscore", "none"] = "none",
    ):
        super().__init__()
        if normalize not in ("zscore", "none"):
            raise ValueError(f"Unknown Curia normalize={normalize!r}; expected 'zscore' or 'none'.")
        if pretrained:
            self.model = AutoModel.from_pretrained(type, drop_path_rate=drop_path_rate)
        else:
            cfg = AutoConfig.from_pretrained(type, drop_path_rate=drop_path_rate)
            self.model = AutoModel.from_config(cfg)
        self.average_channels = input_channels is None
        if input_channels is not None and input_channels != self.model.config.num_channels:
            self._adapt_input_channels(input_channels)
        # the mask token (masked-image-modelling pretraining) is never used here: not a trainable parameter (DDP)
        disable_unused_hf_parameters(self.model)
        self.normalize = normalize
        self.output_dim = int(self.model.config.hidden_size)
        self.features_are_tokens = True
        self.num_prefix_tokens = hf_num_prefix_tokens(self.model)

    def _adapt_input_channels(self, input_channels: int) -> None:
        # spread the pretrained 1-channel patch embedding evenly over all input channels
        adapt_hf_input_channels(self.model, input_channels)

    def forward_features(self, x):
        if self.average_channels and x.shape[1] != self.model.config.num_channels:
            if self.model.config.num_channels != 1:
                raise ValueError(f"Curia expects {self.model.config.num_channels} channels, got {x.shape[1]}.")
            x = x.mean(dim=1, keepdim=True)
        if self.normalize == "zscore":
            x = zscore_images(x)
        # (B, 1 + num_patches, D): layer-normed CLS token followed by the patch tokens
        return self.model(pixel_values=x).last_hidden_state


def zscore_images(x: torch.Tensor, eps: float = 1e-6, hold_std: bool = False) -> torch.Tensor:
    """Z-score each image of a batch (B, C, H, W) over all its channels and pixels; constant images are only centred."""
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True)
    if hold_std:
        std = std.detach()
    return torch.where(std < eps, x - mean, (x - mean) / std.clamp_min(eps))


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
    # constant slices are only centred, as in the processor
    return zscore_images(x, eps=eps, hold_std=hold_std)
