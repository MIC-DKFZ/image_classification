from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _double_conv_1d(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True),
    )


# channels of torchvision's r3d_18 / mc3_18 / r2plus1d_18 stages (stem, layer2, layer3, layer4)
_RESNET18_CHANNELS = (64, 128, 256, 512)


class FramewiseDecoder1D(nn.Module):
    """Temporal decoder for framewise video prediction from multi-scale 3D features.

    Expected input is a dict (or {"intermediates": dict}) with 5D feature maps (B, C, T, H, W) of four
    encoder stages, from fine to coarse: `stem_key`, `layer2_key`, `layer3_key`, `layer4_key`. Each
    stage is pooled over space, keeping its time axis; the coarsest one is upsampled in time over three
    steps (num_clip_frames // 3, num_clip_frames // 2, num_clip_frames frames, at least 1 each) and
    merged with the finer stages, like a 1D U-Net decoder. Returns (B, num_classes, num_clip_frames).
    `in_channels` are the channels of the four stages (default: ResNet-18 video models).
    """

    consumes_raw_features = True

    def __init__(
        self,
        num_classes: int,
        num_clip_frames: int = 3,
        stem_key: str = "stem",
        layer2_key: str = "layer2",
        layer3_key: str = "layer3",
        layer4_key: str = "layer4",
        in_channels: tuple[int, int, int, int] | list[int] | None = None,
    ):
        super().__init__()
        if num_clip_frames < 1:
            raise ValueError(f"num_clip_frames must be at least 1, got {num_clip_frames}.")
        self.stem_key = stem_key
        self.layer2_key = layer2_key
        self.layer3_key = layer3_key
        self.layer4_key = layer4_key
        self.keys = (stem_key, layer2_key, layer3_key, layer4_key)
        self.in_channels = tuple(int(c) for c in (in_channels or _RESNET18_CHANNELS))
        if len(self.in_channels) != 4:
            raise ValueError(f"FramewiseDecoder1D needs the channels of 4 stages, got {self.in_channels}.")
        c1, c3, c4, c5 = self.in_channels
        self.num_clip_frames = int(num_clip_frames)
        num_stages = 3
        self.lengths = tuple(max(1, self.num_clip_frames // (num_stages - i)) for i in range(num_stages))
        self.dconv_up3 = _double_conv_1d(c5 + c4, c4)
        self.dconv_up2 = _double_conv_1d(c4 + c3, c3)
        self.dconv_up1 = _double_conv_1d(c3 + c1, c1)
        self.conv_last = nn.Conv1d(c1, num_classes, kernel_size=1)

    @staticmethod
    def _temporal(x: torch.Tensor, length: int) -> torch.Tensor:
        """(B, C, T, H, W) -> (B, C, length): spatial mean, then the time axis pooled to `length` steps."""
        return F.adaptive_avg_pool1d(x.mean(dim=(-2, -1)), length)

    @staticmethod
    def _upsample(x: torch.Tensor, length: int) -> torch.Tensor:
        return F.interpolate(x, size=length, mode="linear", align_corners=True)

    def forward(self, features: dict[str, torch.Tensor], label=None) -> torch.Tensor:
        _ = label
        if "intermediates" in features:
            features = features["intermediates"]
        missing = [key for key in self.keys if key not in features]
        if missing:
            raise KeyError(
                f"FramewiseDecoder1D needs the encoder stages {missing}, got {sorted(features)}. "
                "Set the encoder's return_intermediates and intermediate_names and the head's *_key options."
            )
        stages = [features[key] for key in self.keys]
        for key, stage, channels in zip(self.keys, stages, self.in_channels):
            if stage.ndim != 5 or stage.shape[1] != channels:
                raise ValueError(
                    f"FramewiseDecoder1D expects stage {key!r} as (B, {channels}, T, H, W), got {tuple(stage.shape)}."
                )
        x1, x3, x4, x5 = stages
        len3, len2, len1 = self.lengths

        x = self._upsample(x5.mean(dim=(-2, -1)), len3)
        x = self.dconv_up3(torch.cat([x, self._temporal(x4, len3)], dim=1))
        x = self._upsample(x, len2)
        x = self.dconv_up2(torch.cat([x, self._temporal(x3, len2)], dim=1))
        x = self._upsample(x, len1)
        x = self.dconv_up1(torch.cat([x, self._temporal(x1, len1)], dim=1))
        return self.conv_last(x)
