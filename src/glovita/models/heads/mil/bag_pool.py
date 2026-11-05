from __future__ import annotations

import torch
import torch.nn as nn

from glovita.models.heads.mil.clam import _unpack_bag_input


class BagPoolHead(nn.Module):
    """Linear probe over MIL bags: masked mean / max pooling over the instances, then a linear layer."""

    consumes_raw_features = True

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        pooling: str = "mean",
        dropout: float = 0.0,
        init_std: float | None = None,
    ):
        super().__init__()
        if pooling not in ("mean", "max", "mean_max"):
            raise ValueError(f"Unsupported bag pooling {pooling!r}.")
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * input_dim if pooling == "mean_max" else input_dim, num_classes)
        if init_std is not None:
            nn.init.normal_(self.fc.weight, mean=0.0, std=init_std)
            nn.init.zeros_(self.fc.bias)

    def pool(self, x: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
        features, mask = _unpack_bag_input(x)
        if features.ndim == 2:
            features = features.unsqueeze(0)
            mask = None if mask is None else mask.unsqueeze(0)
        if mask is None:
            mask = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
        valid = mask.unsqueeze(-1)
        pooled = []
        if self.pooling in ("mean", "mean_max"):
            pooled.append((features * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1))
        if self.pooling in ("max", "mean_max"):
            pooled.append(features.masked_fill(~valid, torch.finfo(features.dtype).min).amax(dim=1))
        return torch.cat(pooled, dim=-1)

    def forward(self, x: torch.Tensor | dict[str, torch.Tensor], *, label: torch.Tensor | None = None) -> torch.Tensor:
        _ = label  # bag labels are only used by heads with auxiliary losses
        return self.fc(self.dropout(self.pool(x)))

    # explanations (used by glovita.explain)

    def lrp_linearized(self, features: torch.Tensor) -> torch.Tensor:
        """The pooled feature is linear in the instance features, so these carry the relevance directly."""
        return features

    @torch.no_grad()
    def explain_instances(self, features: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Exact decomposition of the score `target @ logits` of one unpadded bag (N, D): score = sum(lrp) + bias.

        Mean pooling gives every instance the share w . x_i / N; max pooling gives each feature channel's
        contribution to the instance holding the maximum. `lrp_scale` (N, D) is the relevance per unit feature.
        """
        num_instances, dim = features.shape
        weight = target.to(features) @ self.fc.weight
        scale = torch.zeros_like(features)
        if self.pooling in ("mean", "mean_max"):
            scale += weight[:dim] / num_instances
        if self.pooling in ("max", "mean_max"):
            scale[features.argmax(dim=0), torch.arange(dim)] += weight[-dim:]
        return {
            "score": target.to(features) @ self(features)[0],
            "bias": target.to(features) @ self.fc.bias,
            "lrp": (scale * features).sum(dim=-1),
            "lrp_scale": scale,
        }
