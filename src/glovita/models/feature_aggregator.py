from __future__ import annotations

import torch


AGGREGATION_METHODS = ("cls_token", "avg", "sum", "mean_all", "joint")
_NEEDS_CLASS_TOKEN = ("cls_token", "joint")


def validate_aggregation(method: str, features_are_tokens: bool, num_prefix_tokens: int = 1) -> None:
    """Raise if `method` cannot be applied to the encoder's features."""
    if method not in AGGREGATION_METHODS:
        raise ValueError(f"Unknown feature aggregation method: {method!r}")
    if not features_are_tokens:
        if method == "joint":
            raise ValueError(
                "feature_aggregation_method='joint' needs token features (CLS token + patch tokens), "
                "but this encoder returns pooled features. Use another aggregation method."
            )
        return
    if method in _NEEDS_CLASS_TOKEN and num_prefix_tokens < 1:
        raise ValueError(
            f"feature_aggregation_method={method!r} needs a class token, but this encoder's tokens have none "
            "(num_prefix_tokens=0). Use 'avg', 'sum' or 'mean_all'."
        )


def aggregated_feature_dim(embed_dim: int, method: str, features_are_tokens: bool, num_prefix_tokens: int = 1) -> int:
    validate_aggregation(method, features_are_tokens, num_prefix_tokens)
    if not features_are_tokens:
        return embed_dim
    if method == "joint":
        return embed_dim * 2
    return embed_dim


def aggregate_features(x: torch.Tensor, method: str, num_prefix_tokens: int = 1) -> torch.Tensor:
    """Pool encoder features (B, D) or tokens (B, N, D) to (B, D') for a pooled head.

    Tokens are `num_prefix_tokens` prefix tokens (class token first, then e.g. distillation or register
    tokens) followed by the patch tokens. cls_token = the first (class) token; avg / sum = mean / sum of
    the patch tokens; mean_all = mean of the class token and the patch tokens (the other prefix tokens
    are left out); joint = class token concatenated with the mean patch token. 2D features are returned as is.
    """
    if x.ndim == 2:
        return x
    if x.ndim != 3:
        raise ValueError(
            f"Feature aggregation expects a 2D feature tensor or 3D token tensor, got shape={tuple(x.shape)}"
        )
    validate_aggregation(method, True, num_prefix_tokens)
    patches = x[:, num_prefix_tokens:]

    if method == "cls_token":
        return x[:, 0]
    if method == "avg":
        return patches.mean(dim=1)
    if method == "sum":
        return patches.sum(dim=1)
    if method == "mean_all":
        if num_prefix_tokens == 0:
            return x.mean(dim=1)
        return torch.cat([x[:, :1], patches], dim=1).mean(dim=1)
    if method == "joint":
        return torch.cat([x[:, 0], patches.mean(dim=1)], dim=1)

    raise ValueError(f"Unknown feature aggregation method: {method!r}")
