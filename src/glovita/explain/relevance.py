"""Instance-level explanations of MIL heads and their faithfulness.

All methods explain one scalar score per bag, `target @ logits`: by default the logit of the explained
class minus the mean logit of the other classes (for two classes: logit_1 - logit_0). Signed methods
give positive values to instances that raise the score (evidence for the class) and negative values to
instances that lower it (evidence against it).

    lrp        xMIL-LRP (Hense et al., NeurIPS 2024): signed, conserves the score (sum + bias = score).
               Needs a head with `explain_instances` (CLAM, bag_pool).
    single     score of a bag that holds only instance i (best for attention MIL in Jamshidi Idaji et al., 2026).
    ig         integrated gradients on the projected instances (zero baseline, midpoint rule). The raw
               features are not used: CLAM normalises them (LayerNorm + L2), which makes input
               gradients degenerate.
    attention  attention weights of the explained branch: unsigned and not class-specific (reference only).
    instance   CLAM instance classifier of the explained class (logit difference).

Faithfulness is measured label-free by instance dropping, for the explained score oriented towards the
prediction (see `faithfulness_sign`; for two classes that is the predicted class, as in the benchmarks
above): instances are removed in order of relevance, most relevant first (MoRF, the score should fall
fast) or least relevant first (LeRF, it should stay); SRG = AUPC(LeRF) - AUPC(MoRF), higher is better.
"""

from __future__ import annotations

import numpy as np
import torch

METHODS = ("lrp", "single", "ig", "attention", "instance")
SIGNED_METHODS = ("lrp", "single", "ig", "instance")


def target_vector(num_classes: int, target_class: int, contrast: str = "rest") -> torch.Tensor:
    """Weights of the explained score over the logits: one class, or that class against the mean of the others."""
    target = torch.zeros(num_classes)
    target[target_class] = 1.0
    if contrast == "rest" and num_classes > 1:
        target[torch.arange(num_classes) != target_class] = -1.0 / (num_classes - 1)
    return target


def faithfulness_sign(num_classes: int, contrast: str, prediction: int, target_class: int, multilabel: bool = False) -> float:
    """Orientation of faithfulness measurements: -1 where the explained score is two-sided and the prediction is its other side.

    Faithfulness is measured for the explained score. Where that score is a two-sided contrast, it is oriented
    towards the prediction: two classes with contrast "rest" (score = logit_1 - logit_0, predicted class 0) and a
    multilabel label (score = its logit, predicted absent). Otherwise (e.g. an explicitly chosen class of a
    multi-class task that is not the predicted one) the explained score itself is measured.
    """
    if multilabel:
        return -1.0 if prediction == 0 else 1.0
    return -1.0 if num_classes == 2 and contrast == "rest" and prediction != target_class else 1.0


def bag_scores(head: torch.nn.Module, features: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Explained score of a batch of bags (B, N, D), optionally with a padding mask (B, N)."""
    logits = head(features if mask is None else {"features": features, "mask": mask})
    return logits.reshape(-1, target.numel()) @ target.to(logits)


def _integrated_gradients(head, features: torch.Tensor, target: torch.Tensor, steps: int) -> torch.Tensor:
    if hasattr(head, "instance_embedding"):
        with torch.no_grad():
            embedded = head.instance_embedding(features)
        forward = head.forward_from_embedding
    else:
        embedded, forward = features, head
    alphas = ((torch.arange(steps, dtype=embedded.dtype) + 0.5) / steps).view(-1, 1, 1).to(embedded.device)
    path = (alphas * embedded.unsqueeze(0)).requires_grad_()
    logits = forward(path).reshape(steps, -1)
    (grad,) = torch.autograd.grad((logits @ target.to(logits)).sum(), path)
    return (grad.mean(dim=0) * embedded).sum(dim=-1)


def explain_bag(
    head: torch.nn.Module, features: torch.Tensor, target: torch.Tensor, methods: tuple[str, ...], ig_steps: int = 64
) -> tuple[dict[str, np.ndarray], dict]:
    """Relevance per instance for every supported method, plus score/bias/lrp_scale info."""
    target = target.to(features)
    out: dict[str, np.ndarray] = {}
    info: dict = {}
    with torch.no_grad():
        info["score"] = float(bag_scores(head, features.unsqueeze(0), target)[0])
    if hasattr(head, "explain_instances"):
        explained = head.explain_instances(features, target)
        info["bias"] = float(explained["bias"])
        info["lrp_scale"] = explained["lrp_scale"]
        for key in ("lrp", "attention", "instance"):
            if key in methods and key in explained:
                out[key] = explained[key].float().cpu().numpy()
    if "single" in methods:
        with torch.no_grad():
            out["single"] = bag_scores(head, features.unsqueeze(1), target).float().cpu().numpy()
    if "ig" in methods:
        out["ig"] = _integrated_gradients(head, features, target, ig_steps).detach().float().cpu().numpy()
    return out, info


@torch.no_grad()
def drop_curve(
    head: torch.nn.Module, features: torch.Tensor, target: torch.Tensor, order: np.ndarray, fractions: np.ndarray
) -> np.ndarray:
    """Score after removing the first `fraction` of the instances in `order` (one padded batch; one instance always stays)."""
    n = len(features)
    order_t = torch.as_tensor(order, device=features.device)
    mask = torch.zeros(len(fractions), n, dtype=torch.bool, device=features.device)
    for row, fraction in enumerate(fractions):
        keep = order_t[min(int(round(fraction * n)), n - 1):]
        mask[row, keep] = True
    batch = features.unsqueeze(0).expand(len(fractions), -1, -1)
    return bag_scores(head, batch, target.to(features), mask).float().cpu().numpy()


def faithfulness(
    head: torch.nn.Module,
    features: torch.Tensor,
    target: torch.Tensor,
    relevances: dict[str, np.ndarray],
    steps: int = 20,
    seed: int = 0,
    sign: float = 1.0,
) -> dict[str, dict[str, float]]:
    """AUPC of MoRF and LeRF instance dropping and their difference (SRG) per method, plus a random ordering.

    `sign` = -1 measures the evidence for the opposite of the explained score (e.g. the predicted class 0
    when class 1 is explained): the score and the signed relevances flip, unsigned ones (attention) do not.
    """
    fractions = np.linspace(0.0, 1.0, steps, endpoint=False)
    rankings = {m: sign * r if m in SIGNED_METHODS else r for m, r in relevances.items()}
    rankings["random"] = np.random.default_rng(seed).random(len(features))
    oriented = sign * target
    results = {}
    for method, relevance in rankings.items():
        descending = np.argsort(-relevance, kind="stable")
        morf = drop_curve(head, features, oriented, descending, fractions).mean()
        lerf = drop_curve(head, features, oriented, descending[::-1].copy(), fractions).mean()
        results[method] = {"aupc_morf": float(morf), "aupc_lerf": float(lerf), "srg": float(lerf - morf)}
    return results


def token_relevance(
    head: torch.nn.Module,
    tokens: torch.Tensor,
    lrp_scale: torch.Tensor,
    standardize: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Split one instance's LRP relevance over the tokens (T, D) whose mean is the instance feature.

    The head is linearised (`lrp_linearized`, normalisation denominators held constant), so the instance
    relevance sum_k lrp_scale_k * v_k(mean(tokens)) is affine in the tokens and gradient x input splits it
    exactly; only the share of the biases stays unassigned. Returns (T,) relevances.
    """
    tokens = tokens.detach().float().requires_grad_()
    features = tokens.mean(dim=0, keepdim=True)
    if standardize is not None:
        mean, std = standardize
        features = (features - mean.to(features)) / std.to(features)
    pre_activation = head.lrp_linearized(features)[0]
    (grad,) = torch.autograd.grad((lrp_scale.to(pre_activation) * pre_activation).sum(), tokens)
    return (grad * tokens).sum(dim=-1).detach()
