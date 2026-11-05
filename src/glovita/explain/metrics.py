"""Agreement of instance relevances with a reference region (e.g. a lesion mask) and summaries over cases."""

from __future__ import annotations

import math

import numpy as np


def auroc(positive: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve of `scores` for the binary `positive` (NaN if one class is missing)."""
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = np.asarray(scores)[order]
    # average ranks of ties
    boundaries = np.concatenate([[0], np.nonzero(np.diff(sorted_scores))[0] + 1, [len(scores)]])
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[lo:hi]] = (lo + hi + 1) / 2.0
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def region_metrics(relevance: np.ndarray, inside: np.ndarray, signed: bool, prefix: str) -> dict[str, float]:
    """How much evidence lands on the instances that overlap a region.

    chance      fraction of instances overlapping the region (what a uniform explanation gives)
    share       share of the positive evidence (or of the attention) on those instances
    auroc       do region instances get higher relevance than the others
    top1/top3   does the most relevant instance / one of the three most relevant overlap the region
    """
    inside = np.asarray(inside, dtype=bool)
    evidence = np.clip(relevance, 0, None) if signed else np.asarray(relevance, dtype=np.float64)
    total = evidence.sum()
    top = np.argsort(-relevance, kind="stable")
    return {
        f"{prefix}chance": float(inside.mean()),
        f"{prefix}share": float(evidence[inside].sum() / total) if total > 0 else math.nan,
        f"{prefix}auroc": auroc(inside, relevance),
        f"{prefix}top1": float(inside[top[0]]),
        f"{prefix}top3": float(inside[top[:3]].any()),
    }


def summarize(rows: list[dict], keys: list[str]) -> dict[str, dict[str, float]]:
    """Mean, median and count of every numeric key over the rows (NaNs ignored)."""
    summary = {}
    for key in keys:
        values = np.array([r[key] for r in rows if isinstance(r.get(key), (int, float, bool, np.floating))], dtype=np.float64)
        values = values[~np.isnan(values)]
        if len(values):
            summary[key] = {"mean": float(values.mean()), "median": float(np.median(values)), "n": int(len(values))}
    return summary
