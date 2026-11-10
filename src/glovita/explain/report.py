"""Shared bookkeeping of glovita_explain runs: case tables, figure selection, summaries and output files."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from glovita.explain.metrics import summarize


class SkipRun(Exception):
    """A run that glovita_explain cannot explain (e.g. a linear probe on precomputed instance features)."""


def file_name(case_id: str) -> str:
    """Case id as a file name (case ids of nested image folders contain '/')."""
    return str(case_id).replace("/", "__").replace("\\", "__")


def path_mapper(pairs: list[str]):
    """Prefix replacements OLD=NEW for paths stored in run configs and data files (e.g. cluster -> local mount)."""
    mapping = [tuple(p.split("=", 1)) for p in pairs]

    def map_path(path) -> Path:
        text = str(path)
        for old, new in mapping:
            if text.startswith(old):
                return Path(new + text[len(old):])
        return Path(text)

    return map_path


def region(mask: np.ndarray, labels: list[int] | None) -> np.ndarray | None:
    """Voxels of `mask` with one of `labels`; None = every non-zero label; an empty list = no region."""
    if labels is None:
        return mask > 0
    return np.isin(mask, labels) if labels else None


def read_case_table(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def figure_selection(rows: list[dict], n: int) -> list[str]:
    """Most confident cases of every (label, prediction) cell, taken round-robin."""
    cells: dict[tuple, list[dict]] = {}
    for row in rows:
        cells.setdefault((row["label"], row["prediction"]), []).append(row)
    queues = [sorted(c, key=lambda r: -r["prob_predicted"]) for _, c in sorted(cells.items())]
    selected: list[str] = []
    while len(selected) < n and any(queues):
        for queue in queues:
            if queue and len(selected) < n:
                selected.append(queue.pop(0)["case_id"])
    return selected


def summaries(rows: list[dict], group_by: list[str]) -> dict:
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and k not in ("label", "prediction", "target_class")})
    summary = {"all": summarize(rows, keys), "correct": summarize([r for r in rows if r["correct"]], keys)}
    for label in sorted({r["label"] for r in rows}):
        summary[f"label={label}"] = summarize([r for r in rows if r["label"] == label], keys)
    for column in group_by:
        for value in sorted({str(r[column]) for r in rows}):
            summary[f"{column}={value}"] = summarize([r for r in rows if str(r[column]) == value], keys)
    return summary


def write_run_outputs(out_dir: Path, rows: list[dict], summary: dict) -> None:
    if not rows:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        return
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (out_dir / "per_case.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))


def print_summary(name: str, summary: dict, methods: list[str]) -> None:
    def mean(group: str, key: str) -> str:
        value = summary.get(group, {}).get(key, {}).get("mean")
        return f"{value:8.3f}" if value is not None else f"{'-':>8s}"

    print(f"\n{name}: faithfulness on correct cases, region agreement on cases with a target region")
    print(f"{'method':10s} {'SRG':>8s} {'tgt chance':>10s} {'tgt share':>9s} {'tgt AUROC':>9s} {'tgt top1':>8s}")
    for method in [*methods, "random"]:
        print(
            f"{method:10s} {mean('correct', f'{method}_srg')} {mean('all', f'{method}_target_chance'):>10s} "
            f"{mean('all', f'{method}_target_share'):>9s} {mean('all', f'{method}_target_auroc'):>9s} {mean('all', f'{method}_target_top1')}"
        )
    if "token_target_share" in summary.get("all", {}) and "tokens" not in methods:
        print(
            f"{'tokens':10s} {'':8s} {mean('all', 'token_target_chance'):>10s} {mean('all', 'token_target_share'):>9s} "
            f"{mean('all', 'token_target_auroc'):>9s} {mean('all', 'token_target_top1')}"
        )
