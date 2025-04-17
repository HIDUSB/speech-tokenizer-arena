"""Aggregate per-sample results into a summary table."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Iterable

from .runner import SampleResult


def aggregate(results: list[SampleResult]) -> dict[str, dict[str, float]]:
    """Mean each metric per codec."""
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        for k, v in r.metrics.items():
            if v == v:  # filter NaN
                buckets[r.codec][k].append(v)
    summary = {}
    for codec, m in buckets.items():
        summary[codec] = {k: mean(v) for k, v in m.items()}
    return summary


def to_markdown(summary: dict[str, dict[str, float]]) -> str:
    if not summary:
        return "*(no results)*"
    codecs = sorted(summary)
    metrics = sorted({k for s in summary.values() for k in s})
    header = "| codec | " + " | ".join(metrics) + " |"
    sep    = "|---" * (len(metrics) + 1) + "|"
    rows = [header, sep]
    for c in codecs:
        cells = [c]
        for m in metrics:
            v = summary[c].get(m)
            cells.append(f"{v:.3f}" if v is not None else "-")
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_report(results: list[SampleResult], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw.json").write_text(json.dumps([r.__dict__ for r in results], indent=2))
    summary = aggregate(results)
    (out_dir / "summary.md").write_text(to_markdown(summary) + "\n")
