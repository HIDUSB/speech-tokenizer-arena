"""Aggregate per-sample results into a summary table."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from .runner import SampleResult


# Metric display hints: (pretty label, higher-is-better?)
METRIC_HINTS = {
    "si_sdr":                ("SI-SDR ↑",    True),
    "lsd":                   ("LSD ↓",       False),
    "mcd":                   ("MCD ↓",       False),
    "pesq":                  ("PESQ ↑",      True),
    "stoi":                  ("STOI ↑",      True),
    "codebook_entropy":      ("H(codes) ↑",  True),
    "codebook_utilization":  ("util % ↑",    True),
}


def _label(m: str) -> str:
    return METRIC_HINTS.get(m, (m, None))[0]


def aggregate(results: list[SampleResult]) -> dict[str, dict[str, dict[str, float]]]:
    """Mean + stddev each metric per codec. Shape: codec -> metric -> {mean, std}."""
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        for k, v in r.metrics.items():
            if v == v:  # filter NaN
                buckets[r.codec][k].append(v)
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for codec, m in buckets.items():
        summary[codec] = {}
        for k, vs in m.items():
            summary[codec][k] = {
                "mean": mean(vs),
                "std":  pstdev(vs) if len(vs) > 1 else 0.0,
                "n":    len(vs),
            }
    return summary


def to_markdown(summary: dict[str, dict[str, dict[str, float]]]) -> str:
    if not summary:
        return "*(no results)*"
    codecs = sorted(summary)
    metrics = sorted({k for s in summary.values() for k in s})
    header = "| codec | " + " | ".join(_label(m) for m in metrics) + " |"
    sep    = "|---" * (len(metrics) + 1) + "|"
    rows = [header, sep]
    for c in codecs:
        cells = [c]
        for m in metrics:
            v = summary[c].get(m)
            if v is None:
                cells.append("-")
            else:
                cells.append(f"{v['mean']:.3f} ± {v['std']:.2f}")
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_report(results: list[SampleResult], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw.json").write_text(json.dumps([r.__dict__ for r in results], indent=2))
    summary = aggregate(results)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "summary.md").write_text(to_markdown(summary) + "\n")
