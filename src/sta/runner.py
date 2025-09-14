"""Benchmark runner. Iterates adapters x samples x metrics and collects results."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch

from .adapters.base import BaseAdapter
from .io.audio import load_audio


@dataclass
class SampleResult:
    sample_id: str
    codec: str
    metrics: dict[str, float] = field(default_factory=dict)


def run_one(adapter: BaseAdapter, wav_path: Path, metric_fns: dict[str, Any],
            max_seconds: float | None = None) -> SampleResult:
    info = adapter.info
    ref = load_audio(wav_path, info.sample_rate)
    if max_seconds is not None:
        ref = ref[..., : int(max_seconds * info.sample_rate)]
    tokens = adapter.encode(ref)
    recon = adapter.decode(tokens)
    # decoder may return slightly longer/shorter output due to upsampling —
    # truncate recon to ref length before any time-aligned metric.
    n = min(ref.size(-1), recon.size(-1))
    ref_trim = ref[..., :n]
    recon_trim = recon[..., :n]

    out = SampleResult(sample_id=wav_path.stem, codec=info.name)
    for name, fn in metric_fns.items():
        try:
            out.metrics[name] = float(fn(ref_trim, recon_trim))
        except Exception as e:  # don't kill the run if one metric fails
            out.metrics[name] = float("nan")
            print(f"  ! {info.name}:{wav_path.name} metric {name} failed: {e}")
    return out


def run(adapters: list[BaseAdapter], samples: Iterable[Path],
        metric_fns: dict[str, Any]) -> list[SampleResult]:
    results = []
    for adapter in adapters:
        print(f"[{adapter.info.name}]")
        for p in samples:
            results.append(run_one(adapter, Path(p), metric_fns))
    return results
