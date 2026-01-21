"""Benchmark runner. Iterates adapters x samples x metrics and collects results."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch

from .adapters.base import BaseAdapter
from .io.audio import load_audio

log = logging.getLogger("sta.runner")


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
    n = min(ref.size(-1), recon.size(-1))
    ref_trim = ref[..., :n]
    recon_trim = recon[..., :n]

    out = SampleResult(sample_id=wav_path.stem, codec=info.name)
    for name, fn in metric_fns.items():
        try:
            out.metrics[name] = float(fn(ref_trim, recon_trim))
        except Exception as e:
            out.metrics[name] = float("nan")
            log.warning("%s / %s: metric %s failed: %s", info.name, wav_path.name, name, e)
    return out


def run(adapters: list[BaseAdapter], samples: Iterable[Path],
        metric_fns: dict[str, Any], max_seconds: float | None = None,
        progress: bool = True) -> list[SampleResult]:
    samples = list(samples)
    results = []
    total = len(adapters) * len(samples)

    if progress:
        try:
            from rich.progress import Progress, BarColumn, TimeElapsedColumn

            with Progress("[{task.description}]", BarColumn(), "{task.completed}/{task.total}",
                          TimeElapsedColumn()) as bar:
                for adapter in adapters:
                    task = bar.add_task(adapter.info.name, total=len(samples))
                    for p in samples:
                        results.append(run_one(adapter, Path(p), metric_fns,
                                                max_seconds=max_seconds))
                        bar.update(task, advance=1)
            return results
        except ImportError:
            log.info("rich not installed — falling back to plain logging")

    for adapter in adapters:
        log.info("[%s] %d samples", adapter.info.name, len(samples))
        for p in samples:
            results.append(run_one(adapter, Path(p), metric_fns, max_seconds=max_seconds))
    return results
