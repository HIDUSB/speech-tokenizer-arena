"""CLI entry point. `python -m sta ...` or via the `sta` console script."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ADAPTER_REGISTRY = {
    "encodec": ("sta.adapters.encodec", "EncodecAdapter"),
    "dac":     ("sta.adapters.dac",     "DACAdapter"),
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sta", description="Speech Tokenizer Arena")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run the benchmark")
    r.add_argument("--audio-dir", type=Path, required=True,
                   help="Directory containing .wav / .flac samples")
    r.add_argument("--codec", action="append", default=[],
                   help=f"Codec name, repeatable. Available: {', '.join(ADAPTER_REGISTRY)}. "
                        "Default = all registered.")
    r.add_argument("--device", default="cpu",
                   help="Torch device: cpu | cuda | cuda:0 | mps")
    r.add_argument("--out", type=Path, default=Path("outputs/results.json"),
                   help="Output JSON path (summary.md is written alongside it)")
    r.add_argument("--max-seconds", type=float, default=None,
                   help="Crop each clip to this many seconds (default: no crop)")
    return p


def _resolve_adapters(names: list[str], device: str):
    import importlib
    if not names:
        names = list(ADAPTER_REGISTRY.keys())
    adapters = []
    for n in names:
        if n not in ADAPTER_REGISTRY:
            raise SystemExit(f"unknown codec: {n!r} (available: {list(ADAPTER_REGISTRY)})")
        mod_name, cls_name = ADAPTER_REGISTRY[n]
        cls = getattr(importlib.import_module(mod_name), cls_name)
        adapters.append(cls(device=device))
    return adapters


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "run":
        from .runner import run
        from .metrics import si_sdr, log_spectral_distance, mcd

        adapters = _resolve_adapters(args.codec, args.device)
        samples = sorted(Path(args.audio_dir).glob("*.wav"))
        if not samples:
            raise SystemExit(f"no .wav files under {args.audio_dir}")

        metrics = {
            "si_sdr": si_sdr,
            "lsd":    log_spectral_distance,
            "mcd":    mcd,
        }
        results = run(adapters, samples, metrics)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps([r.__dict__ for r in results], indent=2))
        print(f"wrote {len(results)} results -> {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
