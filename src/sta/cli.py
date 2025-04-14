"""CLI entry point. `python -m sta ...` or via the `sta` console script."""
from __future__ import annotations

import argparse
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sta", description="Speech Tokenizer Arena")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run the benchmark")
    r.add_argument("--audio-dir", type=Path, required=True,
                   help="Directory with .wav samples")
    r.add_argument("--codec", action="append", default=[],
                   help="Codec name (can be repeated). Default = all registered.")
    r.add_argument("--device", default="cpu")
    r.add_argument("--out", type=Path, default=Path("outputs/results.json"))
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "run":
        from .runner import run
        # imports are deferred so `sta --help` doesn't load torch
        raise NotImplementedError("wire this up to adapter registry + metrics")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
