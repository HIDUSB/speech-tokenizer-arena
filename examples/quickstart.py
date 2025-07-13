"""Smallest possible example: benchmark Encodec on a folder of wav files.

    python examples/quickstart.py /path/to/wavs
"""
import sys
from pathlib import Path

from sta.adapters.encodec import EncodecAdapter
from sta.metrics import si_sdr, log_spectral_distance, codebook_entropy
from sta.runner import run
from sta.report import aggregate, to_markdown


def main():
    audio_dir = Path(sys.argv[1])
    samples = sorted(audio_dir.glob("*.wav"))
    if not samples:
        sys.exit(f"no wavs in {audio_dir}")

    adapters = [EncodecAdapter(device="cpu", bandwidth=6.0)]
    metrics = {"si_sdr": si_sdr, "lsd": log_spectral_distance}
    results = run(adapters, samples, metrics)

    print(to_markdown(aggregate(results)))


if __name__ == "__main__":
    main()
