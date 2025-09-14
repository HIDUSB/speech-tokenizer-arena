"""Audio I/O helpers. Keeps loading consistent across adapters."""
from __future__ import annotations

from pathlib import Path

import torch
import torchaudio


def load_audio(path: str | Path, target_sr: int, mono: bool = True) -> torch.Tensor:
    """Load a waveform at target_sr. Returns (C, T) float32 in [-1, 1].

    mono=True downmixes to 1 channel; mono=False preserves multichannel input.
    """
    wav, sr = torchaudio.load(str(path))
    if mono and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    # clamp to avoid integer-overflow looking peaks from 16-bit PCM rounding
    return wav.float().clamp(-1.0, 1.0)


def save_audio(path: str | Path, wav: torch.Tensor, sr: int) -> None:
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    torchaudio.save(str(path), wav.cpu(), sr)
