"""Audio I/O helpers. Keeps loading consistent across adapters."""
from __future__ import annotations

from pathlib import Path

import torch
import torchaudio


def load_audio(path: str | Path, target_sr: int) -> torch.Tensor:
    """Load a mono waveform at target_sr. Returns (1, T) float32 in [-1, 1]."""
    wav, sr = torchaudio.load(str(path))
    if wav.size(0) > 1:
        # downmix to mono
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.float()


def save_audio(path: str | Path, wav: torch.Tensor, sr: int) -> None:
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    torchaudio.save(str(path), wav.cpu(), sr)
