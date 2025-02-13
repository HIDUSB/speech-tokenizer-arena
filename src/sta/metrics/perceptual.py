"""Perceptual quality metrics: PESQ, STOI.

Both pulled in as optional deps so the core package doesn't require them.
"""
from __future__ import annotations

import numpy as np
import torch


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32).squeeze()


def pesq_score(ref: torch.Tensor, deg: torch.Tensor, sr: int = 16000) -> float:
    """PESQ (perceptual evaluation of speech quality). Wideband @ 16k, narrowband @ 8k."""
    from pesq import pesq  # optional

    mode = "wb" if sr >= 16000 else "nb"
    return float(pesq(sr, _to_numpy(ref), _to_numpy(deg), mode))


def stoi_score(ref: torch.Tensor, deg: torch.Tensor, sr: int = 16000, extended: bool = False) -> float:
    """STOI (short-time objective intelligibility)."""
    from pystoi import stoi  # optional

    return float(stoi(_to_numpy(ref), _to_numpy(deg), sr, extended=extended))
