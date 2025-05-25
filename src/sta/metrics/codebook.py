"""Codebook statistics: how well is the codec actually using its vocabulary?"""
from __future__ import annotations

import torch


def codebook_utilization(tokens: torch.Tensor, codebook_size: int) -> float:
    """Fraction of distinct codebook entries actually used, averaged over layers."""
    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
    frac = []
    for q in range(tokens.size(0)):
        used = tokens[q].flatten().unique().numel()
        frac.append(used / codebook_size)
    return sum(frac) / len(frac)


def codebook_entropy(tokens: torch.Tensor, codebook_size: int) -> float:
    """Bits-per-code entropy, averaged across quantizer layers.

    tokens: (n_q, T'). A codec with a huge nominal codebook but that only uses
    a handful of entries will score much lower than log2(codebook_size).
    """
    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
    ents = []
    for q in range(tokens.size(0)):
        counts = torch.bincount(tokens[q].flatten().long(), minlength=codebook_size).float()
        probs = counts / counts.sum().clamp_min(1)
        # use natural log then convert; add eps inside log for zero bins
        eps = 1e-12
        h = -(probs * (probs + eps).log2()).sum()
        ents.append(h.item())
    return sum(ents) / len(ents)
