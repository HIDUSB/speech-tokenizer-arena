"""Adapter base class.

All codec adapters implement the same interface so the runner can treat them
interchangeably. An adapter wraps a pretrained codec model (Encodec / DAC /
WavTokenizer / Mimi / ...) and exposes:

    encode(wav) -> tokens
    decode(tokens) -> wav
    info        -> a dict with bitrate, codebook size, etc.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class CodecInfo:
    name: str
    sample_rate: int
    n_codebooks: int
    codebook_size: int
    frame_rate_hz: float  # tokens per second per codebook
    bitrate_kbps: float


class BaseAdapter(ABC):
    """Minimal common interface for all codec adapters."""

    name: str = "base"

    def __init__(self, device: str = "cpu"):
        self.device = device

    @abstractmethod
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (1, T) at self.info.sample_rate. Returns tokens (n_codebooks, T')."""

    @abstractmethod
    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (n_codebooks, T'). Returns wav (1, T)."""

    @property
    @abstractmethod
    def info(self) -> CodecInfo: ...

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name} device={self.device}>"
