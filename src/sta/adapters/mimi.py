"""Mimi (Kyutai) codec adapter.

Mimi ships with 32 RVQ layers at 12.5 Hz but is typically used with the first
~8 layers for streaming LLM consumption. We expose `n_codebooks` so callers
can choose the quality/bitrate point.
"""
from __future__ import annotations

import torch

from .base import BaseAdapter, CodecInfo


class MimiAdapter(BaseAdapter):
    name = "mimi_24khz"

    def __init__(self, device: str = "cpu", n_codebooks: int = 8):
        super().__init__(device=device)
        from transformers import MimiModel, AutoFeatureExtractor  # lazy

        self.model = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()
        self.fe = AutoFeatureExtractor.from_pretrained("kyutai/mimi")
        self.n_codebooks = n_codebooks

    # TODO: mimi supports streaming encode; wire that up eventually
    @torch.no_grad()
    def encode(self, wav):
        inputs = self.fe(raw_audio=wav.squeeze(0).cpu().numpy(),
                          sampling_rate=24000, return_tensors="pt").to(self.device)
        out = self.model.encode(inputs["input_values"], num_quantizers=self.n_codebooks)
        return out.audio_codes[0]  # (n_q, T')
