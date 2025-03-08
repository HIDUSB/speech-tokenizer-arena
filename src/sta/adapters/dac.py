"""Descript Audio Codec (DAC) adapter.

Uses the `descript-audio-codec` package. Three model variants (16/24/44 kHz);
we default to the 16 kHz model since most of our benchmark audio is speech.
"""
from __future__ import annotations

import torch

from .base import BaseAdapter, CodecInfo


class DACAdapter(BaseAdapter):
    name = "dac_16khz"

    # TODO: wire up the 24/44 kHz variants
    def __init__(self, device: str = "cpu", n_quantizers: int | None = None):
        super().__init__(device=device)
        import dac  # package name

        self.n_quantizers = n_quantizers
        model_path = dac.utils.download(model_type="16khz")
        self.model = dac.DAC.load(model_path).to(device).eval()

    @torch.no_grad()
    def encode(self, wav):
        x = wav.to(self.device)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        elif x.ndim == 1:
            x = x.unsqueeze(0).unsqueeze(0)
        x = self.model.preprocess(x, self.model.sample_rate)
        _, codes, _, _, _ = self.model.encode(x, n_quantizers=self.n_quantizers)
        return codes[0]  # (n_q, T')

    @torch.no_grad()
    def decode(self, tokens):
        codes = tokens.unsqueeze(0).to(self.device)
        z = self.model.quantizer.from_codes(codes)[0]
        wav = self.model.decode(z)
        return wav[0].cpu()

    @property
    def info(self):
        n_q = self.n_quantizers or self.model.n_codebooks
        return CodecInfo(
            name=self.name,
            sample_rate=self.model.sample_rate,
            n_codebooks=n_q,
            codebook_size=self.model.codebook_size,
            frame_rate_hz=self.model.sample_rate / self.model.hop_length,
            bitrate_kbps=(
                n_q * (self.model.sample_rate / self.model.hop_length)
                * (self.model.codebook_size.bit_length() - 1) / 1000.0
            ),
        )
