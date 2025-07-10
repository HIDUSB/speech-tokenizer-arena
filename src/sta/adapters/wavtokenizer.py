"""WavTokenizer adapter.

WavTokenizer (ICLR 2025) produces a *single* discrete code per ~13ms frame, which
makes it tiny compared to multi-codebook RVQ codecs like Encodec or DAC.
"""
from __future__ import annotations

import torch
import torchaudio

from .base import BaseAdapter, CodecInfo


class WavTokenizerAdapter(BaseAdapter):
    name = "wavtokenizer_small_24k"

    def __init__(self, device: str = "cpu", checkpoint: str | None = None,
                 config_path: str | None = None):
        super().__init__(device=device)
        from wavtokenizer.decoder.pretrained import WavTokenizer
        assert checkpoint is not None, "need path to wavtokenizer .ckpt"
        assert config_path is not None, "need path to wavtokenizer yaml config"
        self.model = WavTokenizer.from_pretrained0802(config_path, checkpoint).to(device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, wav, input_sr: int = 24000):
        x = wav.to(self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        # upstream encode_infer requires mono @ 24 kHz — enforce here
        if input_sr != 24000:
            x = torchaudio.functional.resample(x, input_sr, 24000)
        bandwidth_id = torch.tensor([0]).to(self.device)
        _, codes = self.model.encode_infer(x, bandwidth_id=bandwidth_id)
        return codes[0]  # (n_q=1, T')

    @torch.no_grad()
    def decode(self, tokens):
        bandwidth_id = torch.tensor([0]).to(self.device)
        features = self.model.codes_to_features(tokens.unsqueeze(0))
        wav = self.model.decode(features, bandwidth_id=bandwidth_id)
        return wav.squeeze(0).cpu()

    @property
    def info(self):
        return CodecInfo(
            name=self.name,
            sample_rate=24000,
            n_codebooks=1,
            codebook_size=4096,
            frame_rate_hz=75.0,
            bitrate_kbps=0.9,  # roughly
        )
