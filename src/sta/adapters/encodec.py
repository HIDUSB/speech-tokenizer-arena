"""Encodec adapter. Wraps facebook/encodec via the transformers library."""
# TODO: right now only 24khz variant works, 48khz path is untested
import torch

from .base import BaseAdapter, CodecInfo


class EncodecAdapter(BaseAdapter):
    name = "encodec_24khz"

    def __init__(self, device: str = "cpu", bandwidth: float = 6.0):
        super().__init__(device=device)
        from transformers import EncodecModel, AutoProcessor  # lazy

        self.model = EncodecModel.from_pretrained("facebook/encodec_24khz").to(device)
        self.processor = AutoProcessor.from_pretrained("facebook/encodec_24khz")
        self.bandwidth = bandwidth
        self.model.eval()

    @torch.no_grad()
    def encode(self, wav):
        # processor expects numpy; keep things simple and cpu-side for the prep
        inputs = self.processor(raw_audio=wav.squeeze(0).cpu().numpy(),
                                 sampling_rate=24000, return_tensors="pt")
        input_values = inputs["input_values"].to(self.device)
        padding_mask = inputs.get("padding_mask")
        if padding_mask is not None:
            padding_mask = padding_mask.to(self.device)
        out = self.model.encode(input_values, padding_mask, bandwidth=self.bandwidth)
        # audio_codes: (n_chunks, batch, n_codebooks, T')
        # we pass single-chunk audio so just pick [0, 0]
        return out.audio_codes[0, 0]

    @torch.no_grad()
    def decode(self, tokens):
        # tokens: (n_q, T') -> encodec expects (n_chunks, batch, n_q, T')
        codes = tokens.unsqueeze(0).unsqueeze(0).to(self.device)
        out = self.model.decode(codes, [None])
        wav = out.audio_values  # (batch, 1, T)
        return wav.squeeze(0).cpu()

    @property
    def info(self):
        # bandwidth (kbps) maps roughly to number of codebooks used in encodec
        n_q = {1.5: 2, 3.0: 4, 6.0: 8, 12.0: 16, 24.0: 32}[self.bandwidth]
        return CodecInfo(
            name=self.name,
            sample_rate=24000,
            n_codebooks=n_q,
            codebook_size=1024,
            frame_rate_hz=75.0,
            bitrate_kbps=self.bandwidth,
        )
