"""Smoke tests for adapters. These are network-gated; we skip if the model
weights aren't already cached."""
import importlib
import os

import pytest
import torch


def _try_import(name):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


@pytest.mark.skipif(_try_import("transformers") is None or os.environ.get("STA_SKIP_NET"),
                     reason="transformers or network disabled")
def test_encodec_roundtrip_shapes():
    from sta.adapters.encodec import EncodecAdapter

    a = EncodecAdapter(device="cpu", bandwidth=6.0)
    wav = torch.zeros(1, 24000 * 1)  # 1 second of silence
    tokens = a.encode(wav)
    assert tokens.ndim == 2
    assert tokens.size(0) == a.info.n_codebooks
    recon = a.decode(tokens)
    # decoder may pad, but reconstruction should be close to 1 second
    assert abs(recon.size(-1) - wav.size(-1)) < 24000 * 0.1


@pytest.mark.skipif(_try_import("dac") is None, reason="dac not installed")
def test_dac_info_bitrate_sane():
    from sta.adapters.dac import DACAdapter

    a = DACAdapter(device="cpu")
    info = a.info
    assert info.sample_rate == 16000
    # rough sanity: DAC 16k default is ~6kbps
    assert 1.0 < info.bitrate_kbps < 25.0
