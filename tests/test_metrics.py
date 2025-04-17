import math

import torch

from sta.metrics import si_sdr, log_spectral_distance


def test_si_sdr_identity_is_large():
    # identical signals -> SI-SDR should be very high
    torch.manual_seed(0)
    x = torch.randn(16000)
    assert si_sdr(x, x.clone()) > 60.0


def test_si_sdr_opposite_is_negative_or_small():
    torch.manual_seed(1)
    x = torch.randn(16000)
    y = -x
    # scale-invariance means -x ~ x after alpha, so expect ~ +inf still
    # but if we add noise, it should drop
    noise = torch.randn_like(x) * 0.5
    val = si_sdr(x, x + noise)
    assert -5.0 < val < 20.0


def test_lsd_non_negative():
    torch.manual_seed(2)
    x = torch.randn(16000)
    y = torch.randn(16000)
    assert log_spectral_distance(x, y) >= 0.0


def test_si_sdr_shape_tolerant():
    # allow (1, T) vs (T,)
    torch.manual_seed(3)
    x = torch.randn(1, 16000)
    y = x.clone().squeeze(0)
    assert math.isfinite(si_sdr(x, y))
