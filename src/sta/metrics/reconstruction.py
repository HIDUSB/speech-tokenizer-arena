"""Low-level reconstruction metrics: SI-SDR, Mel-Cepstral Distortion, log-spectral distance."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def si_sdr(ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-8) -> float:
    """Scale-invariant signal-to-distortion ratio in dB."""
    ref = ref.flatten()
    est = est.flatten()
    # Trim/pad est to ref length
    n = min(ref.numel(), est.numel())
    ref, est = ref[:n], est[:n]
    # zero-mean
    ref = ref - ref.mean()
    est = est - est.mean()
    alpha = (est * ref).sum() / (ref.pow(2).sum() + eps)
    proj = alpha * ref
    noise = est - proj
    ratio = proj.pow(2).sum() / (noise.pow(2).sum() + eps)
    return float(10.0 * torch.log10(ratio + eps))


def log_spectral_distance(ref: torch.Tensor, est: torch.Tensor, n_fft: int = 1024,
                           hop: int = 256) -> float:
    """LSD in dB, averaged over frames."""
    window = torch.hann_window(n_fft, device=ref.device)
    def _spec(x):
        X = torch.stft(x.flatten(), n_fft=n_fft, hop_length=hop, window=window,
                       return_complex=True)
        return X.abs().clamp_min(1e-8).log10() * 20.0
    n = min(ref.numel(), est.numel())
    R = _spec(ref[..., :n])
    E = _spec(est[..., :n])
    return float(torch.sqrt(((R - E) ** 2).mean()))


def mcd(ref: torch.Tensor, est: torch.Tensor, sr: int = 16000, n_mfcc: int = 13) -> float:
    """Mel-cepstral distortion in dB. MFCC-based approximation (not Kaldi-exact).

    Previous version computed sum-of-squares over the *coefficient* axis but
    averaged over frames at the end — which dropped the sqrt-2 scaling factor
    convention. Align with the usual literature formulation.
    """
    import torchaudio

    mfcc = torchaudio.transforms.MFCC(
        sample_rate=sr, n_mfcc=n_mfcc,
        melkwargs={"n_fft": 1024, "hop_length": 256, "n_mels": 80},
    )
    n = min(ref.numel(), est.numel())
    ref = ref.flatten()[:n].unsqueeze(0)
    est = est.flatten()[:n].unsqueeze(0)
    a = mfcc(ref)[0, 1:]  # drop c0 (energy)
    b = mfcc(est)[0, 1:]
    m = min(a.size(-1), b.size(-1))
    a, b = a[..., :m], b[..., :m]
    # per-frame euclidean distance, then mean over frames
    frame_dist = (a - b).pow(2).sum(dim=0).sqrt()
    k = (10.0 / np.log(10.0)) * np.sqrt(2.0)
    return float(k * frame_dist.mean())
