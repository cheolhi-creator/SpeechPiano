"""Audio features for the neural backend.

The mel spectrogram must match the pretrained HiFi-GAN vocoder exactly
(speechbrain/tts-hifigan-ljspeech): 22.05 kHz, 1024-point FFT and window, hop 256,
magnitude spectrum, 80 Slaney-normalized Slaney-scale mel bands from 0-8 kHz,
natural-log compression with a 1e-5 floor.
"""
from __future__ import annotations

import numpy as np
import torch

SAMPLE_RATE = 22050
N_FFT = 1024
HOP = 256
N_MELS = 80
F_MIN, F_MAX = 0.0, 8000.0
LOG_FLOOR = 1e-5
FRAME_MS = 1000.0 * HOP / SAMPLE_RATE  # ~11.6 ms


def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    f_sp, min_log_hz, min_log_mel, logstep = 200.0 / 3, 1000.0, 15.0, np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, f / f_sp)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f_sp, min_log_hz, min_log_mel, logstep = 200.0 / 3, 1000.0, 15.0, np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filterbank() -> np.ndarray:
    """[n_freqs, n_mels] triangular Slaney filterbank (same construction as torchaudio)."""
    n_freqs = N_FFT // 2 + 1
    all_freqs = np.linspace(0, SAMPLE_RATE // 2, n_freqs)
    m_pts = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2)
    f_pts = _mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    fb *= 2.0 / (f_pts[2:N_MELS + 2] - f_pts[:N_MELS])
    return fb.astype(np.float32)


_FB_CACHE: dict[torch.device, torch.Tensor] = {}
_WIN_CACHE: dict[torch.device, torch.Tensor] = {}


def mel_spectrogram(audio: torch.Tensor) -> torch.Tensor:
    """audio [..., samples] float in [-1, 1] -> log-mel [..., 80, frames]."""
    dev = audio.device
    if dev not in _FB_CACHE:
        _FB_CACHE[dev] = torch.from_numpy(mel_filterbank()).to(dev)
        _WIN_CACHE[dev] = torch.hann_window(N_FFT, device=dev)
    shape = audio.shape
    spec = torch.stft(audio.reshape(-1, shape[-1]), N_FFT, HOP, N_FFT, _WIN_CACHE[dev],
                      center=True, pad_mode="reflect", return_complex=True).abs()
    mel = torch.matmul(spec.transpose(-1, -2), _FB_CACHE[dev]).transpose(-1, -2)
    mel = torch.log(torch.clamp(mel, min=LOG_FLOOR))
    return mel.reshape(*shape[:-1], N_MELS, mel.shape[-1])


def yin_f0(audio: np.ndarray, sr: int = SAMPLE_RATE, hop: int = HOP, fmin: float = 65.0,
           fmax: float = 600.0, threshold: float = 0.15, win: int = 1024,
           voicing_threshold: float = 0.25) -> np.ndarray:
    """YIN pitch tracker (de Cheveigné & Kawahara 2002). Returns F0 in Hz per frame,
    0 for unvoiced frames. Frames are centered like the mel spectrogram's.
    voicing_threshold: a frame is voiced when its normalized difference at the chosen lag
    is below this (breathier voices need a higher value)."""
    x = np.pad(audio.astype(np.float64), (win // 2, win // 2), mode="reflect")
    n_frames = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx]
    frames -= frames.mean(axis=1, keepdims=True)
    tau_min, tau_max = int(sr / fmax), int(sr / fmin)

    # Difference function via FFT autocorrelation and cumulative energies.
    nfft = 2 * win
    spec = np.fft.rfft(frames, nfft)
    acf = np.fft.irfft(spec * np.conj(spec), nfft)[:, :tau_max + 1]
    sq = np.concatenate([np.zeros((n_frames, 1)), np.cumsum(frames ** 2, axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    e0 = sq[:, win - taus]  # sum x[0 : win-tau]^2
    et = sq[:, win:win + 1] - sq[:, taus]  # sum x[tau : win]^2
    diff = np.maximum(e0 + et - 2 * acf, 0.0)

    # Cumulative mean normalized difference.
    cmnd = np.ones_like(diff)
    cum = np.cumsum(diff[:, 1:], axis=1)
    cmnd[:, 1:] = diff[:, 1:] * taus[1:] / np.maximum(cum, 1e-12)

    f0 = np.zeros(n_frames)
    region = cmnd[:, tau_min:tau_max]
    below = region < threshold
    has = below.any(axis=1)
    first = np.where(has, below.argmax(axis=1), region.argmin(axis=1))
    # Walk down to the local minimum after the first threshold crossing.
    for i in range(n_frames):
        t = first[i]
        while t + 1 < region.shape[1] and region[i, t + 1] < region[i, t]:
            t += 1
        first[i] = t
    best = first + tau_min
    val = cmnd[np.arange(n_frames), best]
    # Parabolic interpolation for sub-sample lag.
    b = np.clip(best, 1, tau_max - 1)
    y0, y1, y2 = (cmnd[np.arange(n_frames), b + k] for k in (-1, 0, 1))
    denom = y0 - 2 * y1 + y2
    ok = np.abs(denom) > 1e-12
    shift = np.where(ok, 0.5 * (y0 - y2) / np.where(ok, denom, 1.0), 0.0)
    lag = b + np.clip(shift, -1, 1)

    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    voiced = (val < voicing_threshold) & (rms > 0.02 * rms.max())
    f0[voiced] = sr / lag[voiced]
    return _median_filter_voiced(f0, 3)


def _median_filter_voiced(f0: np.ndarray, k: int) -> np.ndarray:
    out = f0.copy()
    r = k // 2
    for i in np.nonzero(f0)[0]:
        window = f0[max(0, i - r):i + r + 1]
        window = window[window > 0]
        out[i] = np.median(window)
    return out


def interpolate_f0(f0: np.ndarray) -> np.ndarray:
    """Fill unvoiced gaps by linear interpolation in log-F0 (for conditioning)."""
    voiced = f0 > 0
    if not voiced.any():
        return np.zeros_like(f0)
    lf = np.log(np.where(voiced, f0, 1.0))
    idx = np.arange(len(f0))
    return np.interp(idx, idx[voiced], lf[voiced])
