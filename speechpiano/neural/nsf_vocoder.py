"""Neural source-filter HiFi-GAN (NSF-HiFi-GAN) vocoder.

HiFi-GAN V1 with an explicit excitation source, as in the NSF-HiFi-GAN vocoders used
for singing synthesis (Wang et al. 2019 "neural source-filter"; openvpi/DiffSinger).
A harmonic sine source is built from the F0 track at the audio sample rate and
injected after every upsampling stage, so the network shapes harmonics it is given
instead of having to invent them from the mel. That keeps the voice clean at
pitches the training speaker never reached.

The mel input is exactly the one in ``audio.py`` (so it is a drop-in replacement for
``vocoder.HiFiGAN``); F0 comes as one value per mel frame in Hz, 0 for unvoiced.
The upsampling/residual layers have the same layout as ``HiFiGAN``, so training can
start from the pretrained LJSpeech generator.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import F_MAX, F_MIN, N_FFT, N_MELS, SAMPLE_RATE, _hz_to_mel, _mel_to_hz, mel_filterbank
from .vocoder import LRELU_SLOPE, HiFiGAN, _fold_weight_norm

CHECKPOINT_KIND = "nsf-hifigan"
MIN_SMOOTHING_HZ = 50.0


def _envelope_operators(device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(band->bin interpolation [80, 513], filterbank [513, 80], per-band weight sums [80])."""
    n_bins = N_FFT // 2 + 1
    centers = _mel_to_hz(np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2))[1:-1]
    freqs = np.linspace(0, SAMPLE_RATE / 2, n_bins)
    interp = np.zeros((N_MELS, n_bins))
    pos = np.interp(freqs, centers, np.arange(N_MELS))  # fractional band index per bin, clamped at the ends
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, N_MELS - 1)
    frac = pos - lo
    interp[lo, np.arange(n_bins)] += 1 - frac
    interp[hi, np.arange(n_bins)] += frac
    fb = mel_filterbank()
    as_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    return as_t(interp), as_t(fb), as_t(fb.sum(axis=0))


_ENV_CACHE: dict = {}


def smooth_mel_envelope(mel: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
    """Remove harmonic fine structure from a log-mel, keeping the spectral envelope.

    mel [B, 80, T] (log, as in audio.py), f0 [B, T] Hz (no zeros; fill gaps first).
    The mel is mapped onto the linear-frequency axis, each frame's magnitude spectrum is
    averaged over a window exactly one F0 wide (which cancels a harmonic comb, as in
    STRAIGHT/CheapTrick) and the result is mel-filtered again. Flat spectra map to
    themselves, so the envelope's level is kept.
    """
    if mel.device not in _ENV_CACHE:
        _ENV_CACHE[mel.device] = _envelope_operators(mel.device)
    interp, fb, band_sums = _ENV_CACHE[mel.device]
    spec = torch.exp(torch.einsum("bmt,mk->btk", mel, interp))  # [B, T, bins]
    n_bins = spec.shape[-1]
    bin_hz = SAMPLE_RATE / N_FFT
    half = torch.clamp(f0, min=MIN_SMOOTHING_HZ)[..., None] / (2 * bin_hz)  # [B, T, 1] bins
    pad = int(math.ceil(half.max().item())) + 2
    padded = F.pad(spec, (pad, pad), mode="reflect") if pad < n_bins else F.pad(spec, (pad, pad), mode="replicate")
    # Integral of the piecewise-constant spectrum: cum[j] = sum of bins < j (bin j spans [j-.5, j+.5]).
    cum = F.pad(torch.cumsum(padded, -1), (1, 0))

    def integral(x):  # x: position in padded-bin coordinates of a bin edge
        x = x.clamp(0, cum.shape[-1] - 1.001)
        i = x.floor().long()
        frac = x - i
        return cum.gather(-1, i) * (1 - frac) + cum.gather(-1, i + 1) * frac

    centre = torch.arange(n_bins, device=mel.device, dtype=mel.dtype) + pad + 0.5
    avg = (integral(centre + half) - integral(centre - half)) / (2 * half)
    env = torch.einsum("btk,km->bmt", avg, fb) / band_sums[None, :, None]
    return torch.log(torch.clamp(env, min=1e-5))


def fill_unvoiced(f0: torch.Tensor) -> torch.Tensor:
    """[B, T] F0 with zeros for unvoiced -> each zero replaced by the last voiced value
    before it (or the first voiced value after it, for leading zeros)."""
    voiced = f0 > 0
    idx = torch.arange(f0.shape[-1], device=f0.device).expand_as(f0)
    last = torch.where(voiced, idx, torch.zeros_like(idx)).cummax(-1).values
    out = f0.gather(-1, last)
    first = torch.where(voiced, idx, torch.full_like(idx, f0.shape[-1] - 1)).min(-1, keepdim=True).values
    return torch.where(out > 0, out, f0.gather(-1, first))


class HarmonicSource(nn.Module):
    """F0 [B, T_frames] -> excitation [B, 1, T_frames * hop].

    Fundamental plus ``n_harmonics`` overtones, phase-locked to each other, mixed by a
    learned linear layer. Harmonics above Nyquist are muted (no aliasing at high
    pitch). Unvoiced samples get Gaussian noise instead.
    """

    def __init__(self, hop: int, sample_rate: int = SAMPLE_RATE, n_harmonics: int = 8,
                 sine_amp: float = 0.1, noise_std: float = 0.003, voiced_threshold: float = 10.0):
        super().__init__()
        self.hop, self.sample_rate = hop, sample_rate
        self.sine_amp, self.noise_std, self.voiced_threshold = sine_amp, noise_std, voiced_threshold
        self.register_buffer("orders", torch.arange(1, n_harmonics + 2, dtype=torch.float64)[None, :, None],
                             persistent=False)
        self.merge = nn.Linear(n_harmonics + 1, 1)

    def upsample(self, f0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Frame-rate F0 -> sample-rate F0 (linear, across gaps filled with the nearest
        voiced pitch) and voicing mask (nearest)."""
        voiced = (f0 > self.voiced_threshold).float()
        filled = fill_unvoiced(f0 * voiced)
        f0_up = F.interpolate(filled[:, None], scale_factor=self.hop, mode="linear", align_corners=False)[:, 0]
        uv_up = voiced.repeat_interleave(self.hop, dim=-1)
        return f0_up, uv_up

    def forward(self, f0: torch.Tensor) -> torch.Tensor:
        f0_up, uv = self.upsample(f0)
        # Phase in cycles of the fundamental, accumulated in float64: float32 loses the
        # fraction after a few seconds of audio.
        phase = torch.cumsum(f0_up.double() / self.sample_rate, dim=-1)[:, None, :]  # [B, 1, N]
        phase = torch.remainder(phase * self.orders, 1.0).float()  # [B, H+1, N]
        if self.training:
            init = torch.rand(phase.shape[0], phase.shape[1], 1, device=phase.device)
            init[:, 0] = 0.0  # fundamental keeps phase 0, overtones get random offsets
            phase = phase + init
        below_nyquist = (f0_up[:, None, :] * self.orders.float() < self.sample_rate / 2).float()
        sines = self.sine_amp * torch.sin(2 * math.pi * phase) * below_nyquist
        uv = uv[:, None, :]
        noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
        excitation = sines * uv + noise_amp * torch.randn_like(sines)
        return torch.tanh(self.merge(excitation.transpose(1, 2))).transpose(1, 2)


class NSFHiFiGAN(HiFiGAN):
    """HiFi-GAN V1 + harmonic source injected after each upsampling stage.

    envelope=True: the mel is first reduced to its spectral envelope
    (``smooth_mel_envelope``), so all pitch information has to come from the F0 source;
    harmonic detail in the mel, right or wrong, is ignored.
    n_harmonics=0: no harmonic source at all, i.e. plain HiFi-GAN trained with this code
    (F0 is accepted and ignored). With an over-smoothed acoustic model the source makes
    fricatives buzz (male voice: periodicity 0.44 vs 0.23-0.33 in his recordings); without
    it they stay noise-like."""

    def __init__(self, n_harmonics: int = 8, envelope: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.envelope = envelope
        self.config = {"n_harmonics": n_harmonics, "envelope": envelope, **kwargs}
        self.source = HarmonicSource(self.hop, n_harmonics=n_harmonics) if n_harmonics else None
        self.noise_convs = nn.ModuleList()
        up_factors = kwargs.get("up_factors", (8, 8, 2, 2))
        for i, up in enumerate(self.ups if n_harmonics else []):
            ch = up.conv.out_channels
            stride = int(np.prod(up_factors[i + 1:]))  # source rate -> this stage's rate
            if stride > 1:
                conv = nn.Conv1d(1, ch, 2 * stride, stride=stride, padding=stride // 2)
            else:
                conv = nn.Conv1d(1, ch, 1)
            # Small init: the pretrained path starts almost undisturbed and learns to
            # lean on the source as training goes on.
            nn.init.normal_(conv.weight, 0.0, 0.01 / math.sqrt(conv.kernel_size[0]))
            nn.init.zeros_(conv.bias)
            self.noise_convs.append(conv)

    def forward(self, mel: torch.Tensor, f0: torch.Tensor, padding: int | None = None) -> torch.Tensor:
        """mel [B, 80, T], f0 [B, T] Hz (0 = unvoiced) -> audio [B, T * 256].

        padding: frames of replicate padding added on each side and trimmed off again
        (defaults to ``inference_padding``; training uses 0)."""
        p = self.inference_padding if padding is None else padding
        if self.envelope:
            mel = smooth_mel_envelope(mel, fill_unvoiced(f0))
        if p:
            mel = F.pad(mel, (p, p), mode="replicate")
            f0 = F.pad(f0[:, None], (p, p), mode="replicate")[:, 0]
        source = self.source(f0) if self.source is not None else None
        x = self.conv_pre(mel)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, LRELU_SLOPE))
            if source is not None:
                x = x + self.noise_convs[i](source)[..., : x.shape[-1]]
            blocks = self.resblocks[i * self.num_kernels:(i + 1) * self.num_kernels]
            x = sum(b(x) for b in blocks) / self.num_kernels
        x = torch.tanh(self.conv_post(F.leaky_relu(x)))
        x = x.squeeze(1)
        return x[:, p * self.hop: x.shape[1] - p * self.hop] if p else x

    @classmethod
    def from_pretrained_hifigan(cls, path: str | Path, **kwargs) -> "NSFHiFiGAN":
        """Fresh NSF generator whose shared layers come from a plain HiFi-GAN checkpoint."""
        model = cls(**kwargs)
        state = _fold_weight_norm(torch.load(path, map_location="cpu", weights_only=True))
        own = model.state_dict()
        shared = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(shared, strict=False)
        model.loaded_keys = sorted(shared)
        return model

    def export_state(self) -> dict:
        """Inference checkpoint: plain (weight-norm-folded) weights plus config."""
        state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        return {"kind": CHECKPOINT_KIND, "config": self.config, "generator": _fold_weight_norm(state)}

    @classmethod
    def from_checkpoint(cls, path: str | Path, device="cpu") -> "NSFHiFiGAN":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("kind") != CHECKPOINT_KIND:
            raise ValueError(f"{path} is not an NSF-HiFi-GAN checkpoint")
        model = cls(**ck["config"])
        model.load_state_dict(ck["generator"])
        return model.to(device).eval()


def apply_weight_norm(module: nn.Module) -> nn.Module:
    """Weight-normalize every conv (used while training; folded away on export)."""
    for m in list(module.modules()):
        if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d, nn.Conv2d)):
            nn.utils.parametrizations.weight_norm(m)
    return module


def is_nsf_checkpoint(path: str | Path) -> bool:
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(ck, dict) and ck.get("kind") == CHECKPOINT_KIND
