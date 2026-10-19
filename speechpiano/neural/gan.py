"""HiFi-GAN discriminators and losses (Kong et al. 2020), for vocoder training.

Multi-period discriminator: the waveform folded into [T / p, p] 2-D grids for prime
periods p, so each sub-discriminator sees one phase of a periodic structure.
Multi-scale discriminator: 1-D convs on the raw, 2x and 4x average-pooled waveform.
Losses are least-squares GAN, feature matching and mel L1.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm

from .audio import mel_spectrogram
from .vocoder import LRELU_SLOPE


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, k: int = 5, s: int = 3):
        super().__init__()
        self.period = period
        chans = [1, 32, 128, 512, 1024]
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv2d(a, b, (k, 1), (s, 1), padding=((k - 1) // 2, 0)))
            for a, b in zip(chans[:-1], chans[1:]))
        self.convs.append(weight_norm(nn.Conv2d(1024, 1024, (k, 1), 1, padding=((k - 1) // 2, 0))))
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        b, c, t = x.shape
        if t % self.period:
            n_pad = self.period - t % self.period
            x = F.pad(x, (0, n_pad), mode="reflect")
            t += n_pad
        x = x.view(b, c, t // self.period, self.period)
        feats = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            feats.append(x)
        x = self.post(x)
        feats.append(x)
        return x.flatten(1), feats


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discriminators = nn.ModuleList(PeriodDiscriminator(p) for p in periods)

    def forward(self, x):
        return [d(x) for d in self.discriminators]


class ScaleDiscriminator(nn.Module):
    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()
        norm = spectral_norm if use_spectral_norm else weight_norm
        # (in, out, kernel, stride, groups)
        layers = [(1, 128, 15, 1, 1), (128, 128, 41, 2, 4), (128, 256, 41, 2, 16), (256, 512, 41, 4, 16),
                  (512, 1024, 41, 4, 16), (1024, 1024, 41, 1, 16), (1024, 1024, 5, 1, 1)]
        self.convs = nn.ModuleList(norm(nn.Conv1d(a, b, k, s, groups=g, padding=(k - 1) // 2))
                                   for a, b, k, s, g in layers)
        self.post = norm(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        feats = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            feats.append(x)
        x = self.post(x)
        feats.append(x)
        return x.flatten(1), feats


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([ScaleDiscriminator(use_spectral_norm=True),
                                             ScaleDiscriminator(), ScaleDiscriminator()])
        self.pool = nn.AvgPool1d(4, 2, padding=2)

    def forward(self, x):
        out = []
        for i, d in enumerate(self.discriminators):
            if i:
                x = self.pool(x)
            out.append(d(x))
        return out


# -- losses: each takes lists of (score, features) per sub-discriminator -------------

def discriminator_loss(real, fake) -> torch.Tensor:
    """LSGAN: real scores toward 1, generated toward 0."""
    return sum(torch.mean((1 - r) ** 2) + torch.mean(g ** 2) for (r, _), (g, _) in zip(real, fake))


def generator_adv_loss(fake) -> torch.Tensor:
    return sum(torch.mean((1 - g) ** 2) for g, _ in fake)


def feature_matching_loss(real, fake) -> torch.Tensor:
    """L1 between discriminator activations on real and generated audio (x2, as in the paper)."""
    loss = 0.0
    for (_, fr), (_, fg) in zip(real, fake):
        for a, b in zip(fr, fg):
            loss = loss + torch.mean(torch.abs(a.detach() - b))
    return 2 * loss


def mel_l1_loss(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """L1 between log-mels (the same features the vocoder is conditioned on)."""
    return F.l1_loss(mel_spectrogram(y_hat), mel_spectrogram(y))
