"""HiFi-GAN generator (Kong et al. 2020), V1 configuration.

A from-scratch implementation whose parameter layout matches speechbrain's
``HifiganGenerator`` so the pretrained LJSpeech weights (Apache-2.0,
speechbrain/tts-hifigan-ljspeech) load directly. Weight normalization is folded
into plain weights at load time, since it only matters for training.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LRELU_SLOPE = 0.1


class SameConv1d(nn.Module):
    """Conv1d with 'same' reflect padding, as speechbrain's Conv1d does."""

    def __init__(self, cin, cout, k, dilation=1, bias=True):
        super().__init__()
        self.pad = dilation * (k - 1) // 2
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation, bias=bias)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, self.pad), mode="reflect"))


class ResBlock1(nn.Module):
    def __init__(self, ch, k, dilations):
        super().__init__()
        self.convs1 = nn.ModuleList(SameConv1d(ch, ch, k, d) for d in dilations)
        self.convs2 = nn.ModuleList(SameConv1d(ch, ch, k, 1) for _ in dilations)

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c2(F.leaky_relu(c1(F.leaky_relu(x, LRELU_SLOPE)), LRELU_SLOPE))
            x = x + xt
        return x


class HiFiGAN(nn.Module):
    def __init__(self, in_ch=80, init_ch=512, up_factors=(8, 8, 2, 2), up_kernels=(16, 16, 4, 4),
                 rb_kernels=(3, 7, 11), rb_dilations=((1, 3, 5),) * 3, inference_padding=5):
        super().__init__()
        self.inference_padding = inference_padding
        self.num_kernels = len(rb_kernels)
        self.conv_pre = SameConv1d(in_ch, init_ch, 7)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = init_ch
        for i, (u, k) in enumerate(zip(up_factors, up_kernels)):
            self.ups.append(_TransposedConv(ch, ch // 2, k, u))
            ch //= 2
            for rk, rd in zip(rb_kernels, rb_dilations):
                self.resblocks.append(ResBlock1(ch, rk, rd))
        self.conv_post = SameConv1d(ch, 1, 7)
        self.hop = 1
        for u in up_factors:
            self.hop *= u

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel [B, 80, T] -> audio [B, T * 256]."""
        p = self.inference_padding
        x = self.conv_pre(F.pad(mel, (p, p), mode="replicate"))
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, LRELU_SLOPE))
            blocks = self.resblocks[i * self.num_kernels:(i + 1) * self.num_kernels]
            x = sum(b(x) for b in blocks) / self.num_kernels
        x = torch.tanh(self.conv_post(F.leaky_relu(x)))
        x = x.squeeze(1)
        return x[:, p * self.hop: x.shape[1] - p * self.hop]

    @classmethod
    def from_checkpoint(cls, path: str | Path, device="cpu") -> "HiFiGAN":
        model = cls()
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(_fold_weight_norm(state))
        return model.to(device).eval()


class _TransposedConv(nn.Module):
    def __init__(self, cin, cout, k, stride):
        super().__init__()
        self.conv = nn.ConvTranspose1d(cin, cout, k, stride, padding=(k - stride) // 2)

    def forward(self, x):
        return self.conv(x)


def _fold_weight_norm(state: dict) -> dict:
    """Turn weight-normalized (weight_g, weight_v) pairs into plain weights."""
    pairs = [("weight_g", "weight_v"),
             ("parametrizations.weight.original0", "parametrizations.weight.original1")]
    out = {}
    for key, val in state.items():
        for g_name, v_name in pairs:
            if key.endswith(g_name):
                base = key[: -len(g_name)]
                v = state[base + v_name]
                # torch's default weight norm (dim=0): one gain per slice along axis 0.
                norm = torch.linalg.vector_norm(v, dim=tuple(range(1, v.dim())), keepdim=True)
                out[base + "weight"] = val * v / norm
                break
            if key.endswith(v_name):
                break
        else:
            out[key] = val
    return out
