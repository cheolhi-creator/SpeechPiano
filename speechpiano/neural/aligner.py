"""Unsupervised text-to-speech alignment (Badlani et al. 2021, "One TTS Alignment
To Rule Them All").

A small model learns a soft monotonic attention between phoneme tokens and mel
frames with the forward-sum (CTC) objective. Monotonic alignment search then turns
the attention into hard per-token durations, which supervise the acoustic model.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(cin, cout, k):
    return nn.Conv1d(cin, cout, k, padding=k // 2)


class Aligner(nn.Module):
    def __init__(self, n_symbols: int, n_mels: int = 80, d_text: int = 256, d_att: int = 80,
                 temperature: float = 0.0005):
        super().__init__()
        self.temperature = temperature
        self.embed = nn.Embedding(n_symbols, d_text, padding_idx=0)
        self.text_enc = nn.Sequential(_conv(d_text, d_text, 5), nn.ReLU(), _conv(d_text, d_text, 5), nn.ReLU())
        self.key_proj = nn.Sequential(_conv(d_text, 2 * d_text, 3), nn.ReLU(), _conv(2 * d_text, d_att, 1))
        self.query_proj = nn.Sequential(_conv(n_mels, 2 * n_mels, 3), nn.ReLU(), _conv(2 * n_mels, n_mels, 1),
                                        nn.ReLU(), _conv(n_mels, d_att, 1))

    def forward(self, tokens, text_lens, mel, mel_lens, use_prior: bool = True):
        """tokens [B, Tt], mel [B, 80, Tm] -> attention log-probs [B, Tm, Tt]."""
        keys = self.key_proj(self.text_enc(self.embed(tokens).transpose(1, 2)))  # B, d, Tt
        queries = self.query_proj((mel + 5.0) / 2.5)  # B, d, Tm; log-mel roughly to unit range
        # Squared distance via |q|^2 + |k|^2 - 2 q.k (avoids a B x d x Tm x Tt tensor).
        dist = (queries.pow(2).sum(1)[:, :, None] + keys.pow(2).sum(1)[:, None, :]
                - 2 * torch.bmm(queries.transpose(1, 2), keys))
        logits = -self.temperature * dist
        text_mask = torch.arange(tokens.shape[1], device=tokens.device)[None, :] >= text_lens[:, None]
        logits = logits.masked_fill(text_mask[:, None, :], -1e9)
        logprob = F.log_softmax(logits, dim=-1)
        if use_prior:
            logprob = logprob + beta_binomial_log_prior(text_lens, mel_lens, tokens.shape[1], mel.shape[2])
        return logprob.masked_fill(text_mask[:, None, :], -1e9)


def beta_binomial_log_prior(text_lens, mel_lens, max_text, max_mel, scaling: float = 1.0):
    """log P(token | frame) under a beta-binomial prior that favours the diagonal."""
    dev = text_lens.device
    n = (text_lens - 1).float()[:, None, None]  # B,1,1
    k = torch.arange(max_text, device=dev).float()[None, None, :]
    i = torch.arange(1, max_mel + 1, device=dev).float()[None, :, None]
    m = mel_lens.float()[:, None, None]
    a = scaling * i
    b = scaling * (m + 1 - i).clamp(min=1e-3)
    lbeta = lambda x, y: torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)  # noqa: E731
    nk = (n - k).clamp(min=0)
    logp = (torch.lgamma(n + 1) - torch.lgamma(k + 1) - torch.lgamma(nk + 1)
            + lbeta(k + a, nk + b) - lbeta(a, b))
    return torch.where(k <= n, logp, torch.full_like(logp, -1e9))


def forward_sum_loss(logprob, text_lens, mel_lens, blank_logprob: float = -1.0):
    """CTC over the attention matrix: every token must be visited, in order."""
    B, Tm, Tt = logprob.shape
    lp = F.pad(logprob, (1, 0), value=blank_logprob)
    invalid = torch.arange(Tt + 1, device=lp.device)[None, :] > text_lens[:, None]
    lp = F.log_softmax(lp.masked_fill(invalid[:, None, :], -1e9), dim=-1)
    targets = torch.arange(1, Tt + 1, device=lp.device)[None, :].expand(B, -1)
    return F.ctc_loss(lp.transpose(0, 1), targets, mel_lens, text_lens, blank=0,
                      reduction="mean", zero_infinity=True)


def monotonic_alignment(logprob: np.ndarray) -> np.ndarray:
    """Viterbi path through [Tm, Tt] log-probs where each frame advances by 0 or 1
    token, starting at token 0 and ending at the last token. Returns per-token frame
    counts (each >= 1, summing to Tm)."""
    tm, tt = logprob.shape
    if tm < tt:
        raise ValueError(f"fewer frames ({tm}) than tokens ({tt})")
    q = np.full((tm, tt), -np.inf)
    q[0, 0] = logprob[0, 0]
    for i in range(1, tm):
        prev = q[i - 1]
        q[i] = logprob[i] + np.maximum(prev, np.concatenate([[-np.inf], prev[:-1]]))
    path = np.empty(tm, dtype=np.int64)
    j = tt - 1
    for i in range(tm - 1, -1, -1):
        path[i] = j
        if i > 0 and j > 0 and (j == i or q[i - 1, j - 1] > q[i - 1, j]):
            j -= 1
    return np.bincount(path, minlength=tt)
