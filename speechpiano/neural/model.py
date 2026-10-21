"""FastSpeech2-style acoustic model: tokens + durations + pitch -> log-mel.

Durations (frames per token) and the frame-level pitch contour are explicit inputs,
so they can come from the learned predictors, from SpeechPiano's prosody rules, or
from the user directly. Pitch is z-normalized log-F0, interpolated through unvoiced
regions; voicing itself is left to the phonemes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AcousticConfig:
    n_symbols: int
    n_mels: int = 80
    d_model: int = 256
    heads: int = 2
    enc_layers: int = 4
    dec_layers: int = 4
    ffn: int = 1024
    ffn_kernel: int = 9
    dropout: float = 0.2
    var_kernel: int = 3
    postnet_ch: int = 512
    bert_dim: int = 0  # >0: contextual word features (e.g. DistilBERT, 768) feed the predictors
    # "encoder": the pitch predictor reads the encoder output (+ word features if bert_dim).
    # "bert": it reads word features plus its own phoneme embedding only. The trained
    # encoder partly memorizes training-sentence intonation, which crowds out BERT.
    pitch_from: str = "encoder"
    dur_from: str = "encoder"  # same choice for the duration predictor


def sinusoid_encoding(length: int, d: int, device) -> torch.Tensor:
    pos = torch.arange(length, device=device).float()[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(length, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def lengths_to_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """True at padded positions."""
    max_len = max_len or int(lengths.max())
    return torch.arange(max_len, device=lengths.device)[None, :] >= lengths[:, None]


class FFTBlock(nn.Module):
    def __init__(self, c: AcousticConfig):
        super().__init__()
        self.attn = nn.MultiheadAttention(c.d_model, c.heads, dropout=c.dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(c.d_model)
        self.conv1 = nn.Conv1d(c.d_model, c.ffn, c.ffn_kernel, padding=c.ffn_kernel // 2)
        self.conv2 = nn.Conv1d(c.ffn, c.d_model, 1)
        self.norm2 = nn.LayerNorm(c.d_model)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, pad_mask):
        a, _ = self.attn(x, x, x, key_padding_mask=pad_mask, need_weights=False)
        x = self.norm1(x + self.drop(a))
        x = x.masked_fill(pad_mask[..., None], 0.0)
        h = self.conv2(F.relu(self.conv1(x.transpose(1, 2)))).transpose(1, 2)
        x = self.norm2(x + self.drop(h))
        return x.masked_fill(pad_mask[..., None], 0.0)


class VariancePredictor(nn.Module):
    def __init__(self, c: AcousticConfig):
        super().__init__()
        k = c.var_kernel
        self.conv1 = nn.Conv1d(c.d_model, c.d_model, k, padding=k // 2)
        self.norm1 = nn.LayerNorm(c.d_model)
        self.conv2 = nn.Conv1d(c.d_model, c.d_model, k, padding=k // 2)
        self.norm2 = nn.LayerNorm(c.d_model)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(c.d_model, 1)

    def forward(self, x, pad_mask):
        h = self.drop(self.norm1(F.relu(self.conv1(x.transpose(1, 2))).transpose(1, 2)))
        h = self.drop(self.norm2(F.relu(self.conv2(h.transpose(1, 2))).transpose(1, 2)))
        return self.out(h).squeeze(-1).masked_fill(pad_mask, 0.0)


class PostNet(nn.Module):
    def __init__(self, c: AcousticConfig, layers: int = 5, k: int = 5):
        super().__init__()
        chans = [c.n_mels] + [c.postnet_ch] * (layers - 1) + [c.n_mels]
        self.convs = nn.ModuleList(
            nn.Sequential(nn.Conv1d(chans[i], chans[i + 1], k, padding=k // 2), nn.BatchNorm1d(chans[i + 1]))
            for i in range(layers))
        self.drop = nn.Dropout(0.5)

    def forward(self, x):  # B, 80, T
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i < len(self.convs) - 1:
                x = torch.tanh(x)
            x = self.drop(x)
        return x


def regulate_length(x: torch.Tensor, durations: torch.Tensor, max_len: int | None = None):
    """Repeat each token's encoding durations[b, i] times. Returns (frames, frame_lens)."""
    out = [torch.repeat_interleave(x[b], durations[b].clamp(min=0), dim=0) for b in range(x.shape[0])]
    lens = torch.tensor([o.shape[0] for o in out], device=x.device)
    max_len = max_len or max(1, int(lens.max()))
    padded = x.new_zeros(x.shape[0], max_len, x.shape[2])
    for b, o in enumerate(out):
        n = min(o.shape[0], max_len)
        padded[b, :n] = o[:n]
    return padded, lens.clamp(max=max_len)


def expand_token_values(values: torch.Tensor, durations: torch.Tensor, max_len: int) -> torch.Tensor:
    """[B, Tt] per-token values -> [B, max_len] per-frame values."""
    return regulate_length(values[..., None], durations, max_len)[0].squeeze(-1)


def smooth_frames(x: torch.Tensor, sigma: float = 3.0) -> torch.Tensor:
    """Gaussian smoothing along time of [B, T]."""
    r = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device).float() / sigma) ** 2)
    k = (k / k.sum())[None, None, :]
    return F.conv1d(F.pad(x[:, None, :], (r, r), mode="replicate"), k).squeeze(1)


class AcousticModel(nn.Module):
    def __init__(self, c: AcousticConfig):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.n_symbols, c.d_model, padding_idx=0)
        self.encoder = nn.ModuleList(FFTBlock(c) for _ in range(c.enc_layers))
        self.duration_predictor = VariancePredictor(c)
        self.pitch_predictor = VariancePredictor(c)
        self.pitch_embed = nn.Conv1d(1, c.d_model, 9, padding=4)
        if c.bert_dim:
            # Zero-initialized, so adding it to a trained model starts from its exact behaviour.
            self.bert_proj = nn.Linear(c.bert_dim, c.d_model)
            nn.init.zeros_(self.bert_proj.weight)
            nn.init.zeros_(self.bert_proj.bias)
        if c.pitch_from == "bert":
            self.pitch_token_embed = nn.Embedding(c.n_symbols, c.d_model, padding_idx=0)
            self.pitch_bert_proj = nn.Linear(c.bert_dim, c.d_model)
        if getattr(c, "dur_from", "encoder") == "bert":
            self.dur_token_embed = nn.Embedding(c.n_symbols, c.d_model, padding_idx=0)
            self.dur_bert_proj = nn.Linear(c.bert_dim, c.d_model)
        self.decoder = nn.ModuleList(FFTBlock(c) for _ in range(c.dec_layers))
        self.mel_out = nn.Linear(c.d_model, c.n_mels)
        self.postnet = PostNet(c)

    def encode(self, tokens, text_lens):
        mask = lengths_to_mask(text_lens, tokens.shape[1])
        x = self.embed(tokens) * math.sqrt(self.config.d_model)
        x = x + sinusoid_encoding(tokens.shape[1], self.config.d_model, tokens.device)[None]
        for block in self.encoder:
            x = block(x, mask)
        return x, mask

    def decode(self, x, durations, pitch_frames, max_len=None):
        h, frame_lens = regulate_length(x, durations, max_len)
        T = h.shape[1]
        pitch_frames = pitch_frames[:, :T]
        if pitch_frames.shape[1] < T:
            pitch_frames = F.pad(pitch_frames, (0, T - pitch_frames.shape[1]), mode="replicate")
        mask = lengths_to_mask(frame_lens, T)
        h = h + self.pitch_embed(pitch_frames[:, None, :]).transpose(1, 2)
        h = h + sinusoid_encoding(T, self.config.d_model, h.device)[None]
        h = h.masked_fill(mask[..., None], 0.0)
        for block in self.decoder:
            h = block(h, mask)
        mel = self.mel_out(h).transpose(1, 2)  # B, 80, T
        mel_post = mel + self.postnet(mel)
        return mel, mel_post, frame_lens

    def predictor_input(self, x, bert=None):
        """Encoder output, plus projected word features when the model uses them."""
        if bert is not None and self.config.bert_dim:
            x = x + self.bert_proj(bert)
        return x

    def forward(self, tokens, text_lens, durations, pitch_frames, max_frames=None, bert=None):
        """Teacher-forced pass for training. Returns predictions for all losses."""
        x, mask = self.encode(tokens, text_lens)
        log_dur_pred = self.duration_predictor(self.duration_input(x, bert, tokens), mask)
        pitch_pred = self.pitch_predictor(self.pitch_input(x, bert, tokens), mask)
        mel, mel_post, frame_lens = self.decode(x, durations, pitch_frames, max_frames)
        return mel, mel_post, log_dur_pred, pitch_pred, frame_lens

    def pitch_input(self, x, bert=None, tokens=None):
        if self.config.pitch_from == "bert":
            return self.pitch_token_embed(tokens) + self.pitch_bert_proj(bert)
        return self.predictor_input(x, bert)

    def duration_input(self, x, bert=None, tokens=None):
        if getattr(self.config, "dur_from", "encoder") == "bert":
            return self.dur_token_embed(tokens) + self.dur_bert_proj(bert)
        return self.predictor_input(x, bert)

    def predict_prosody(self, x, mask, bert=None, tokens=None):
        """Learned prosody for encoded tokens: (frames per token, normalized pitch per token)."""
        frames = torch.exp(self.duration_predictor(self.duration_input(x, bert, tokens), mask)) - 1
        return frames.clamp(min=0), self.pitch_predictor(self.pitch_input(x, bert, tokens), mask)
