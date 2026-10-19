"""Neural grapheme-to-phoneme conversion, run with numpy only.

A small encoder-decoder transformer trained on CMUdict (tools/g2p/train_g2p.py) predicts
ARPAbet phonemes with stress for words that aren't in any dictionary. Training uses
PyTorch; this module re-implements the forward pass in numpy, so the formant backend
keeps numpy as its only requirement.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .phonemes import PHONES as _PHONE_TABLE

PAD, BOS, EOS, UNK = 0, 1, 2, 3
LETTERS = ["<pad>", "<bos>", "<eos>", "<unk>"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
_ARPA = [p for p in _PHONE_TABLE if p not in ("pau", "_asp")]
PHONES = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(
    f"{p}{s}" for p in _ARPA if _PHONE_TABLE[p].is_vowel for s in "012") + sorted(
    p for p in _ARPA if not _PHONE_TABLE[p].is_vowel)
_LETTER_ID = {c: i for i, c in enumerate(LETTERS)}

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "g2p" / "g2p_transformer.npz"


def encode_word(word: str) -> list[int]:
    return [_LETTER_ID.get(c, UNK) for c in word.lower()]


def _layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _sinusoid(n, d):
    pos = np.arange(n)[:, None]
    div = np.exp(np.arange(0, d, 2) * (-np.log(10000.0) / d))
    pe = np.zeros((n, d), dtype=np.float32)
    pe[:, 0::2], pe[:, 1::2] = np.sin(pos * div), np.cos(pos * div)
    return pe


class NeuralG2P:
    """Greedy decoding of the exported transformer. Returns [(phone, stress)] like G2P."""

    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS):
        z = np.load(weights)
        self.cfg = json.loads(str(z["config"]))
        self.w = {k: z[k] for k in z.files if k != "config"}
        self.d, self.h = self.cfg["d"], self.cfg["heads"]
        self.pe = _sinusoid(64, self.d)

    def _lin(self, x, name):
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def _ln(self, x, name):
        return _layer_norm(x, self.w[f"{name}.weight"], self.w[f"{name}.bias"])

    def _attn(self, x, mem, name, mask):
        dk = self.d // self.h
        heads = lambda t: t.reshape(t.shape[0], self.h, dk).transpose(1, 0, 2)  # noqa: E731
        q, k, v = heads(self._lin(x, f"{name}.q")), heads(self._lin(mem, f"{name}.k")), heads(self._lin(mem, f"{name}.v"))
        att = q @ k.transpose(0, 2, 1) / np.sqrt(dk)
        if mask is not None:
            att = np.where(mask, -1e9, att)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        out = (att @ v).transpose(1, 0, 2).reshape(x.shape[0], self.d)
        return self._lin(out, f"{name}.o")

    def _ffn(self, x, name):
        return self._lin(np.maximum(self._lin(x, f"{name}.ff1"), 0.0), f"{name}.ff2")

    def _encode(self, ids):
        x = self.w["src_emb.weight"][ids] * np.sqrt(self.d) + self.pe[: len(ids)]
        for i in range(self.cfg["layers"]):
            p = f"enc.{i}"
            h = self._ln(x, f"{p}.ln1")
            x = x + self._attn(h, h, f"{p}.att", None)
            x = x + self._ffn(self._ln(x, f"{p}.ln3"), p)
        return self._ln(x, "enc_ln")

    def _decode_last(self, ys, mem):
        T = len(ys)
        y = self.w["tgt_emb.weight"][ys] * np.sqrt(self.d) + self.pe[:T]
        causal = np.triu(np.ones((T, T), dtype=bool), 1)[None]
        for i in range(self.cfg["layers"]):
            p = f"dec.{i}"
            h = self._ln(y, f"{p}.ln1")
            y = y + self._attn(h, h, f"{p}.att", causal)
            y = y + self._attn(self._ln(y, f"{p}.ln2"), mem, f"{p}.xatt", None)
            y = y + self._ffn(self._ln(y, f"{p}.ln3"), p)
        return self._lin(self._ln(y[-1:], "dec_ln"), "out")[0]

    def symbols(self, word: str, max_len: int = 40) -> list[str]:
        ids = encode_word(word)
        if not ids:
            return []
        mem = self._encode(np.array(ids))
        ys = [BOS]
        for _ in range(max_len):
            nxt = int(np.argmax(self._decode_last(np.array(ys), mem)))
            if nxt == EOS:
                break
            ys.append(nxt)
        return [PHONES[i] for i in ys[1:] if i > UNK]

    def __call__(self, word: str):
        out = []
        for s in self.symbols(word):
            if s[-1] in "012":
                out.append((s[:-1], int(s[-1])))
            else:
                out.append((s, -1))
        return out
