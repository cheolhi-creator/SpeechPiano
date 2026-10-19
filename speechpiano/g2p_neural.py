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
    """Greedy decoding of the exported transformer, batched: all words of a batch are
    decoded in lockstep, so each step reads the weights from memory once for all of
    them (single-word decoding is memory-bound). Returns [(phone, stress)] like G2P."""

    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS):
        z = np.load(weights)
        self.cfg = json.loads(str(z["config"]))
        # Linear weights stored transposed and contiguous: x @ W is the hot path.
        self.w = {k: (np.ascontiguousarray(z[k].T) if k.endswith(".weight") and z[k].ndim == 2
                      and not k.endswith("_emb.weight") else z[k]) for k in z.files if k != "config"}
        self.d, self.h = self.cfg["d"], self.cfg["heads"]
        self.dk = self.d // self.h
        self.pe = _sinusoid(64, self.d)

    def _lin(self, x, name):
        return x @ self.w[f"{name}.weight"] + self.w[f"{name}.bias"]

    def _ln(self, x, name):
        return _layer_norm(x, self.w[f"{name}.weight"], self.w[f"{name}.bias"])

    def _heads(self, t):  # B, T, d -> B, h, T, dk
        return t.reshape(t.shape[0], t.shape[1], self.h, self.dk).transpose(0, 2, 1, 3)

    def _attend(self, q, k, v, key_pad=None):  # q: B,h,Tq,dk; k,v: B,h,Tk,dk; key_pad: B,Tk
        att = q @ k.transpose(0, 1, 3, 2) / np.sqrt(self.dk)
        if key_pad is not None:
            att = np.where(key_pad[:, None, None, :], -1e9, att)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        out = att @ v
        return out.transpose(0, 2, 1, 3).reshape(q.shape[0], q.shape[2], self.d)

    def _ffn(self, x, name):
        return self._lin(np.maximum(self._lin(x, f"{name}.ff1"), 0.0), f"{name}.ff2")

    def _encode(self, ids, pad):  # ids, pad: B, L
        x = self.w["src_emb.weight"][ids] * np.sqrt(self.d) + self.pe[: ids.shape[1]]
        for i in range(self.cfg["layers"]):
            p = f"enc.{i}"
            h = self._ln(x, f"{p}.ln1")
            q, k, v = (self._heads(self._lin(h, f"{p}.att.{n}")) for n in "qkv")
            x = x + self._lin(self._attend(q, k, v, pad), f"{p}.att.o")
            x = x + self._ffn(self._ln(x, f"{p}.ln3"), p)
        return self._ln(x, "enc_ln")

    def symbols_batch(self, words: list[str], max_len: int = 40) -> list[list[str]]:
        """Phoneme symbols (e.g. "AH0", "K") for each word."""
        seqs = [encode_word(w) or [UNK] for w in words]
        if not seqs:
            return []
        L = max(map(len, seqs))
        ids = np.array([s + [PAD] * (L - len(s)) for s in seqs])
        pad = ids == PAD
        mem = self._encode(ids, pad)
        layers = self.cfg["layers"]
        cross = [(self._heads(self._lin(mem, f"dec.{i}.xatt.k")), self._heads(self._lin(mem, f"dec.{i}.xatt.v")))
                 for i in range(layers)]
        cache = [([], []) for _ in range(layers)]
        B = len(seqs)
        token = np.full(B, BOS)
        out = [[] for _ in range(B)]
        done = np.zeros(B, dtype=bool)
        for pos in range(max_len):
            y = self.w["tgt_emb.weight"][token][:, None, :] * np.sqrt(self.d) + self.pe[pos]
            for i in range(layers):
                p = f"dec.{i}"
                h = self._ln(y, f"{p}.ln1")
                q = self._heads(self._lin(h, f"{p}.att.q"))
                cache[i][0].append(self._heads(self._lin(h, f"{p}.att.k")))
                cache[i][1].append(self._heads(self._lin(h, f"{p}.att.v")))
                k, v = np.concatenate(cache[i][0], 2), np.concatenate(cache[i][1], 2)
                y = y + self._lin(self._attend(q, k, v), f"{p}.att.o")
                q = self._heads(self._lin(self._ln(y, f"{p}.ln2"), f"{p}.xatt.q"))
                y = y + self._lin(self._attend(q, *cross[i], pad), f"{p}.xatt.o")
                y = y + self._ffn(self._ln(y, f"{p}.ln3"), p)
            token = self._lin(self._ln(y[:, 0], "dec_ln"), "out").argmax(-1)
            for b in np.nonzero(~done)[0]:
                if token[b] == EOS:
                    done[b] = True
                elif token[b] > UNK:
                    out[b].append(PHONES[token[b]])
            if done.all():
                break
        return out

    def symbols(self, word: str, max_len: int = 40) -> list[str]:
        return self.symbols_batch([word], max_len)[0] if word else []

    @staticmethod
    def to_pron(symbols: list[str]):
        return [(s[:-1], int(s[-1])) if s[-1] in "012" else (s, -1) for s in symbols]

    def __call__(self, word: str):
        return self.to_pron(self.symbols(word))
