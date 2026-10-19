"""Train a transformer grapheme-to-phoneme model on CMUdict.

Letters in, ARPAbet phonemes with stress out (encoder-decoder transformer, after
Yolchuyeva et al. 2020, "Transformer based Grapheme-to-Phoneme Conversion").
Words are split train/val/test by a hash of the word, so held-out words are truly
unseen. A test word counts as correct if it matches any of its CMUdict variants.

python tools/g2p/train_g2p.py                 # train, evaluate, export weights
python tools/g2p/train_g2p.py --eval-only     # re-evaluate the saved model

Exports data/g2p/g2p_transformer.npz, which speechpiano/g2p_neural.py runs with numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from speechpiano.g2p_neural import LETTERS, PHONES, PAD, BOS, EOS, encode_word  # noqa: E402

CMUDICT = ROOT / "data" / "cmudict" / "cmudict.dict"
OUT = ROOT / "data" / "g2p"


def load_cmudict():
    """word -> list of pronunciations (lists of ARPAbet symbols with stress)."""
    entries: dict[str, list[list[str]]] = {}
    for line in open(CMUDICT, encoding="latin-1"):
        word, _, pron = line.strip().partition(" ")
        word = word.split("(")[0].lower().replace("'", "")
        pron = pron.split("#")[0].split()
        if not word.isalpha() or not word.isascii() or not pron or len(word) > 30:
            continue
        if all(p in PHONES for p in pron):
            entries.setdefault(word, []).append(pron)
    return entries


def split_of(word: str) -> str:
    h = int(hashlib.md5(word.encode()).hexdigest(), 16) % 100
    return "test" if h < 2 else "val" if h < 4 else "train"


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, mem, mask):  # mask: True = blocked, broadcastable to B,h,Tq,Tk
        B, Tq, _ = x.shape
        split = lambda t: t.view(B, -1, self.h, self.dk).transpose(1, 2)  # noqa: E731
        q, k, v = split(self.q(x)), split(self.k(mem)), split(self.v(mem))
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        att = att.masked_fill(mask, -1e9).softmax(-1)
        return self.o((att @ v).transpose(1, 2).reshape(B, Tq, -1))


class Block(nn.Module):
    def __init__(self, d, heads, ffn, dropout, cross=False):
        super().__init__()
        self.ln1, self.att = nn.LayerNorm(d), Attention(d, heads)
        self.cross = cross
        if cross:
            self.ln2, self.xatt = nn.LayerNorm(d), Attention(d, heads)
        self.ln3, self.ff1, self.ff2 = nn.LayerNorm(d), nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, self_mask, mem=None, mem_mask=None):
        h = self.ln1(x)
        x = x + self.drop(self.att(h, h, self_mask))
        if self.cross:
            x = x + self.drop(self.xatt(self.ln2(x), mem, mem_mask))
        return x + self.drop(self.ff2(F.relu(self.ff1(self.ln3(x)))))


def sinusoid(n, d):
    pos = torch.arange(n).float()[:, None]
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class G2PTransformer(nn.Module):
    def __init__(self, d=256, heads=4, layers=3, ffn=1024, dropout=0.1):
        super().__init__()
        self.config = dict(d=d, heads=heads, layers=layers, ffn=ffn)
        self.src_emb = nn.Embedding(len(LETTERS), d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(len(PHONES), d, padding_idx=PAD)
        self.enc = nn.ModuleList(Block(d, heads, ffn, dropout) for _ in range(layers))
        self.dec = nn.ModuleList(Block(d, heads, ffn, dropout, cross=True) for _ in range(layers))
        self.enc_ln, self.dec_ln = nn.LayerNorm(d), nn.LayerNorm(d)
        self.out = nn.Linear(d, len(PHONES))
        self.register_buffer("pe", sinusoid(64, d), persistent=False)
        self.scale = math.sqrt(d)

    def encode(self, src):
        pad = (src == PAD)[:, None, None, :]
        x = self.src_emb(src) * self.scale + self.pe[: src.shape[1]]
        for blk in self.enc:
            x = blk(x, pad)
        return self.enc_ln(x), pad

    def decode(self, tgt, mem, mem_pad):
        T = tgt.shape[1]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt.device), 1)[None, None]
        mask = causal | (tgt == PAD)[:, None, None, :]
        y = self.tgt_emb(tgt) * self.scale + self.pe[:T]
        for blk in self.dec:
            y = blk(y, mask, mem, mem_pad)
        return self.out(self.dec_ln(y))

    def forward(self, src, tgt_in):
        mem, pad = self.encode(src)
        return self.decode(tgt_in, mem, pad)

    @torch.no_grad()
    def greedy(self, src, max_len=40):
        mem, pad = self.encode(src)
        ys = torch.full((src.shape[0], 1), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, mem, pad)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == EOS
            if done.all():
                break
        return [[PHONES[i] for i in row[1:] if i not in (PAD, EOS)] for row in ys.tolist()]


def batches(pairs, size, shuffle, seed=0):
    idx = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
    chunks = [idx[i:i + size] for i in range(0, len(idx), size)]
    if shuffle:
        random.Random(seed).shuffle(chunks)
    for c in chunks:
        yield [pairs[i] for i in c]


def to_tensors(group, dev):
    src = [encode_word(w) for w, _ in group]
    tgt = [[BOS] + [PHONES.index(p) for p in pron] + [EOS] for _, pron in group]
    pad = lambda seqs: torch.tensor([s + [PAD] * (max(map(len, seqs)) - len(s)) for s in seqs], device=dev)  # noqa: E731
    return pad(src), pad(tgt)


def evaluate(model, words, refs, dev, limit=None):
    """Word accuracy (exact, and ignoring stress) and phoneme error rate (ignoring stress)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from phoneme_eval import align
    words = words[:limit] if limit else words
    model.eval()
    exact = nostress = errs = n = 0
    preds = []
    for i in range(0, len(words), 512):
        chunk = words[i:i + 512]
        src = torch.nn.utils.rnn.pad_sequence([torch.tensor(encode_word(w)) for w in chunk], batch_first=True,
                                              padding_value=PAD).to(dev)
        preds += model.greedy(src)
    strip = lambda p: [s.rstrip("012") for s in p]  # noqa: E731
    for w, hyp in zip(words, preds):
        variants = refs[w]
        exact += any(hyp == v for v in variants)
        nostress += any(strip(hyp) == strip(v) for v in variants)
        e = min(align(strip(v), strip(hyp))[0] for v in variants)
        errs += e
        n += len(min(variants, key=len))
    return {"word_acc": exact / len(words), "word_acc_nostress": nostress / len(words), "per": errs / n}, preds


def export(model, path):
    weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez_compressed(path, config=json.dumps(model.config), **weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from the saved checkpoint")
    ap.add_argument("--lr", type=float, default=1e-3, help="peak learning rate")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    entries = load_cmudict()
    by_split = {"train": [], "val": [], "test": []}
    for w in sorted(entries):
        by_split[split_of(w)].append(w)
    # Train on every variant of a training word; evaluate words against all their variants.
    train_pairs = [(w, p) for w in by_split["train"] for p in entries[w]]
    print({k: len(v) for k, v in by_split.items()}, f"train pairs {len(train_pairs)}", flush=True)
    (OUT / "split.json").write_text(json.dumps({k: v for k, v in by_split.items() if k != "train"}))

    model = G2PTransformer().to(dev)
    ckpt = OUT / "g2p_transformer.pt"
    if args.resume:
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"])
        print("resumed weights from", ckpt, flush=True)
    if not args.eval_only:
        print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1.0, betas=(0.9, 0.98), weight_decay=0.01)
        warm = 500 if args.resume else 2000
        if args.resume:  # short warmup, then cosine decay to zero over the run
            lr_at = lambda s: args.lr * min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))  # noqa: E731
        else:
            lr_at = lambda s: args.lr * min((s + 1) / warm, math.sqrt(warm / (s + 1)))  # noqa: E731
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
        step, best, t0 = 0, -1.0, time.time()
        while step < args.steps:
            model.train()
            for group in batches(train_pairs, args.batch, shuffle=True, seed=step):
                src, tgt = to_tensors(group, dev)
                logits = model(src, tgt[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1),
                                       ignore_index=PAD, label_smoothing=0.1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                if step % 500 == 0:
                    print(f"step {step} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
                if step % 2000 == 0 or step == args.steps:
                    m, _ = evaluate(model, by_split["val"], entries, dev)
                    print(f"VAL step {step}: word acc {100 * m['word_acc']:.1f}% "
                          f"(no stress {100 * m['word_acc_nostress']:.1f}%), PER {100 * m['per']:.2f}%", flush=True)
                    if m["word_acc"] > best:
                        best = m["word_acc"]
                        torch.save({"model": model.state_dict(), "config": model.config, "step": step}, ckpt)
                    model.train()
                if step >= args.steps:
                    break

    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    m, preds = evaluate(model, by_split["test"], entries, dev)
    print(f"TEST ({len(by_split['test'])} unseen words, best val checkpoint from step {ck['step']}): "
          f"word acc {100 * m['word_acc']:.1f}% (no stress {100 * m['word_acc_nostress']:.1f}%), "
          f"PER {100 * m['per']:.2f}%", flush=True)
    examples = [(w, " ".join(p), " ".join(entries[w][0])) for w, p in zip(by_split["test"], preds)
                if all(p != v for v in entries[w])][:12]
    for w, p, r in examples:
        print(f"   wrong: {w:16s} model {p:28s} cmudict {r}")
    export(model, OUT / "g2p_transformer.npz")
    (OUT / "test_metrics.json").write_text(json.dumps(m))
    print(f"exported {OUT / 'g2p_transformer.npz'}")


if __name__ == "__main__":
    main()
