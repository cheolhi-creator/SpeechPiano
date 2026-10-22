"""Precompute KLUE-BERT word embeddings for every KSS utterance (the Korean counterpart
of bert_preprocess.py).

KLUE-BERT (klue/bert-base, CC BY-SA 4.0) is a Korean BERT. Items are the eojeol
(space-separated words) the Korean front end produced and the punctuation marks, as in
the English pipeline; each item's vector is the mean of its sub-word pieces.

Writes data/ko/features_bert/<id>.npy: [n_items, 768] float16.

SP_LANG=ko python tools/neural/bert_preprocess_ko.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("SP_LANG", "ko")

KLUE = ROOT / "data" / "bert" / "klue-bert-base"
OUT = ROOT / "data" / "ko" / "features_bert"  # where train_prosody_bert.py looks for SP_LANG=ko


def korean_words() -> dict[str, list[str]]:
    """Utterance id -> the normalized eojeol the Korean front end reads, in order."""
    from ko_sentences import kss_id, load_kss_transcript
    from speechpiano.ko import KoreanG2P, text_to_phrases
    g2p = KoreanG2P()
    return {kss_id(p): [w for words, _ in text_to_phrases(t, g2p) for w, _ in words]
            for p, t in load_kss_transcript()}


def main():
    from data import FEATURES, load_manifest
    from lang import LANG, SYMBOLS
    from speechpiano.neural.bert_features import BertEmbedder, token_items
    import torch
    if LANG != "ko":
        sys.exit("run with SP_LANG=ko")
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    device = os.environ.get("BERT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    emb = BertEmbedder(KLUE, device=device)
    words = korean_words()
    jobs = []
    for m in load_manifest()["utterances"]:
        syms = [SYMBOLS[t] for t in np.load(FEATURES / f"{m['id']}.npz")["tokens"]]
        items, _ = token_items(syms, words[m["id"]])
        jobs.append((m["id"], items))
    t0 = time.time()
    for i in range(0, len(jobs), 64):
        chunk = jobs[i:i + 64]
        for (uid, _), vec in zip(chunk, emb.embed_items([items for _, items in chunk])):
            np.save(out / f"{uid}.npy", vec.astype(np.float16))
        if i % 1280 == 0:
            print(f"{i + len(chunk)}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    (out / "info.json").write_text(json.dumps({"model": "klue/bert-base", "count": len(jobs)}))
    print(f"wrote {len(jobs)} files to {out}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tools" / "neural"))
    main()
