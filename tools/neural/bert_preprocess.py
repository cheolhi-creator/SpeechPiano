"""Precompute DistilBERT item embeddings for every LJSpeech utterance.

Writes data/features_bert/<id>.npy: [n_items, 768] float16 (words and punctuation, in
order). Token -> item indices are recomputed at load time with
speechpiano.neural.bert_features.token_items, from the stored tokens and the normalized
words.

python tools/neural/bert_preprocess.py
"""
import json
import time

import numpy as np

from data import FEATURES, ROOT, load_manifest
from speechpiano.neural.bert_features import BertEmbedder, token_items
from speechpiano.neural.symbols import SYMBOLS, make_g2p
from speechpiano.normalize import normalize

from lang import CORPUS, DATA  # noqa: E402
OUT = DATA / "features_bert"


def utterance_words(texts, g2p):
    return {uid: [w for p in normalize(t, known_word=lambda w: w in g2p.lexicon) for w in p.words]
            for uid, t in texts.items()}


def load_texts():
    texts = {}
    with open(CORPUS / "metadata.csv", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("|")
            texts[p[0]] = p[2] or p[1]
    return texts


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", help="cuda only in an agreed GPU slot")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    emb = BertEmbedder(device=args.device)
    g2p = make_g2p(ROOT / "data" / "cmudict" / "cmudict.dict")
    words = utterance_words(load_texts(), g2p)
    ids = [m["id"] for m in load_manifest()["utterances"]]
    jobs = []
    for uid in ids:
        syms = [SYMBOLS[t] for t in np.load(FEATURES / f"{uid}.npz")["tokens"]]
        items, _ = token_items(syms, words[uid])
        jobs.append((uid, items))
    t0 = time.time()
    for i in range(0, len(jobs), 64):
        chunk = jobs[i:i + 64]
        for (uid, _), vec in zip(chunk, emb.embed_items([items for _, items in chunk])):
            np.save(OUT / f"{uid}.npy", vec.astype(np.float16))
        if i % 1280 == 0:
            print(f"{i + len(chunk)}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    (OUT / "info.json").write_text(json.dumps({"model": "distilbert/distilbert-base-uncased", "count": len(jobs)}))
    print(f"wrote {len(jobs)} files to {OUT}")


if __name__ == "__main__":
    main()
