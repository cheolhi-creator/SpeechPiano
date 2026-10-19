"""Sanity statistics for extracted durations: per-class means and stress ratio."""
import collections

import numpy as np

from data import FEATURES, load_manifest
from speechpiano.neural.audio import FRAME_MS
from speechpiano.neural.symbols import SYMBOLS
from speechpiano.phonemes import PHONES


def main():
    acc = collections.defaultdict(list)
    for m in load_manifest()["utterances"][::5]:
        tokens = np.load(FEATURES / f"{m['id']}.npz")["tokens"]
        durs = np.load(FEATURES / f"{m['id']}_dur.npy")
        for t, n in zip(tokens, durs):
            sym = SYMBOLS[t]
            base = sym.rstrip("012")
            if base in PHONES and PHONES[base].is_vowel:
                cls = {"1": "vowel-stressed", "0": "vowel-unstressed", "2": "vowel-secondary"}[sym[-1]]
            elif base in PHONES:
                cls = PHONES[base].kind
            else:
                cls = sym
            acc[cls].append(n * FRAME_MS)
    for k, v in sorted(acc.items(), key=lambda kv: -len(kv[1])):
        print(f"{k:18s} n={len(v):6d} mean {np.mean(v):5.0f} ms")
    ratio = np.mean(acc["vowel-stressed"]) / np.mean(acc["vowel-unstressed"])
    print(f"stressed/unstressed vowel duration ratio: {ratio:.2f} (natural speech ~1.4-1.8)")


if __name__ == "__main__":
    main()
