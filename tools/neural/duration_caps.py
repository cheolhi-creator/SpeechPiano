"""Regenerate speechpiano/neural/duration_caps.json from the aligned training data.

Each token's cap is the 95th percentile of its aligned duration (frames) over the
LJSpeech training clips. NeuralTTS.plan clamps learned durations to these caps.
Pauses, punctuation and utterance boundaries are never capped.

python tools/neural/duration_caps.py
"""
import collections
import json

import numpy as np

from data import FEATURES, ROOT, load_manifest
from speechpiano.neural.symbols import SYMBOLS

UNCAPPED = {"^", "$", ",", ".", "?", "!", ";", ":", "sp", "<pad>"}


def main():
    durs = collections.defaultdict(list)
    for m in load_manifest()["utterances"]:
        tokens = np.load(FEATURES / f"{m['id']}.npz")["tokens"]
        for t, n in zip(tokens, np.load(FEATURES / f"{m['id']}_dur.npy")):
            durs[SYMBOLS[t]].append(int(n))
    caps = {s: int(np.percentile(v, 95)) for s, v in sorted(durs.items()) if len(v) >= 50 and s not in UNCAPPED}
    out = ROOT / "speechpiano" / "neural" / "duration_caps.json"
    out.write_text(json.dumps({"note": "Per-token 95th-percentile duration in frames (11.6 ms) from LJSpeech "
                                       "alignments; tools/neural/duration_caps.py regenerates it.",
                               "caps": caps}, indent=0), encoding="utf-8")
    print(f"wrote {len(caps)} caps to {out}")


if __name__ == "__main__":
    main()
