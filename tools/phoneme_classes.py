"""Phoneme errors by sound class (stops, fricatives, nasals, ...) from a phonemes.json
written by tools/phoneme_piano.py: which kinds of sounds a rendering loses.

python tools/phoneme_classes.py samples/piano_eval/phonemes.json [conditions...]
python tools/phoneme_classes.py samples/piano_fit/limits/phonemes.json
A reference phoneme counts as an error when the alignment substitutes or deletes it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_wer import lj_heldout  # noqa: E402
from phoneme_eval import align, expected_phonemes  # noqa: E402

CLASSES = {
    "stops": {"P", "B", "T", "D", "K", "G"},
    "fricatives": {"F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH", "CH", "JH"},
    "nasals": {"M", "N", "NG"},
    "liquids/glides": {"L", "R", "W", "Y"},
}


def sound_class(ph: str) -> str:
    base = ph.rstrip("012")
    for name, members in CLASSES.items():
        if base in members:
            return name
    return "vowels"


def main():
    path = Path(sys.argv[1])
    wanted = set(sys.argv[2:])
    texts = dict(lj_heldout())
    sentences = ROOT / "samples" / "piano_listen" / "sentences.json"
    if sentences.exists():
        texts.update({s["id"]: s["text"] for s in json.loads(sentences.read_text(encoding="utf-8"))})
    rows = json.loads(path.read_text(encoding="utf-8"))["results"]
    stats = {}
    for r in rows:
        if wanted and r["condition"] not in wanted:
            continue
        _, ops = align(expected_phonemes(texts[r["id"]]), r["heard"].split())
        st = stats.setdefault(r["condition"], {})
        for kind, ref, _ in ops:
            if ref is None:
                continue
            c = st.setdefault(sound_class(ref), [0, 0])
            c[1] += 1
            c[0] += kind != "ok"
    names = list(CLASSES) + ["vowels"]
    print(f"{'condition':24s}" + "".join(f"{n:>16s}" for n in names))
    for cond, st in stats.items():
        print(f"{cond:24s}" + "".join(f"{100 * st[n][0] / st[n][1]:11.0f}% ({st[n][1]:3d})" if n in st else f"{'-':>16s}" for n in names))


if __name__ == "__main__":
    main()
