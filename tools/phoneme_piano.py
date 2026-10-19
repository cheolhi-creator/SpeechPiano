"""Second judge for the speaking piano: wav2vec2 phoneme error rate (PER).

Wraps tools/phoneme_eval.py (shared with the TTS evaluations; don't edit its mapping here).
wav2vec2 recognizes phonemes from the raw waveform with no language model, so it can't
guess words from context and doesn't share Whisper's mel front end.

python tools/phoneme_piano.py eval      # every condition in samples/piano_eval/ + originals
python tools/phoneme_piano.py limits    # every clip of the limits sweep (samples/piano_fit/limits/)

Writes samples/piano_eval/phonemes.json or adds "per" to samples/piano_fit/limits/phonemes.json.
Run with HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= PYTHONIOENCODING=utf-8.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_wer import LJ_WAVS, lj_heldout  # noqa: E402
from phoneme_eval import PhonemeRecognizer, align, expected_phonemes  # noqa: E402
from speechpiano.piano.voice import load_wav  # noqa: E402

EVAL = ROOT / "samples" / "piano_eval"
LIMITS = ROOT / "samples" / "piano_fit" / "limits"


def score(rec, items, cache_path: Path) -> list[dict]:
    """items: (condition, clip id, wav path). Cached by (condition, id, file mtime)."""
    cache = {}
    if cache_path.exists():
        for r in json.loads(cache_path.read_text(encoding="utf-8"))["results"]:
            cache[(r["condition"], r["id"], r["mtime"])] = r
    texts = dict(lj_heldout())
    rows = []
    for cond, cid, path in items:
        mtime = path.stat().st_mtime
        if (cond, cid, mtime) in cache:
            rows.append(cache[(cond, cid, mtime)])
            continue
        ref = expected_phonemes(texts[cid])
        heard = rec(load_wav(path, 16000))
        errors, _ = align(ref, heard)
        rows.append({"condition": cond, "id": cid, "mtime": mtime, "errors": errors,
                     "phonemes": len(ref), "heard": " ".join(heard)})
    return rows


def summarize(rows) -> dict:
    out = {}
    for r in rows:
        s = out.setdefault(r["condition"], {"errors": 0, "phonemes": 0, "clips": 0})
        s["errors"] += r["errors"]
        s["phonemes"] += r["phonemes"]
        s["clips"] += 1
    for s in out.values():
        s["per"] = s["errors"] / s["phonemes"]
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "eval"
    t0 = time.time()
    rec = PhonemeRecognizer(threads=6)
    if which == "eval":
        ids = [cid for cid, _ in lj_heldout()]
        items = [("original", cid, LJ_WAVS / f"{cid}.wav") for cid in ids]
        for d in sorted(p for p in EVAL.iterdir() if p.is_dir()):
            items += [(d.name, cid, d / f"{cid}.wav") for cid in ids if (d / f"{cid}.wav").exists()]
        cache_path = EVAL / "phonemes.json"
    else:
        items = []
        for wav in sorted(LIMITS.glob("*.wav")):
            cid, config = wav.stem.split("_", 1)
            items.append((config, cid, wav))
        cache_path = LIMITS / "phonemes.json"
    rows = score(rec, items, cache_path)
    summary = summarize(rows)
    cache_path.write_text(json.dumps({"summary": summary, "results": rows}, indent=1), encoding="utf-8")
    for cond, s in summary.items():
        print(f"{cond:22s} PER {100 * s['per']:5.1f}%  ({s['clips']} clips)")
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
