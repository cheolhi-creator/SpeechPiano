"""Pitch information in the piano renderings: does the speaker's intonation survive?

YIN (speechpiano.neural.audio.yin_f0) tracks F0 on the original recording and on each
condition's rendering. On frames where the original is voiced:
  periodic   share where the rendering is also periodic (YIN finds an F0)
  within1st  share where the rendering's F0 is within 1 semitone of the voice's
  octave-ok  same, ignoring octave errors (pitch class within 1 semitone)
  corr       correlation of the two semitone contours where both are voiced
  range      the rendering's F0 spread (semitones, 10th-90th percentile) vs the voice's;
             a flat, "single-pitch" rendering has a small range

python tools/pitch_piano.py [conditions...]     # default: originals + fit + baseline r40
python tools/pitch_piano.py --limits            # every config of the limits sweep
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_wer import LJ_WAVS, lj_heldout  # noqa: E402
from speechpiano.neural.audio import yin_f0  # noqa: E402
from speechpiano.piano.voice import load_wav  # noqa: E402

EVAL = ROOT / "samples" / "piano_eval"
LIMITS = ROOT / "samples" / "piano_fit" / "limits"


def semitones(f0):
    return 12 * np.log2(np.maximum(f0, 1e-9) / 100.0)


def compare(ref_f0, f0) -> dict:
    n = min(len(ref_f0), len(f0))
    ref_f0, f0 = ref_f0[:n], f0[:n]
    v = ref_f0 > 0
    both = v & (f0 > 0)
    d = semitones(f0) - semitones(ref_f0)
    pc = np.abs((d + 6) % 12 - 6)
    out = {"voiced": int(v.sum()), "periodic": int(both.sum()),
           "within1st": int((both & (np.abs(d) <= 1)).sum()), "octave_ok": int((both & (pc <= 1)).sum())}
    out["ref_st"], out["st"] = semitones(ref_f0[both]).tolist(), semitones(f0[both]).tolist()
    out["ref_all_st"], out["all_st"] = semitones(ref_f0[v]).tolist(), semitones(f0[f0 > 0]).tolist()
    return out


def main():
    limits = "--limits" in sys.argv
    if limits:
        files = {}
        for wav in sorted(LIMITS.glob("*.wav")):
            cid, config = wav.stem.split("_", 1)
            files.setdefault(config, {})[cid] = wav
        conds = list(files)
    else:
        conds = sys.argv[1:] or ["original", "voc-slot-r20", "piano-r40", "fit-w1000", "fit-env1000"]
        ids = [cid for cid, _ in lj_heldout()]
        files = {c: {cid: LJ_WAVS / f"{cid}.wav" if c == "original" else EVAL / c / f"{cid}.wav" for cid in ids}
                 for c in conds}
    ref = {}
    summary = {}
    for cond in conds:
        rows = []
        for cid, path in files[cond].items():
            if cid not in ref:
                ref[cid] = yin_f0(load_wav(LJ_WAVS / f"{cid}.wav"))
            rows.append(compare(ref[cid], yin_f0(load_wav(path))))
        V = sum(r["voiced"] for r in rows)
        a, b = np.concatenate([r["ref_st"] for r in rows]), np.concatenate([r["st"] for r in rows])
        # per-clip contour correlation, averaged (avoids speaker-mean effects across clips)
        corrs = [np.corrcoef(r["ref_st"], r["st"])[0, 1] for r in rows if len(r["st"]) > 10]
        spread = lambda x: float(np.subtract(*np.percentile(x, [90, 10]))) if len(x) else 0.0  # noqa: E731
        summary[cond] = {
            "periodic": sum(r["periodic"] for r in rows) / V,
            "within1st": sum(r["within1st"] for r in rows) / V,
            "octave_ok": sum(r["octave_ok"] for r in rows) / V,
            "corr": float(np.nanmean(corrs)) if corrs else float("nan"),
            "range_st": float(np.mean([spread(r["all_st"]) for r in rows])),
            "ref_range_st": float(np.mean([spread(r["ref_all_st"]) for r in rows])),
        }
        s = summary[cond]
        print(f"{cond:14s} periodic {100 * s['periodic']:5.1f}%  within 1 st {100 * s['within1st']:5.1f}%  "
              f"octave-ok {100 * s['octave_ok']:5.1f}%  contour corr {s['corr']:5.2f}  "
              f"F0 range {s['range_st']:4.1f} st (voice {s['ref_range_st']:.1f})", flush=True)
    ((LIMITS if limits else EVAL) / "pitch.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
