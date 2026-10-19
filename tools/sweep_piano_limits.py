"""Sweep playability limits of the time-aware fit: minimum same-key re-strike interval and
maximum strikes per 10 ms frame, scored by Whisper on a few held-out LJSpeech clips.

python tools/sweep_piano_limits.py --intervals 0,0.02,0.03,0.05 --caps 0,16,8 [--clips 2]
Results append to samples/piano_fit/limits/results.jsonl (one line per config x clip; rerun
configs are skipped), audio and note lists go next to it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_piano import clean, recovered  # noqa: E402
from eval_wer import LJ_WAVS, edit_distance, lj_heldout, words  # noqa: E402
from speechpiano.piano import write_notes  # noqa: E402
from speechpiano.piano.fit import SAMPLE_RATE, PianoFitter  # noqa: E402
from speechpiano.piano.voice import load_wav  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402

OUT = ROOT / "samples" / "piano_fit" / "limits"
DEFAULT_CLIPS = ["LJ002-0019", "LJ006-0215", "LJ003-0090", "LJ008-0277"]


def playability(notes) -> dict:
    """Re-strike gaps per key and strikes per 10 ms onset frame."""
    by_key, frames = {}, {}
    for n in notes:
        by_key.setdefault(n.key, []).append(n.start)
        f = round(n.start * 100)
        frames[f] = frames.get(f, 0) + 1
    gaps = np.concatenate([np.diff(sorted(t)) for t in by_key.values() if len(t) > 1] or [np.zeros(0)])
    per = np.array(list(frames.values()) or [0])
    return {"gap_min_ms": float(gaps.min() * 1000) if len(gaps) else None,
            "gap_median_ms": float(np.median(gaps) * 1000) if len(gaps) else None,
            "strikes_per_frame_max": int(per.max()), "strikes_per_frame_median": float(np.median(per))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intervals", default="0,0.02,0.03,0.05", help="min same-key re-strike interval (s)")
    ap.add_argument("--caps", default="0,16,8", help="max strikes per 10 ms frame (0 = no cap)")
    ap.add_argument("--budget", type=float, default=2000.0, help="note budget per second")
    ap.add_argument("--clips", type=int, default=2)
    ap.add_argument("--holds", default="0.03,0.1,0.3")
    ap.add_argument("--tag", default="", help="suffix for config names (variants of the fitter)")
    ap.add_argument("--refractory", type=float, default=0.0, help="refractory penalty weight in the fit")
    ap.add_argument("--views", default="envelope,env_delta", help="loss views (see fit.MultiResLoss)")
    ap.add_argument("--low-key", type=int, default=21, help="lowest key used (MIDI; 48 = C3)")
    ap.add_argument("--sieve", action="store_true", help="harmonic sieve on voiced frames")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "results.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["config"], r["id"]))
    texts = dict((cid, t) for cid, t in lj_heldout())
    clips = DEFAULT_CLIPS[: args.clips]
    holds = tuple(float(h) for h in args.holds.split(","))

    from faster_whisper import WhisperModel
    asr = WhisperModel("medium.en", device="cpu", compute_type="int8",
                       download_root=str(ROOT / "data" / "whisper"), cpu_threads=4)

    for interval in [float(v) for v in args.intervals.split(",")]:
        for cap in [int(v) for v in args.caps.split(",")]:
            config = f"i{round(interval * 1000)}-c{cap or 'inf'}-b{args.budget:g}{args.tag}"
            fitter = PianoFitter(notes_per_second=args.budget, min_interval=interval,
                                 max_strikes_per_frame=cap or None, holds=holds,
                                 loss_views=tuple(args.views.split(",")), refractory_weight=args.refractory, keys=(args.low_key, 108), harmonic_sieve=args.sieve,
                                 threads=args.threads)
            for cid in clips:
                if (config, cid) in done:
                    continue
                x = load_wav(LJ_WAVS / f"{cid}.wav", SAMPLE_RATE)
                r = fitter.fit(x)
                y = fitter.synth.render(r.notes, normalize=0.9)
                write_wav(OUT / f"{cid}_{config}.wav", y, SAMPLE_RATE)
                write_notes(OUT / f"{cid}_{config}.notes", r.notes)
                t1 = time.time()
                segs, _ = asr.transcribe(y.astype(np.float32), beam_size=5, language="en",
                                         condition_on_previous_text=False, temperature=0.0)
                hyp = " ".join(s.text.strip() for s in segs)
                ref, hw = words(texts[cid]), clean(hyp)
                row = {"config": config, "id": cid, "interval": interval, "cap": cap, "budget": args.budget,
                       "tag": args.tag, "refractory": args.refractory, "views": args.views, "low_key": args.low_key, "sieve": args.sieve, "holds": list(holds), "notes_per_second": len(r.notes) / (len(x) / SAMPLE_RATE),
                       "recovered": recovered(ref, hw), "errors": edit_distance(ref, hw), "words": len(ref),
                       "losses": r.losses, "hyp": hyp, "fit_seconds": r.seconds,
                       "asr_seconds": time.time() - t1, **playability(r.notes)}
                with open(log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"{config:22s} {cid} {row['notes_per_second']:5.0f} n/s  rec {row['recovered']:2d}/{len(ref)}  "
                      f"env {r.losses['envelope']:.3f} d {r.losses['env_delta']:.3f}  | {hyp[:70]}", flush=True)


if __name__ == "__main__":
    main()
