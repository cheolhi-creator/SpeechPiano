"""Playability test: fit a few clips with real-action constraints and/or phase-robust
fitting, render each note list on the fitted instrument (seed 1) AND on an instrument the
fit never saw (seed 99: different partial phases, detuning, hammer noise; a stand-in for a
real piano whose fine detail differs from the model), and score both with Whisper (words)
and wav2vec2 (phonemes), plus the action report.

python tools/playable_test.py --config final            # existing fit-cons2000-k48 notes
python tools/playable_test.py --config act --release-gap 0.03 --min-interval 0.065 --min-velocity 15
python tools/playable_test.py --config act-robust ... --phase-seeds 1,2,3
Results append to samples/piano_fit/playable/results.jsonl.
Run with HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= PYTHONIOENCODING=utf-8.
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
from speechpiano.piano import PianoSynth, action_report, read_notes, write_notes  # noqa: E402
from speechpiano.piano.voice import load_wav  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402

OUT = ROOT / "samples" / "piano_fit" / "playable"
CLIPS = ["LJ002-0019", "LJ006-0215", "LJ003-0090", "LJ008-0277"]
SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--clips", type=int, default=4)
    ap.add_argument("--budget", type=float, default=2000.0)
    ap.add_argument("--min-interval", type=float, default=0.0)
    ap.add_argument("--release-gap", type=float, default=None)
    ap.add_argument("--min-velocity", type=float, default=1.0)
    ap.add_argument("--phase-seeds", default="")
    ap.add_argument("--render-seeds", default="1,99")
    ap.add_argument("--incoherent", action="store_true", help="fit the expected (phase-free) power")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    from faster_whisper import WhisperModel
    from phoneme_eval import PhonemeRecognizer, align, expected_phonemes
    asr = WhisperModel("medium.en", device="cpu", compute_type="int8",
                       download_root=str(ROOT / "data" / "whisper"), cpu_threads=4)
    rec = PhonemeRecognizer(threads=4)
    texts = dict(lj_heldout())
    synths = {int(s): PianoSynth(SR, seed=int(s)) for s in args.render_seeds.split(",")}
    OUT.mkdir(parents=True, exist_ok=True)

    fitter = None
    if args.config != "final":
        from speechpiano.piano.fit import PianoFitter
        fitter = PianoFitter(notes_per_second=args.budget, min_interval=args.min_interval,
                             max_strikes_per_frame=None, release_gap=args.release_gap,
                             min_velocity=args.min_velocity,
                             phase_seeds=tuple(int(s) for s in args.phase_seeds.split(",") if s),
                             loss_views=("envelope", "env_delta", "harmonics", "shape", "closure", "onset"),
                             keys=(48, 108), incoherent=args.incoherent, threads=args.threads)
    for cid in CLIPS[: args.clips]:
        t0 = time.time()
        if fitter is None:
            notes = read_notes(ROOT / "samples" / "piano_eval" / "fit-cons2000-k48" / f"{cid}.notes")
        else:
            notes = fitter.fit(load_wav(LJ_WAVS / f"{cid}.wav", SR)).notes
            write_notes(OUT / f"{cid}_{args.config}.notes", notes)
        fit_s = time.time() - t0
        report = action_report(notes)
        for seed, synth in synths.items():
            y = synth.render(notes, normalize=0.9)
            write_wav(OUT / f"{cid}_{args.config}_seed{seed}.wav", y, SR)
            segs, _ = asr.transcribe(y, beam_size=5, language="en", condition_on_previous_text=False, temperature=0.0)
            hyp = " ".join(s.text.strip() for s in segs)
            ref = words(texts[cid])
            ph = expected_phonemes(texts[cid])
            per_err = align(ph, rec(y))[0]
            row = {"config": args.config, "id": cid, "seed": seed, "recovered": recovered(ref, clean(hyp)),
                   "word_errors": edit_distance(ref, clean(hyp)), "words": len(ref), "per_errors": per_err,
                   "phonemes": len(ph), "hyp": hyp, "fit_seconds": fit_s, "action": report, "args": vars(args)}
            with open(OUT / "results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{args.config:12s} {cid} seed {seed:3d}  words {row['recovered']:2d}/{len(ref)}  "
                  f"PER {100 * per_err / len(ph):5.1f}%  restrike med {report['restrike_ms_median']}ms "
                  f"held {100 * report['restrike_held']:.0f}%  vmin {report['velocity_min']:.0f}  | {hyp[:60]}", flush=True)


if __name__ == "__main__":
    main()
