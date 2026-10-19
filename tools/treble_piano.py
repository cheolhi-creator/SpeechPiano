"""Treble softening vs intelligibility: re-render existing fitted note lists with
soften_treble(db) and score them with Whisper (words) and wav2vec2 (phonemes), plus the
share of energy above 4 kHz relative to the original recording.

python tools/treble_piano.py --conds fit-w1000 --dbs 0,6,12,20
Audio goes to samples/piano_fit/treble/<cond>_t<db>/<id>.wav.
Run with HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= PYTHONIOENCODING=utf-8.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_piano import clean, recovered  # noqa: E402
from eval_wer import LJ_WAVS, edit_distance, lj_heldout, words  # noqa: E402
from phoneme_eval import PhonemeRecognizer, align, expected_phonemes  # noqa: E402
from speechpiano.piano import PianoSynth, note_number, read_notes, soften_treble  # noqa: E402
from speechpiano.piano.voice import load_wav  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402

SR = 16000
OUT = ROOT / "samples" / "piano_fit" / "treble"


def high_share(x: np.ndarray, cutoff: float = 4000.0) -> float:
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return float(spec[f >= cutoff].sum() / (spec.sum() + 1e-20))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="fit-w1000")
    ap.add_argument("--dbs", default="0,6,12,20")
    ap.add_argument("--start", default="C6", help="key where the cut begins (0 dB); full cut at C8")
    args = ap.parse_args()
    clips = lj_heldout()
    synth = PianoSynth(SR)
    from faster_whisper import WhisperModel
    asr = WhisperModel("medium.en", device="cpu", compute_type="int8",
                       download_root=str(ROOT / "data" / "whisper"), cpu_threads=4)
    rec = PhonemeRecognizer(threads=4)
    orig_hi = np.mean([high_share(load_wav(LJ_WAVS / f"{cid}.wav", SR)) for cid, _ in clips])
    summary = {}
    for cond in args.conds.split(","):
        for db in [float(d) for d in args.dbs.split(",")]:
            start = note_number(args.start)
            name = f"{cond}_t{db:g}" + ("" if start == 84 else f"_from{args.start}")
            (OUT / name).mkdir(parents=True, exist_ok=True)
            e = n = hits = pe = pn = 0
            hi = []
            for cid, text in clips:
                notes = soften_treble(read_notes(ROOT / "samples" / "piano_eval" / cond / f"{cid}.notes"), db, start)
                y = synth.render(notes, normalize=0.9)
                write_wav(OUT / name / f"{cid}.wav", y, SR)
                segs, _ = asr.transcribe(y, beam_size=5, language="en", condition_on_previous_text=False,
                                         temperature=0.0)
                hyp = clean(" ".join(s.text.strip() for s in segs))
                ref = words(text)
                e, n, hits = e + edit_distance(ref, hyp), n + len(ref), hits + recovered(ref, hyp)
                ph = expected_phonemes(text)
                pe, pn = pe + align(ph, rec(y))[0], pn + len(ph)
                hi.append(high_share(y))
            summary[name] = {"wer": e / n, "recovered": hits / n, "per": pe / pn,
                             "energy_above_4k": float(np.mean(hi)), "original_energy_above_4k": float(orig_hi)}
            s = summary[name]
            print(f"{name:20s} WER {100 * s['wer']:5.1f}%  recovered {100 * s['recovered']:5.1f}%  "
                  f"PER {100 * s['per']:5.1f}%  energy >4 kHz {100 * s['energy_above_4k']:.2f}% "
                  f"(voice {100 * orig_hi:.2f}%)", flush=True)
    path = OUT / "results.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **summary}, indent=1))


if __name__ == "__main__":
    main()
