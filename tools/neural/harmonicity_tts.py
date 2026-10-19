"""Harmonic clarity of TTS renders (the high-pitch "hiss" measure).

For each eval_wer.py output folder, rebuilds every sentence's plan with the same
acoustic checkpoint and pitch shift (plans are deterministic), so the exact target F0
is known, then averages tools/neural/eval_vocoder.py's harmonicity over frames the
rendered audio itself shows as voiced.

python tools/neural/harmonicity_tts.py --checkpoint CK --pitch-shift 8 samples/wer/<folder> [...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT  # noqa: E402
from eval_vocoder import harmonicity  # noqa: E402
from preprocess import read_wav  # noqa: E402
from speechpiano.neural import NeuralTTS  # noqa: E402
from speechpiano.neural.audio import yin_f0  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pitch-shift", type=float, default=0.0)
    ap.add_argument("--sets", default="sus,lj")
    args = ap.parse_args()
    tts = NeuralTTS(checkpoint=args.checkpoint, vocoder="hifigan", device="cpu")  # plans only
    for folder in map(Path, args.folders):
        data = json.loads((folder / "results.json").read_text())
        counters, h04, h14 = {}, [], []
        for r in data["results"]:
            k = counters.get(r["set"], 0)
            counters[r["set"]] = k + 1
            if r["set"] not in args.sets.split(","):
                continue
            text = r["ref"] if r["ref"].rstrip()[-1:] in ".?!" else r["ref"] + "."
            plan = tts.plan(text, pitch_shift=args.pitch_shift)
            audio = read_wav(folder / f"{r['set']}_{k:02d}.wav")
            voiced = yin_f0(audio, fmax=1100.0) > 0
            n = min(len(voiced), len(plan.f0_hz))
            f0 = np.where(voiced[:n], plan.f0_hz[:n], 0.0)
            h04.append(harmonicity(audio, f0, 0, 4000))
            h14.append(harmonicity(audio, f0, 1000, 4000))
        print(f"{folder.name:24s} harmonicity 0-4 kHz {np.nanmean(h04):5.1f} dB   1-4 kHz {np.nanmean(h14):5.1f} dB",
              flush=True)


if __name__ == "__main__":
    main()
