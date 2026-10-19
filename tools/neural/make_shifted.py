"""Formant-preserving pitch-shifted copies of LJSpeech for high-pitch training.

The original recordings rarely go above 350 Hz, so the acoustic model never learned
what high-pitched mels look like. WORLD (pyworld) splits each clip into F0, spectral
envelope and aperiodicity. Resynthesizing with only F0 raised keeps the vowel and
consonant character (formants) unchanged. Timing is unchanged too, so the original
durations (data/features/<id>_dur.npy) still apply.

python tools/neural/make_shifted.py                         # training set
python tools/neural/make_shifted.py --split val --limit 12 --shifts 0,6,12 --out samples/shift_check

Output (shared with the NSF vocoder session):
  <out>/<id>_s<st>.npz      tokens, mel (float16), f0 = original YIN track x 2^(st/12)
                             (same keys as data/features)
  <out>/wavs/<id>_s<st>.wav  22.05 kHz audio
  <out>/manifest.json        [{id, shift, frames}]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import FEATURES, ROOT, load_manifest, split  # noqa: E402

WAVS = ROOT / "data" / "ljspeech" / "LJSpeech-1.1" / "wavs"
SR = 22050
FRAME_PERIOD = 5.0  # ms, WORLD analysis


def _init():
    import torch
    torch.set_num_threads(1)


def shift_clip(job):
    import pyworld as pw
    import torch
    from preprocess import read_wav
    from speechpiano.neural.audio import mel_spectrogram
    from speechpiano.wav import write_wav

    utt_id, shifts, out = job
    out = Path(out)
    x = read_wav(WAVS / f"{utt_id}.wav").astype(np.float64)
    orig = np.load(FEATURES / f"{utt_id}.npz")
    tokens, orig_f0 = orig["tokens"], orig["f0"]
    f0, t = pw.dio(x, SR, f0_floor=60.0, f0_ceil=700.0, frame_period=FRAME_PERIOD)
    f0 = pw.stonemask(x, f0, t, SR)
    sp = pw.cheaptrick(x, f0, t, SR)
    ap = pw.d4c(x, f0, t, SR)
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    rows = []
    for st in shifts:
        y = pw.synthesize(f0 * 2 ** (st / 12), sp, ap, SR, FRAME_PERIOD)
        y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]  # keep the frame count identical
        y *= rms / (np.sqrt(np.mean(y ** 2)) + 1e-9)
        y = np.clip(y, -0.99, 0.99).astype(np.float32)
        mel = mel_spectrogram(torch.from_numpy(y)).numpy()
        # The shift is known exactly, so scale the original track rather than re-tracking:
        # YIN makes octave errors on WORLD-resynthesized audio (peaks of ~960 Hz where the
        # recording peaks at 630).
        f0_y = (orig_f0 * 2 ** (st / 12))[: mel.shape[1]]
        name = f"{utt_id}_s{st}"
        write_wav(out / "wavs" / f"{name}.wav", y, SR)
        np.savez(out / f"{name}.npz", tokens=tokens, mel=mel.astype(np.float16), f0=f0_y.astype(np.float32))
        rows.append({"id": utt_id, "shift": st, "frames": int(mel.shape[1])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--limit", type=int, default=3000, help="number of source clips")
    ap.add_argument("--shifts", default="3,6,9,12", help="semitones, comma-separated")
    ap.add_argument("--out", default=str(ROOT / "data" / "features_shifted"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    shifts = [int(s) for s in args.shifts.split(",")]
    out = Path(args.out)
    (out / "wavs").mkdir(parents=True, exist_ok=True)

    ids = [m["id"] for m in load_manifest()["utterances"]]
    train, val = split([{"id": i} for i in ids])
    pool_ids = [u["id"] for u in (train if args.split == "train" else val)]
    step = max(1, len(pool_ids) // args.limit)
    chosen = pool_ids[::step][: args.limit]  # spread over the whole corpus
    jobs = [(i, shifts, str(out)) for i in chosen]

    rows, t0 = [], time.time()
    with Pool(args.workers, initializer=_init) as pool:
        for n, r in enumerate(pool.imap_unordered(shift_clip, jobs, chunksize=4), 1):
            rows += r
            if n % 100 == 0 or n == len(jobs):
                rate = n / (time.time() - t0)
                print(f"{n}/{len(jobs)} clips  ({rate:.2f} clips/s, ~{(len(jobs) - n) / rate / 60:.0f} min left)",
                      flush=True)
    rows.sort(key=lambda r: (r["id"], r["shift"]))
    (out / "manifest.json").write_text(json.dumps({"shifts": shifts, "split": args.split, "items": rows}))
    print(f"wrote {len(rows)} items to {out}")


if __name__ == "__main__":
    main()
