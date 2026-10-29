"""Mix sung parts and the score's piano into one stereo file.

python tools/mix_choir.py song.nwc --part S=soprano.wav --part A=alto.wav \
    --part T=tenor.wav --part B=bass.wav --piano RH,LH -o choir.wav

Each part is a whole-song render from tools/nwc_to_ustx.py (--bars from the first bar, so
it starts at the song's start). Parts are set to equal loudness (RMS over their sounding
parts) and spread across the stereo field in the order given (first part left, last
right, ±--width); the piano (the staves in --piano, chords included, on the project's
piano synth, timed by the song's tempo map) sits in the centre, --piano-db under the
choir. The result is normalized to a 0.9 peak.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speechpiano.nwc import read_nwc  # noqa: E402
from speechpiano.piano import Note, PianoSynth  # noqa: E402


def rms(x: np.ndarray) -> float:
    x = x[np.abs(x) > 1e-3]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 1.0


def pan(mono: np.ndarray, position: float) -> np.ndarray:
    """Constant-power pan; position -1 (left) .. 1 (right)."""
    angle = (position + 1) * np.pi / 4
    return np.stack([mono * np.cos(angle), mono * np.sin(angle)], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nwc")
    ap.add_argument("--part", action="append", required=True, help="NAME=voice.wav, left to right")
    ap.add_argument("--piano", default="RH,LH", help="staves for the piano ('' for none)")
    ap.add_argument("--piano-db", type=float, default=-6, help="piano level relative to the choir (RMS)")
    ap.add_argument("--width", type=float, default=0.5, help="how far the outer parts are panned (0..1)")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()

    parts, sr = [], None
    for spec in args.part:
        name, path = spec.split("=", 1)
        x, rate = sf.read(path, dtype="float32")
        if sr is None:
            sr = rate
        if rate != sr:
            raise SystemExit(f"{path}: {rate} Hz, expected {sr}")
        parts.append((name, x.mean(axis=1) if x.ndim > 1 else x))
    target = np.mean([rms(x) for _, x in parts])
    n = max(len(x) for _, x in parts)
    choir = np.zeros((n, 2), dtype=np.float32)
    for i, (name, x) in enumerate(parts):
        position = 0.0 if len(parts) == 1 else args.width * (2 * i / (len(parts) - 1) - 1)
        choir[:len(x)] += pan(x * (target / rms(x)), position)
        print(f"{name}: pan {position:+.2f}")

    mix = choir
    staves = [s for s in args.piano.split(",") if s]
    if staves:
        song = read_nwc(args.nwc)
        notes = [Note(song.seconds(b), song.seconds(b + d) - song.seconds(b), key, 50)
                 for name in staves for b, d, key in song.staff(name).pitches]
        piano = PianoSynth(sr).render(notes, normalize=None)
        piano *= rms(choir.mean(axis=1)) / rms(piano) * 10 ** (args.piano_db / 20)
        mix = np.zeros((max(n, len(piano)), 2), dtype=np.float32)
        mix[:n] += choir
        mix[:len(piano)] += pan(piano, 0.0) * np.sqrt(2)   # centre at the piano's own level
        print(f"piano: {len(notes)} notes from {', '.join(staves)}, {args.piano_db:+g} dB")
    mix *= 0.9 / max(float(np.abs(mix).max()), 1e-9)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, mix, sr, subtype="PCM_16")
    print(f"-> {args.out} ({len(mix) / sr:.1f} s)")


if __name__ == "__main__":
    main()
