"""Render a note list to WAV.

    python -m speechpiano.piano song.notes -o song.wav [--sample-rate 44100] [--midi song.mid]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from ..wav import write_wav
from .score import read_notes, write_midi
from .synth import PianoSynth


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m speechpiano.piano", description=__doc__.split("\n")[1])
    ap.add_argument("notes", help="note list: 'start duration note velocity' per line")
    ap.add_argument("-o", "--output", help="output WAV (default: same name, .wav)")
    ap.add_argument("--sample-rate", type=int, default=44100)
    ap.add_argument("--midi", help="also export a Standard MIDI File")
    ap.add_argument("--peak", type=float, default=0.9, help="normalize to this peak (0 = keep level)")
    args = ap.parse_args(argv)

    notes = read_notes(args.notes)
    t0 = time.time()
    audio = PianoSynth(args.sample_rate).render(notes, normalize=args.peak or None)
    out = Path(args.output or Path(args.notes).with_suffix(".wav"))
    write_wav(out, audio, args.sample_rate)
    print(f"{len(notes)} notes -> {out} ({len(audio) / args.sample_rate:.2f} s audio, {time.time() - t0:.1f} s)")
    if args.midi:
        write_midi(args.midi, notes)
        print(f"MIDI -> {args.midi}")


if __name__ == "__main__":
    main()
