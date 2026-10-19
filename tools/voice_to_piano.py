"""Convert a speech recording to piano.

python tools/voice_to_piano.py speech.wav -o speech_piano.wav                 # time-aware fit
python tools/voice_to_piano.py speech.wav --notes-per-second 2000 --limits    # playable-ish
python tools/voice_to_piano.py speech.wav --method baseline --rate 40 --fit kl

Writes the WAV plus a .notes list and a .mid file next to it. The time-aware fit
(speechpiano.piano.fit) takes about a minute of CPU per second of speech.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speechpiano.piano import write_midi, write_notes  # noqa: E402
from speechpiano.piano.voice import VoiceToPiano, load_wav  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--method", choices=["fit", "baseline"], default="fit")
    # time-aware fit
    ap.add_argument("--notes-per-second", type=float, default=2000.0,
                    help="note budget; 2000 was the most intelligible to a listener (1000 fits ~1.6x faster)")
    ap.add_argument("--loss", choices=["consonants", "harmonics", "envelope", "whisper"], default="consonants",
                    help="harmonics + consonant views (best for listeners), band envelopes + low "
                         "harmonics, envelopes only, or Whisper's full log-mel view")
    ap.add_argument("--low-key", type=int, default=48, help="lowest key used (MIDI; 48 = C3, 21 = A0)")
    ap.add_argument("--limits", action="store_true",
                    help="50 ms minimum re-strike per key, at most 16 strikes per 10 ms "
                         "(playable by a computer-actuated piano; costs phoneme clarity)")
    # baseline
    ap.add_argument("--rate", type=float, default=20.0, help="baseline: strikes per second")
    ap.add_argument("--max-keys", type=int, default=24, help="baseline: keys per strike")
    ap.add_argument("--fit", choices=["ls", "ls-flat", "kl", "is"], default="ls",
                    help="baseline: least squares (band-weighted / flat), KL or Itakura-Saito divergence")
    args = ap.parse_args()

    out = Path(args.output or Path(args.input).with_name(Path(args.input).stem + "_piano.wav"))
    if args.method == "fit":
        from speechpiano.piano.fit import SAMPLE_RATE, PianoFitter
        fitter = PianoFitter(notes_per_second=args.notes_per_second,
                             loss_views={"consonants": ("envelope", "env_delta", "harmonics", "shape", "closure", "onset"),
                                         "harmonics": ("envelope", "env_delta", "harmonics"),
                                         "envelope": ("envelope", "env_delta"),
                                         "whisper": ("whisper",)}[args.loss],
                             keys=(args.low_key, 108),
                             min_interval=0.05 if args.limits else 0.0,
                             max_strikes_per_frame=16 if args.limits else None)
        notes = fitter.fit(load_wav(args.input, SAMPLE_RATE)).notes
        synth = fitter.synth
    else:
        from speechpiano.piano.voice import SAMPLE_RATE
        conv_tool = VoiceToPiano(rate=args.rate, max_keys=args.max_keys, band_weighting=args.fit != "ls-flat",
                                 beta={"kl": 1.0, "is": 0.0}.get(args.fit))
        notes = conv_tool.convert(load_wav(args.input)).notes
        synth = conv_tool.synth
    write_wav(out, synth.render(notes), SAMPLE_RATE)
    write_notes(out.with_suffix(".notes"), notes)
    write_midi(out.with_suffix(".mid"), notes)
    print(f"{len(notes)} notes -> {out}, {out.with_suffix('.notes')}, {out.with_suffix('.mid')}")


if __name__ == "__main__":
    main()
