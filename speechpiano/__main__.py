"""Command line: python -m speechpiano "Hello world." -o hello.wav [--neural]"""
from __future__ import annotations

import argparse
import sys

from . import TTS
from .wav import play, write_wav


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="speechpiano", description="From-scratch formant TTS")
    ap.add_argument("text", nargs="?", help="text to speak (reads stdin if omitted)")
    ap.add_argument("-o", "--output", help="write a WAV file")
    ap.add_argument("--play", action="store_true", help="play through the speakers")
    ap.add_argument("--phonemes", action="store_true", help="print the ARPAbet transcription")
    ap.add_argument("--arpabet", action="store_true", help="treat input as ARPAbet, not text")
    ap.add_argument("--pitch", type=float, default=110.0, help="base pitch in Hz (default 110)")
    ap.add_argument("--rate", type=float, default=1.0, help="speaking rate multiplier")
    ap.add_argument("--sr", type=int, default=16000, help="sample rate (default 16000)")
    ap.add_argument("--cmudict", help="path to a CMUdict file to extend the lexicon")
    neural = ap.add_argument_group("neural backend")
    neural.add_argument("--neural", action="store_true", help="use the neural backend (needs PyTorch)")
    neural.add_argument("--voice", choices=["female", "male"], default=None,
                        help="neural voice (default: female, the LJSpeech reader)")
    neural.add_argument("--durations", choices=["learned", "rules"], default="learned")
    neural.add_argument("--intonation", choices=["learned", "rules"], default="learned")
    neural.add_argument("--pitch-shift", type=float, default=0.0, help="semitones")
    neural.add_argument("--pitch-range", type=float, default=1.0, help="scale pitch movement")
    args = ap.parse_args(argv)

    text = args.text if args.text is not None else sys.stdin.read()
    if args.neural:
        return _neural(ap, args, text)
    tts = TTS(sample_rate=args.sr, pitch=args.pitch, rate=args.rate)
    if args.cmudict:
        print(f"loaded {tts.lexicon.load_cmudict(args.cmudict)} entries", file=sys.stderr)
    if args.phonemes:
        print(text if args.arpabet else tts.phonemize(text))
    if args.output or args.play:
        audio = tts.synthesize_phonemes(text) if args.arpabet else tts.synthesize(text)
        if args.output:
            write_wav(args.output, audio, tts.sample_rate)
            print(f"wrote {args.output} ({len(audio) / tts.sample_rate:.2f}s)", file=sys.stderr)
        if args.play:
            play(audio, tts.sample_rate)
    elif not args.phonemes:
        ap.error("nothing to do: pass -o FILE, --play or --phonemes")
    return 0


def _neural(ap, args, text: str) -> int:
    if args.arpabet:
        ap.error("--arpabet is only supported by the formant backend")
    from .neural import NeuralTTS
    tts = NeuralTTS(voice=args.voice)
    plan = tts.plan(text, durations=args.durations, pitch=args.intonation, speed=args.rate,
                    pitch_shift=args.pitch_shift, pitch_range=args.pitch_range)
    if args.phonemes:
        print(" ".join(plan.symbols))
    if not (args.output or args.play):
        if not args.phonemes:
            ap.error("nothing to do: pass -o FILE, --play or --phonemes")
        return 0
    audio = tts.render(plan)
    if args.output:
        write_wav(args.output, audio, tts.sample_rate)
        print(f"wrote {args.output} ({len(audio) / tts.sample_rate:.2f}s)", file=sys.stderr)
    if args.play:
        play(audio, tts.sample_rate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
