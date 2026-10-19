"""Render fitted piano versions of held-out LJSpeech sentences for listening tests.

python tools/render_listening_set.py --val 12:24 --variant fit-harm1000-k48
python tools/render_listening_set.py --out samples/piano_listen2 --rerender fit-harm1000-k48 --sample-rate 44100
Takes validation-split clips [start:end) (the first 12 are the eval_piano.py set), fits
them with the variant (same spec as eval_piano.py: fit-(w|env|harm|cons)<n>[-i<ms>][-c<n>][-k<key>])
and writes <out>/<variant>/<id>.wav (16 kHz) and .notes, plus <out>/sentences.json. Clips
already rendered are skipped. --rerender VARIANT renders that variant's existing note lists
at --sample-rate into <out>/<VARIANT>-<rate/1000>k/ (same notes, full bandwidth).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "neural"))

from eval_wer import LJ_WAVS  # noqa: E402
from speechpiano.piano import write_notes  # noqa: E402
from speechpiano.piano.fit import SAMPLE_RATE, PianoFitter  # noqa: E402
from speechpiano.piano.voice import load_wav  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402

OUT_DEFAULT = ROOT / "samples" / "piano_listen"


def val_clips(start: int, end: int) -> list[tuple[str, str]]:
    from data import load_manifest, split
    ids = [m["id"] for m in load_manifest()["utterances"]]
    _, val = split([{"id": i} for i in ids])
    want = [u["id"] for u in val[start:end]]
    texts = {}
    with open(ROOT / "data" / "ljspeech" / "LJSpeech-1.1" / "metadata.csv", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            texts[parts[0]] = parts[2] or parts[1]
    return [(i, texts[i]) for i in want]


def fitter_for(spec: str, threads: int) -> PianoFitter:
    f = re.fullmatch(r"fit-(w|env|harm|cons)(\d+)(?:-i(\d+))?(?:-c(\d+))?(?:-k(\d+))?", spec)
    if not f:
        raise SystemExit(f"bad variant {spec!r}")
    views = {"w": ("whisper",), "env": ("envelope", "env_delta"),
             "harm": ("envelope", "env_delta", "harmonics"),
             "cons": ("envelope", "env_delta", "harmonics", "shape", "closure", "onset")}[f.group(1)]
    return PianoFitter(notes_per_second=float(f.group(2)), loss_views=views,
                       min_interval=int(f.group(3) or 0) / 1000,
                       max_strikes_per_frame=int(f.group(4)) if f.group(4) else None,
                       keys=(int(f.group(5)) if f.group(5) else 21, 108), threads=threads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="12:24")
    ap.add_argument("--variant")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--rerender", help="re-render this variant's note lists at --sample-rate")
    ap.add_argument("--sample-rate", type=int, default=44100)
    args = ap.parse_args()
    OUT = Path(args.out)
    if args.rerender:
        from speechpiano.piano import PianoSynth, read_notes
        synth = PianoSynth(args.sample_rate)
        d = OUT / f"{args.rerender}-{args.sample_rate // 1000}k"
        d.mkdir(parents=True, exist_ok=True)
        for notes in sorted((OUT / args.rerender).glob("*.notes")):
            write_wav(d / f"{notes.stem}.wav", synth.render(read_notes(notes), normalize=0.9), args.sample_rate)
        print(f"re-rendered {args.rerender} at {args.sample_rate} Hz -> {d}")
        return
    start, end = (int(v) for v in args.val.split(":"))
    clips = val_clips(start, end)
    OUT.mkdir(parents=True, exist_ok=True)
    # Merge with an existing list, so partial ranges rendered in parallel add up.
    path = OUT / "sentences.json"
    known = {s["id"]: s["text"] for s in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}
    known.update(dict(clips))
    path.write_text(json.dumps([{"id": i, "text": t} for i, t in sorted(known.items())], indent=1), encoding="utf-8")
    fitter = fitter_for(args.variant, args.threads)
    d = OUT / args.variant
    d.mkdir(parents=True, exist_ok=True)
    for cid, _ in clips:
        if (d / f"{cid}.wav").exists():
            continue
        r = fitter.fit(load_wav(LJ_WAVS / f"{cid}.wav", SAMPLE_RATE))
        write_wav(d / f"{cid}.wav", fitter.synth.render(r.notes, normalize=0.9), SAMPLE_RATE)
        write_notes(d / f"{cid}.notes", r.notes)
        print(f"{args.variant} {cid}: {len(r.notes)} notes ({r.seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
