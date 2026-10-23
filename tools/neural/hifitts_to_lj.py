"""Convert one Hi-Fi TTS reader (OpenSLR 109, CC BY 4.0) into LJSpeech layout.

Hi-Fi TTS ships 44.1 kHz FLAC plus JSON-lines manifests
(``<reader>_manifest_<subset>_<split>.json``: audio_filepath, duration, text_normalized, ...).
This writes ``data/voices/hifi<reader>/corpus/wavs/<id>.wav`` (22.05 kHz, 16-bit mono) and
``metadata.csv`` (``id|text|normalized text``), so preprocess.py, make_shifted.py,
train_vocoder.py and bert_preprocess.py work on it unchanged with SP_VOICE=hifi<reader>.

python tools/neural/hifitts_to_lj.py --hifitts data/hifitts/hi_fi_tts_v0 --reader 9017
"""
from __future__ import annotations

import argparse
import json
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_ARGS = None


def _init(args):
    global _ARGS
    _ARGS = args


def convert(item):
    import soundfile as sf
    from scipy.signal import resample_poly

    utt_id, rel = item
    audio, sr = sf.read(str(Path(_ARGS.hifitts) / rel), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 22050:
        g = np.gcd(22050, sr)
        audio = resample_poly(audio, 22050 // g, sr // g).astype(np.float32)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(Path(_ARGS.out) / "wavs" / f"{utt_id}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(pcm.tobytes())
    return utt_id, len(pcm) / 22050


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hifitts", required=True, help="extracted hi_fi_tts_v0 folder (with the manifests)")
    ap.add_argument("--reader", required=True)
    ap.add_argument("--subsets", default="clean", help="comma list: clean, other")
    ap.add_argument("--out", default=None, help="default data/voices/hifi<reader>/corpus")
    ap.add_argument("--max-seconds", type=float, default=12.0, help="drop longer clips (LJSpeech max ~10 s)")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    args.out = args.out or str(ROOT / "data" / "voices" / f"hifi{args.reader}" / "corpus")
    (Path(args.out) / "wavs").mkdir(parents=True, exist_ok=True)

    items, rows, skipped = [], [], 0
    for subset in args.subsets.split(","):
        for split in ("train", "dev", "test"):
            path = Path(args.hifitts) / f"{args.reader}_manifest_{subset}_{split}.json"
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                m = json.loads(line)
                if m["duration"] > args.max_seconds or m["duration"] < 0.5:
                    skipped += 1
                    continue
                rel = m["audio_filepath"]
                utt_id = f"H{args.reader}-" + Path(rel).stem.replace(" ", "_")
                text = m.get("text_no_preprocessing") or m["text"]
                norm = m.get("text_normalized") or text
                items.append((utt_id, rel))
                rows.append(f"{utt_id}|{text}|{norm}")
    if not items:
        raise SystemExit(f"no manifests for reader {args.reader} under {args.hifitts}")
    assert len({i for i, _ in items}) == len(items), "clip ids are not unique"

    hours = 0.0
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for n, (_, sec) in enumerate(pool.imap_unordered(convert, items, chunksize=16)):
            hours += sec / 3600
            if n % 2000 == 0:
                print(f"{n}/{len(items)} ({hours:.1f} h)", flush=True)
    (Path(args.out) / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {len(items)} clips, {hours:.1f} h, to {args.out} (skipped {skipped} outside 0.5-{args.max_seconds:g} s)")


if __name__ == "__main__":
    main()
