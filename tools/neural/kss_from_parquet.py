"""Unpack the Hugging Face mirror of KSS (Bingsu/KSS_Dataset, Parquet) into the layout of
the original release: <out>/kss/wavs/<row>.wav (the mirror has no file names, so clips
are numbered in order) plus <out>/transcript.v.1.4.txt
(path|original|expanded|decomposed|seconds|English), which ko_sentences.py and
preprocess_ko.py read.

python tools/neural/kss_from_parquet.py data/kss/parquet --out data/kss
"""
from __future__ import annotations

import argparse
import io
import sys
import wave
from pathlib import Path


def audio_bytes_to_wav(data: bytes, path: Path) -> None:
    if data[:4] == b"RIFF":
        path.write_bytes(data)
        return
    try:
        import soundfile as sf
    except ImportError:
        sys.exit(f"audio is not WAV (starts {data[:4]!r}); install soundfile to decode it")
    x, sr = sf.read(io.BytesIO(data), dtype="int16")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if x.ndim == 1 else x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet_dir")
    ap.add_argument("--out", default="data/kss")
    args = ap.parse_args()
    out = Path(args.out)
    shards = sorted(Path(args.parquet_dir).glob("train-*.parquet"))
    if not shards:
        sys.exit(f"no train-*.parquet in {args.parquet_dir}")
    lines, n = [], 0
    for shard in shards:
        table = pq.read_table(shard)
        for row in table.to_pylist():
            audio = row["audio"]
            # The mirror drops the original file names; number clips in transcript order.
            rel = (audio.get("path") or f"wavs/{n:05d}.wav").replace("\\", "/").split("kss/")[-1]
            dest = out / "kss" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            audio_bytes_to_wav(audio["bytes"], dest)
            fields = [rel, row["original_script"], row["expanded_script"], row["decomposed_script"],
                      str(row["duration"]), row["english_translation"]]
            lines.append("|".join(f.replace("|", " ").replace("\n", " ") for f in fields))
            n += 1
        print(f"{shard.name}: {n} clips", flush=True)
    (out / "transcript.v.1.4.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {n} clips and {out / 'transcript.v.1.4.txt'}")


if __name__ == "__main__":
    main()
