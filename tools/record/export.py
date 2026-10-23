"""Turn your recording session into the training layout (like LJSpeech) for SP_VOICE=<voice>.

Takes go in when they are confirmed, or when speech recognition matched the script and you
haven't marked them for re-recording. Unchecked mismatches and "re-record" takes stay out.
Each take is trimmed to 0.15 s of silence on either side and resampled to 22.05 kHz.

python tools/record/export.py --voice myvoice [--include-unchecked]
    -> data/voices/myvoice/corpus/wavs/<id>.wav + metadata.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from server import ROOT, read_wav  # noqa: E402


def trim(x: np.ndarray, sr: int, pad: float = 0.15) -> np.ndarray:
    frame = max(1, int(0.01 * sr))
    n = len(x) // frame
    if n == 0:
        return x
    db = 20 * np.log10(np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1)) + 1e-9)
    on = np.nonzero(db > db.max() - 40)[0]
    a = max(0, on[0] * frame - int(pad * sr))
    b = min(len(x), (on[-1] + 1) * frame + int(pad * sr))
    return x[a:b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="myvoice")
    ap.add_argument("--include-unchecked", action="store_true",
                    help="also take recordings whose recognition differed but that you didn't mark")
    args = ap.parse_args()
    from scipy.signal import resample_poly
    vdir = ROOT / "data" / "voices" / args.voice
    session = json.loads((vdir / "session.json").read_text(encoding="utf-8"))
    prompts = dict(line.split("|", 1) for line in (vdir / "prompts.txt").read_text(encoding="utf-8").splitlines() if "|" in line)
    out = vdir / "corpus" / "wavs"
    out.mkdir(parents=True, exist_ok=True)
    rows, seconds, skipped = [], 0.0, {"re-record": 0, "mismatch": 0, "not checked": 0}
    for pid, text in prompts.items():
        it, path = session.get(pid), vdir / "recordings" / f"{pid}.wav"
        if not it or not path.exists():
            continue
        if it.get("mark") == "rerecord":
            skipped["re-record"] += 1
            continue
        ok = it.get("mark") == "confirmed" or (it.get("diff") or {}).get("match")
        if not ok and not args.include_unchecked:
            skipped["mismatch" if it.get("diff") else "not checked"] += 1
            continue
        x, sr = read_wav(path.read_bytes())
        x = trim(x, sr)
        g = np.gcd(22050, sr)
        y = resample_poly(x, 22050 // g, sr // g)
        pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
        with wave.open(str(out / f"{pid}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050); w.writeframes(pcm.tobytes())
        rows.append(f"{pid}|{text.strip()}|{text.strip()}")
        seconds += len(pcm) / 22050
    keep = {r.split("|", 1)[0] for r in rows}
    for old in out.glob("*.wav"):  # exported earlier but left out now (re-recorded or unmarked)
        if old.stem not in keep:
            old.unlink()
    (vdir / "corpus" / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"exported {len(rows)} takes ({seconds / 60:.1f} min) to {vdir / 'corpus'}; left out: "
          + ", ".join(f"{v} {k}" for k, v in skipped.items()))
    print(f"next: SP_VOICE={args.voice} python tools/neural/preprocess.py  (then the steps in tools/neural/lang.py)")


if __name__ == "__main__":
    main()
