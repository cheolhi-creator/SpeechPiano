"""Prepare audio for the listening-test page from samples/piano_listen/ (written by
render_listening_set.py): 16 kHz WAV copies of each condition under neutral codes (a, b, c,
...) so the page doesn't name the method, plus the original recordings.

python tools/listening_test_files.py OUT_DIR fit-harm1000-k48 fit-harm1000 fit-w1000
LISTEN_SET=samples/piano_listen2 LISTEN_VERSION=s2 python tools/listening_test_files.py OUT_DIR ...
Writes OUT_DIR/audio/<code>/<id>.wav, OUT_DIR/audio/ref/<id>.wav, OUT_DIR/manifest.json
(codes + sentences, no method names) and samples/piano_listen/listening_key.json (code ->
condition, kept out of the page).
"""
from __future__ import annotations

import json
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_wer import LJ_WAVS  # noqa: E402
from speechpiano.piano.voice import load_wav  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402

import os  # noqa: E402

LISTEN = ROOT / os.environ.get("LISTEN_SET", "samples/piano_listen")
SAMPLE_RATE = 16000


def main():
    out, conds = Path(sys.argv[1]), sys.argv[2:]
    sentences = json.loads((LISTEN / "sentences.json").read_text(encoding="utf-8"))
    key = dict(zip(string.ascii_lowercase, conds))
    for code, cond in [("ref", None), *key.items()]:
        d = out / "audio" / code
        d.mkdir(parents=True, exist_ok=True)
        for s in sentences:
            src = LJ_WAVS / f"{s['id']}.wav" if cond is None else LISTEN / cond / f"{s['id']}.wav"
            rate = 44100 if cond and cond.endswith("-44k") else SAMPLE_RATE
            x = load_wav(src, rate)
            write_wav(d / f"{s['id']}.wav", x / max(1e-9, float(abs(x).max())) * 0.9, rate)
    manifest = {"codes": list(key), "sentences": sentences}
    if os.environ.get("LISTEN_VERSION"):
        manifest["version"] = os.environ["LISTEN_VERSION"]
    if os.environ.get("LISTEN_LEDE"):
        manifest["lede"] = os.environ["LISTEN_LEDE"]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (LISTEN / "listening_key.json").write_text(json.dumps(key, indent=1))
    print(key)


if __name__ == "__main__":
    main()
