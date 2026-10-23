"""Extract training features from LJSpeech (or a voice in the same layout): tokens, log-mel, F0.

python tools/neural/preprocess.py --ljspeech data/ljspeech/LJSpeech-1.1 --out data/features
SP_VOICE=hifi9017 python tools/neural/preprocess.py     # corpus and output folder from lang.py
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lang import CORPUS, FEATURES, VOICE  # noqa: E402

_G2P = None
_ARGS = None


def _init(args):
    global _G2P, _ARGS
    import torch
    torch.set_num_threads(1)
    from speechpiano.neural.symbols import make_g2p
    _ARGS = args
    _G2P = make_g2p(args.cmudict)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 22050 and w.getsampwidth() == 2 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def process(item):
    import torch
    from speechpiano.neural.audio import mel_spectrogram, yin_f0
    from speechpiano.neural.symbols import encode, text_to_symbols

    utt_id, text = item
    audio = read_wav(Path(_ARGS.ljspeech) / "wavs" / f"{utt_id}.wav")
    mel = mel_spectrogram(torch.from_numpy(audio)).numpy()
    f0 = yin_f0(audio)[: mel.shape[1]]
    ids = np.array(encode(text_to_symbols(text, _G2P)), dtype=np.int16)
    oov = [w for w in set(text.lower().replace("-", " ").split()) if w.strip(".,;:!?\"'()") not in _G2P.lexicon]
    np.savez(Path(_ARGS.out) / f"{utt_id}.npz", tokens=ids, mel=mel.astype(np.float16), f0=f0.astype(np.float32))
    return utt_id, len(ids), mel.shape[1], f0[f0 > 0], len(oov)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ljspeech", default=str(CORPUS), help="LJSpeech-layout folder: wavs/ + metadata.csv")
    ap.add_argument("--cmudict", default=str(ROOT / "data/cmudict/cmudict.dict"))
    ap.add_argument("--out", default=str(FEATURES))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-missing", action="store_true", help="ignore clips whose wav is absent")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    items = []
    with open(Path(args.ljspeech) / "metadata.csv", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            items.append((parts[0], parts[2] or parts[1]))
    if args.skip_missing:
        items = [it for it in items if (Path(args.ljspeech) / "wavs" / f"{it[0]}.wav").exists()]
    if args.limit:
        items = items[: args.limit]

    manifest, voiced, oov_words = [], [], 0
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for n, (utt_id, n_tok, n_frames, f0v, n_oov) in enumerate(pool.imap_unordered(process, items, chunksize=8)):
            manifest.append({"id": utt_id, "tokens": n_tok, "frames": n_frames})
            voiced.append(np.log(f0v))
            oov_words += n_oov
            if n % 500 == 0:
                print(f"{n}/{len(items)}", flush=True)

    lf0 = np.concatenate(voiced)
    stats = {"lf0_mean": float(lf0.mean()), "lf0_std": float(lf0.std()),
             "f0_median_hz": float(np.exp(np.median(lf0))), "oov_word_tokens": oov_words}
    if VOICE != "lj":
        stats["voice"] = VOICE  # NeuralTTS picks per-voice settings (duration caps) from this
    manifest.sort(key=lambda m: m["id"])
    (Path(args.out) / "manifest.json").write_text(json.dumps({"stats": stats, "utterances": manifest}))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
