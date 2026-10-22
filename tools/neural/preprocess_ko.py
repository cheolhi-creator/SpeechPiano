"""Extract training features from KSS (Korean Single Speaker): tokens, log-mel, F0.

KSS ships 44.1 kHz audio; clips are resampled to the 22050 Hz the neural backend uses.
Text is the transcript's expanded script (numbers already spelled out), read through
the Korean front end (speechpiano.ko).

python tools/neural/preprocess_ko.py --kss data/kss --out data/ko/features
Then train with SP_LANG=ko (see tools/neural/lang.py).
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
sys.path.insert(0, str(ROOT / "tools"))

SR = 22050
TRIM_NATS = 5.0  # frames whose loudest mel band is within this of the clip peak are speech
TRIM_PAD = 4  # frames of silence kept at each end (~46 ms)
_ARGS = None
_G2P = None


def _init(args):
    global _ARGS, _G2P
    import torch
    torch.set_num_threads(1)
    from speechpiano.ko import KoreanG2P
    _ARGS = args
    _G2P = KoreanG2P()


def read_wav(path: Path) -> np.ndarray:
    from scipy.signal import resample_poly
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2, path
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
        sr = w.getframerate()
    if sr != SR:
        g = np.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def process(item):
    import torch
    from speechpiano.ko.symbols import encode, text_to_symbols
    from speechpiano.neural.audio import mel_spectrogram, yin_f0

    utt_id, wav, text = item
    audio = read_wav(Path(wav))
    peak = np.abs(audio).max()
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    mel = mel_spectrogram(torch.from_numpy(audio)).numpy()
    f0 = yin_f0(audio)[: mel.shape[1]]
    # KSS clips carry ~0.6 s of silence before and ~0.5 s after the speech; LJSpeech is
    # trimmed. Untrimmed, the aligner has nowhere to put it (^ and $ take ~1 frame), so it
    # stretches neighbouring phones and squeezes others to one frame. Keep ~46 ms each side.
    level = mel.max(0)  # each frame's loudest band, so initial ㅅ/ㅎ count as speech
    loud = np.flatnonzero(level > level.max() - TRIM_NATS)
    a, b = max(0, loud[0] - TRIM_PAD), min(mel.shape[1], loud[-1] + 1 + TRIM_PAD)
    mel, f0 = mel[:, a:b], f0[a:b]
    ids = np.array(encode(text_to_symbols(text, _G2P)), dtype=np.int16)
    np.savez(Path(_ARGS.out) / f"{utt_id}.npz", tokens=ids, mel=mel.astype(np.float16),
             f0=f0.astype(np.float32))
    return utt_id, len(ids), mel.shape[1], f0[f0 > 0]


def main():
    from ko_sentences import kss_id, load_kss_transcript
    ap = argparse.ArgumentParser()
    ap.add_argument("--kss", default=str(ROOT / "data/kss"))
    ap.add_argument("--out", default=str(ROOT / "data/ko/features"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    kss = Path(args.kss)
    transcript = load_kss_transcript(kss)
    wav_root = next((d for d in [kss / "kss", kss] if (d / transcript[0][0]).exists()), None)
    if wav_root is None:
        sys.exit(f"KSS wavs not found next to the transcript under {kss}")
    items = [(kss_id(p), str(wav_root / p), t) for p, t in transcript if (wav_root / p).exists()]
    print(f"{len(items)}/{len(transcript)} clips found")
    if args.limit:
        items = items[: args.limit]

    manifest, voiced = [], []
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for n, (utt_id, n_tok, n_frames, f0v) in enumerate(pool.imap(process, items, chunksize=8)):
            manifest.append({"id": utt_id, "tokens": n_tok, "frames": n_frames})
            voiced.append(np.log(f0v))
            if n % 500 == 0:
                print(f"{n}/{len(items)}", flush=True)

    lf0 = np.concatenate(voiced)
    stats = {"lf0_mean": float(lf0.mean()), "lf0_std": float(lf0.std()),
             "f0_median_hz": float(np.exp(np.median(lf0))), "lang": "ko"}
    # Transcript order (not sorted ids), so ko_sentences.kss_heldout and data.split agree.
    (Path(args.out) / "manifest.json").write_text(json.dumps({"stats": stats, "utterances": manifest}))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
