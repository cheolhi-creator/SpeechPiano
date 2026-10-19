"""Check that a vocoder keeps harmonics at high pitch (copy-synthesis from real mels).

python tools/neural/eval_vocoder.py --vocoder hifigan --vocoder nsf [--vocoder PATH ...]

For each vocoder, and for the original recordings as a reference:
  * LJ001-0124 at 5.68-5.79 s, where the speaker reaches 400-430 Hz: harmonicity
    (energy near multiples of F0 vs. between them, dB) in the 500 Hz-1 kHz band, where
    the plain HiFi-GAN fills the harmonics with noise.
  * The same clips pitch-shifted +8 semitones by resampling (F0 ~1.6x): harmonicity in
    0-4 kHz over all voiced frames, and log-mel L1 against the shifted recording.
Writes the audio to samples/vocoder_eval/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import FEATURES, ROOT
from speechpiano.neural import VOCODERS
from speechpiano.neural.audio import HOP, SAMPLE_RATE, mel_spectrogram, yin_f0
from speechpiano.neural.nsf_vocoder import NSFHiFiGAN, is_nsf_checkpoint
from speechpiano.neural.vocoder import HiFiGAN
from speechpiano.wav import write_wav
from train_vocoder import WAVS, fill_f0, read_wav, shift_pitch

HIGH_CLIP, HIGH_WINDOW = "LJ001-0124", (5.68, 5.79)
SHIFT_CLIPS = ["LJ001-0124", "LJ001-0001", "LJ002-0019", "LJ003-0090"]


def harmonicity(audio: np.ndarray, f0: np.ndarray, lo: float, hi: float,
                t0: float = 0.0, t1: float = float("inf")) -> float:
    """Mean over voiced frames in [t0, t1) s of 10*log10(energy within F0/4 of a harmonic
    / energy elsewhere), counting only bins in [lo, hi] Hz. F0 per frame, 0 = unvoiced."""
    win, nfft = 1024, 4096
    x = np.pad(audio, (win // 2, win // 2))
    freqs = np.fft.rfftfreq(nfft, 1 / SAMPLE_RATE)
    band = (freqs >= lo) & (freqs <= hi)
    vals = []
    for i, f in enumerate(f0):
        if f <= 0 or not (t0 <= i * HOP / SAMPLE_RATE < t1) or i * HOP + win > len(x):
            continue
        p = np.abs(np.fft.rfft(x[i * HOP: i * HOP + win] * np.hanning(win), nfft)) ** 2
        k = np.round(freqs / f)
        near = (k >= 1) & (np.abs(freqs - k * f) < f / 4)
        h, n = p[band & near].sum(), p[band & ~near].sum()
        if h > 0 and n > 0:
            vals.append(10 * np.log10(h / n))
    return float(np.mean(vals)) if vals else float("nan")


def load_vocoder(name: str, dev):
    path = VOCODERS.get(name, name)
    if is_nsf_checkpoint(path):
        model = NSFHiFiGAN.from_checkpoint(path, dev)
        return lambda mel, f0: model(mel, f0)
    model = HiFiGAN.from_checkpoint(path, dev)
    return lambda mel, f0: model(mel)


@torch.no_grad()
def vocode(fn, audio: np.ndarray, f0: np.ndarray, dev) -> np.ndarray:
    mel = mel_spectrogram(torch.from_numpy(audio).to(dev))[None]
    f = np.zeros(mel.shape[-1], dtype=np.float32)
    filled = fill_f0(f0)[: len(f)]
    f[: len(filled)] = filled
    f[len(filled):] = filled[-1] if len(filled) else 0
    return fn(mel, torch.from_numpy(f).to(dev)[None])[0].cpu().numpy()


def mel_l1(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    return float((mel_spectrogram(torch.from_numpy(a[:n])) - mel_spectrogram(torch.from_numpy(b[:n]))).abs().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocoder", action="append", default=None, help="hifigan, nsf or a checkpoint path")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = ROOT / "samples" / "vocoder_eval"
    out.mkdir(parents=True, exist_ok=True)

    # Reference material: the original clips and their +8 semitone versions.
    clips = {}
    for utt in SHIFT_CLIPS:
        audio = read_wav(WAVS / f"{utt}.wav")
        f0 = np.load(FEATURES / f"{utt}.npz")["f0"]
        up_audio, up_f0 = shift_pitch(audio, f0, 8.0)
        clips[utt] = (audio, f0, up_audio, up_f0)

    def score(name, render):
        audio, f0 = clips[HIGH_CLIP][:2]
        y = render(audio, f0)
        write_wav(out / f"{name}_{HIGH_CLIP}.wav", y, SAMPLE_RATE)
        # Measure where the *recording* is voiced, with the recording's pitch.
        res = {"high_500_1k_db": harmonicity(y, f0, 500, 1000, *HIGH_WINDOW)}
        h, m = [], []
        for utt, (_, _, up_audio, up_f0) in clips.items():
            y = render(up_audio, up_f0)
            if utt == HIGH_CLIP:
                write_wav(out / f"{name}_{utt}_up8.wav", y, SAMPLE_RATE)
            h.append(harmonicity(y, up_f0, 0, 4000))
            m.append(mel_l1(y, up_audio))
        res["up8_0_4k_db"] = float(np.mean(h))
        res["up8_mel_l1"] = float(np.mean(m))
        return res

    results = {"original": score("original", lambda a, f: a)}
    for name in args.vocoder or ["hifigan", "nsf"]:
        fn = load_vocoder(name, dev)
        results[Path(name).stem] = score(Path(name).stem, lambda a, f: vocode(fn, a, f, dev))

    print(f"{'':24s} {'harm 500-1k @5.7s':>18s} {'+8st harm 0-4k':>16s} {'+8st mel L1':>12s}")
    for name, r in results.items():
        print(f"{name:24s} {r['high_500_1k_db']:15.1f} dB {r['up8_0_4k_db']:13.1f} dB {r['up8_mel_l1']:12.3f}")
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
