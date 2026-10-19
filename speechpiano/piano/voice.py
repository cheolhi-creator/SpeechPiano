"""Baseline speech -> piano conversion (frame-wise non-negative least squares).

This is the simple reference method used to exercise the evaluation pipeline, not the
full method in docs/piano_method.md. For each strike slot (1/rate seconds) it takes the
speech's average mel magnitude spectrum, explains it as a non-negative mix of piano key
spectra (each key's spectrum measured from this synthesizer over the same slot), keeps
the strongest keys, and strikes them with velocities that give the fitted gains.

Known simplifications (what the full method fixes): ringing from earlier strikes is
ignored, timbre is fitted at one reference velocity, every key re-strikes on a fixed
grid, and the fit is spectral only (no recognizer in the loop).
"""
from __future__ import annotations

import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .score import HIGHEST_KEY, LOWEST_KEY, Note
from .synth import PianoSynth, gain_to_velocity, velocity_gain

SAMPLE_RATE = 22050          # the vocoder's mel domain (speechpiano.neural.audio)
N_FFT, HOP = 1024, 256
REF_VELOCITY = 100.0


def load_wav(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """16-bit PCM WAV -> mono float32 at sample_rate."""
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        x = x.reshape(-1, w.getnchannels()).mean(1)
        sr = w.getframerate()
    if sr != sample_rate:
        from scipy.signal import resample_poly
        g = np.gcd(sample_rate, sr)
        x = resample_poly(x, sample_rate // g, sr // g).astype(np.float32)
    return x


_FB = None


def mel_magnitude(audio: np.ndarray) -> np.ndarray:
    """Linear mel magnitude [frames, 80], same analysis as the HiFi-GAN vocoder's input
    (take log(max(., 1e-5)) to get the vocoder's log-mel)."""
    global _FB
    if _FB is None:
        from speechpiano.neural.audio import mel_filterbank
        _FB = mel_filterbank().astype(np.float64)
    x = np.pad(audio.astype(np.float64), (N_FFT // 2, N_FFT // 2), mode="reflect")
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(N_FFT + 1)[:-1], axis=1))
    return spec @ _FB


@dataclass
class Conversion:
    notes: list[Note]
    target: np.ndarray        # [slots, 80] speech mel magnitude per slot (scaled)
    approx: np.ndarray        # [slots, 80] fitted mix of key templates
    frames_per_slot: int
    scale: float              # target / scale = the speech's own mel magnitude
    keys: np.ndarray = field(repr=False, default=None)  # [slots, 88] fitted gains


class VoiceToPiano:
    def __init__(self, rate: float = 20.0, max_keys: int = 24, min_velocity: float = 4.0,
                 keys: tuple[int, int] = (LOWEST_KEY, HIGHEST_KEY), band_weighting: bool = True,
                 beta: float | None = None, synth: PianoSynth | None = None):
        """
        rate: strikes per second (each key can re-strike once per slot).
        max_keys: most keys struck per slot.
        min_velocity: weaker notes are dropped.
        band_weighting: equalize mel bands by the utterance's average level before
            fitting, so quiet high bands (F2/F3, fricatives) count as much as the
            loud low ones. (Least-squares fit only.)
        beta: None fits by non-negative least squares on linear mel magnitude. A number
            fits by minimizing the beta-divergence with multiplicative updates instead:
            1 = Kullback-Leibler, 0 = Itakura-Saito. Both care about ratios rather than
            absolute differences, so quiet bands and formant shapes matter more.
        """
        self.synth = synth or PianoSynth(SAMPLE_RATE)
        if self.synth.sample_rate != SAMPLE_RATE:
            raise ValueError(f"VoiceToPiano needs a {SAMPLE_RATE} Hz synth")
        self.frames_per_slot = max(1, round(SAMPLE_RATE / rate / HOP))
        self.slot = self.frames_per_slot * HOP / SAMPLE_RATE
        self.max_keys = max_keys
        self.min_velocity = min_velocity
        self.key_range = np.arange(keys[0], keys[1] + 1)
        self.band_weighting = band_weighting
        self.beta = beta
        self._templates = None

    def templates(self) -> np.ndarray:
        """[n_keys, 80]: each key's mean mel magnitude over its first slot, struck at
        REF_VELOCITY and held for one slot."""
        if self._templates is None:
            rows = []
            for key in self.key_range:
                x = self.synth.tone(int(key), REF_VELOCITY, self.slot)
                m = mel_magnitude(x)
                rows.append(m[: self.frames_per_slot].mean(0))
            self._templates = np.array(rows)
        return self._templates

    def convert(self, audio: np.ndarray) -> Conversion:
        T = self.templates()                                   # [K, 80]
        mel = mel_magnitude(audio)                             # [F, 80]
        P = self.frames_per_slot
        n_slots = -(-len(mel) // P)
        mel = np.pad(mel, ((0, n_slots * P - len(mel)), (0, 0)))
        target = mel.reshape(n_slots, P, -1).mean(1)           # [S, 80]

        if self.beta is not None:
            gains = self._fit_beta(T, target)
        else:
            gains = self._fit_nnls(T, target)

        # Scale so the loudest notes land at velocity 127, then convert to velocities.
        amp = gains * velocity_gain(REF_VELOCITY)
        top = np.percentile(amp[amp > 0], 99.5) if (amp > 0).any() else 1.0
        scale = 1.0 / top
        vel = gain_to_velocity(amp * scale)
        notes = []
        for s, k in zip(*np.nonzero(vel >= self.min_velocity)):
            notes.append(Note(s * self.slot, self.slot, int(self.key_range[k]), float(min(vel[s, k], 127.0))))
        approx = gains @ T
        return Conversion(notes, target * scale, approx * scale, P, scale, gains)

    def _fit_nnls(self, T: np.ndarray, target: np.ndarray) -> np.ndarray:
        from scipy.optimize import nnls
        n_slots = len(target)
        w = 1.0 / (np.sqrt(np.mean(target ** 2, 0)) + 1e-6) if self.band_weighting else np.ones(T.shape[1])
        A = (T * w).T                                          # [80, K]
        gains = np.zeros((n_slots, len(self.key_range)))
        for s in range(n_slots):
            b = target[s] * w
            if not b.any():
                continue
            g, _ = nnls(A, b)
            if np.count_nonzero(g) > self.max_keys:
                top = np.argsort(g)[-self.max_keys:]
                g = np.zeros_like(g)
                g[top], _ = nnls(A[:, top], b)
            gains[s] = g
        return gains

    def _fit_beta(self, T: np.ndarray, target: np.ndarray, iters: int = 300) -> np.ndarray:
        """Beta-divergence NMF with a fixed dictionary, all slots at once, then pruned to
        the max_keys strongest keys per slot and refined."""
        b = self.beta
        eps = 1e-4 * target.max()
        V = target + eps
        G = np.full((len(target), len(T)), V.mean() / T.sum(1).mean())

        def update(G, mask=None):
            for _ in range(iters):
                A = G @ T + eps
                G = G * ((V * A ** (b - 2)) @ T.T) / ((A ** (b - 1)) @ T.T + 1e-20)
                if mask is not None:
                    G = G * mask
            return G

        G = update(G)
        if self.max_keys < len(T):
            idx = np.argsort(G, 1)[:, -self.max_keys:]
            mask = np.zeros_like(G)
            np.put_along_axis(mask, idx, 1.0, 1)
            G = update(G * mask, mask)
        G[target.sum(1) <= 0] = 0
        return G
