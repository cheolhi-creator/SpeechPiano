"""Piano tone generator: physically motivated additive synthesis, numpy only.

Each key is modeled as 1-3 slightly detuned strings. Every string contributes stiff-
string partials f_n = n f0 sqrt(1 + B n^2) (inharmonicity B grows toward the treble),
weighted by the hammer's strike position (a comb at 1/8 of the string) and a velocity-
dependent brightness lowpass. Partials decay in two stages (fast "prompt sound", slow
"aftersound"), and higher partials die faster. A short noise burst adds the hammer
thump. Releasing a key lets the damper stop the string within ~0.1 s; the top 1.5
octaves have no dampers and ring on, as on a real piano.

Tones are rendered once per (key, velocity layer) and cached; a note at any velocity
crossfades the two nearest layers (timbre) and scales by a velocity curve (loudness).
"""
from __future__ import annotations

import math

import numpy as np

from .score import HIGHEST_KEY, LOWEST_KEY, Note, key_frequency

VELOCITY_LAYERS = (16.0, 40.0, 72.0, 104.0, 127.0)
VELOCITY_EXPONENT = 2.0          # loudness = (velocity/127)^2 -> ~42 dB range over 1..127
DAMPER_TAU = 0.035               # seconds; key release -> string silenced in ~0.2 s
HIGHEST_DAMPED_KEY = 88          # E6; keys above it have no dampers
ATTACK_TAU = 0.0008              # seconds
LAYER_RMS = 0.1                  # each layer's RMS over its first 100 ms, before velocity
# Random partial phases and the hammer noise are drawn for the partials below this frequency
# and at this rate, whatever the synth's own sample rate, so a note rendered at 44.1 kHz is
# the 16 kHz note (Whisper's rate, where fits run) plus extra partials above it.
REFERENCE_RATE = 16000
REFERENCE_PARTIAL_HZ = 0.45 * REFERENCE_RATE


def velocity_gain(velocity: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(velocity, dtype=np.float64) / 127.0) ** VELOCITY_EXPONENT


def gain_to_velocity(gain: float | np.ndarray) -> float | np.ndarray:
    """Inverse of velocity_gain (unclipped)."""
    return 127.0 * np.asarray(gain, dtype=np.float64) ** (1.0 / VELOCITY_EXPONENT)


def soften_treble(notes: list[Note], db: float, start_key: int = 84, end_key: int = HIGHEST_KEY) -> list[Note]:
    """Lower the strike strength of high notes: 0 dB at start_key (C6 by default) rising
    linearly to -db at end_key (C8). Softer strikes are also duller, so this tames the
    tinkling, undamped treble. Returns new Note objects; velocities stay >= 1."""
    out = []
    for n in notes:
        cut = db * min(max((n.key - start_key) / max(end_key - start_key, 1), 0.0), 1.0)
        v = float(gain_to_velocity(velocity_gain(n.velocity) * 10 ** (-cut / 20)))
        out.append(Note(n.start, n.duration, n.key, max(v, 1.0)))
    return out


def _interp_log(key: float, points: list[tuple[int, float]]) -> float:
    ks = [p[0] for p in points]
    vs = [math.log(p[1]) for p in points]
    return math.exp(float(np.interp(key, ks, vs)))


def decay_time(key: int) -> float:
    """Aftersound time constant (s) of the fundamental; T60 is ~6.9x this."""
    return _interp_log(key, [(21, 6.0), (48, 3.0), (60, 2.0), (84, 0.6), (108, 0.12)])


def inharmonicity(key: int) -> float:
    return min(4e-5 * math.exp(0.065 * (key - LOWEST_KEY)), 0.02)


def strings_for(key: int) -> int:
    return 1 if key < 32 else 2 if key < 45 else 3


class PianoSynth:
    """Render note lists to audio.

        synth = PianoSynth(44100)
        audio = synth.render([Note(0.0, 0.5, 60, 90)])
    """

    def __init__(self, sample_rate: int = 44100, max_partial_hz: float = 12000.0, seed: int = 1):
        self.sample_rate = sample_rate
        self.max_partial_hz = min(max_partial_hz, 0.45 * sample_rate)
        self.seed = seed
        self._bank: dict[tuple[int, int], np.ndarray] = {}

    # -- single tones ----------------------------------------------------------------
    def natural_length(self, key: int) -> float:
        """Seconds until an undamped tone has decayed by ~50 dB."""
        return min(5.8 * decay_time(key), 10.0)

    def _render_layer(self, key: int, layer: int, n: int) -> np.ndarray:
        sr = self.sample_rate
        vel = VELOCITY_LAYERS[layer] / 127.0
        # Seeded per key, not per layer: a softer strike excites the same strings, so
        # detuning, partial phases and the hammer-noise waveform are shared across layers
        # and crossfading two layers stays coherent.
        rng = np.random.default_rng((self.seed, key))
        f0 = key_frequency(key)
        B = inharmonicity(key)
        tau2 = decay_time(key)
        t = np.arange(n) / sr

        # Partial frequencies and weights.
        n_max = int(self.max_partial_hz / f0) + 1
        k = np.arange(1, min(n_max, 90) + 1, dtype=np.float64)
        fk = k * f0 * np.sqrt(1.0 + B * k * k)
        keep = fk < self.max_partial_hz
        k, fk = k[keep], fk[keep]
        strike = 0.35 + 0.65 * np.abs(np.sin(np.pi * k / 8.0))      # hammer at 1/8 string
        cutoff = 500.0 + 5500.0 * vel ** 1.5                         # brighter when struck hard
        amp = strike / k / (1.0 + (fk / cutoff) ** 2) / (1.0 + (90.0 / fk) ** 2)
        tau_slow = tau2 / (1.0 + (fk - f0) / 2000.0)
        tau_fast = tau_slow / 6.0

        # Detuned unison strings (cents), fixed per key.
        n_str = strings_for(key)
        detune = np.array([0.0, 1.0, -1.0][:n_str]) * rng.uniform(0.4, 1.4)
        n_ref = int(np.sum(fk < REFERENCE_PARTIAL_HZ))
        out = np.zeros(n)        # partials below the reference band, plus the hammer noise
        hi = np.zeros(n)         # extra partials a higher sample rate adds
        chunk = 16
        for s in range(n_str):
            ratio = 2.0 ** (detune[s] / 1200.0)
            phases = rng.uniform(0, 2 * np.pi, n_ref)
            if len(k) > n_ref:
                extra = np.random.default_rng((self.seed, key, s, 1)).uniform(0, 2 * np.pi, len(k) - n_ref)
                phases = np.concatenate([phases, extra])
            for i in range(0, len(k), chunk):
                f = fk[i:i + chunk, None] * ratio
                env = 0.65 * np.exp(-t / tau_fast[i:i + chunk, None]) + 0.35 * np.exp(-t / tau_slow[i:i + chunk, None])
                part = amp[i:i + chunk, None] * env * np.sin(2 * np.pi * f * t + phases[i:i + chunk, None])
                lo = max(0, min(chunk, n_ref - i))
                out += part[:lo].sum(0)
                hi += part[lo:].sum(0)
        out /= n_str
        hi /= n_str

        # Hammer thump: decaying lowpassed noise, drawn at the reference rate.
        m_ref = int(0.05 * REFERENCE_RATE)
        noise = rng.standard_normal(m_ref)
        spec = np.fft.rfft(noise)
        spec /= 1.0 + (np.fft.rfftfreq(m_ref, 1 / REFERENCE_RATE) / (300.0 + 2500.0 * vel)) ** 2
        peak = np.abs(np.fft.irfft(spec, m_ref) * np.exp(-np.arange(m_ref) / (0.006 * REFERENCE_RATE))).max()
        m = min(n, int(0.05 * sr))
        if sr != REFERENCE_RATE:  # band-limited resampling of the same noise
            full = int(round(0.05 * sr))
            spec = np.concatenate([spec, np.zeros(full // 2 + 1 - len(spec))]) * (full / m_ref)
            noise = np.fft.irfft(spec, full)[:m]
        else:
            noise = np.fft.irfft(spec, m_ref)[:m]
        noise *= np.exp(-np.arange(m) / (0.006 * sr))
        out[:m] += noise * (0.15 * vel) * np.abs(out[:m]).max() / (peak + 1e-12)

        attack = 1.0 - np.exp(-t / ATTACK_TAU)
        out *= attack
        hi *= attack
        early = out[: int(0.1 * sr)]
        out = (out + hi) * (LAYER_RMS / (np.sqrt(np.mean(early ** 2)) + 1e-12))
        return out.astype(np.float32)

    def _layer(self, key: int, layer: int, n: int) -> np.ndarray:
        cached = self._bank.get((key, layer))
        if cached is None or len(cached) < n:
            step = self.sample_rate // 2
            length = max(n, len(cached) * 2 if cached is not None else 0)
            length = -(-length // step) * step
            cached = self._render_layer(key, layer, length)
            self._bank[(key, layer)] = cached
        return cached[:n]

    def tone(self, key: int, velocity: float, duration: float) -> np.ndarray:
        """One note, including its release tail."""
        if not LOWEST_KEY <= key <= HIGHEST_KEY:
            raise ValueError(f"key {key} outside A0-C8")
        sr = self.sample_rate
        velocity = float(min(max(velocity, 1.0), 127.0))
        hold = max(int(round(duration * sr)), 1)
        natural = int(self.natural_length(key) * sr)
        damped = key <= HIGHEST_DAMPED_KEY
        n = min(hold + int(7 * DAMPER_TAU * sr), max(natural, hold)) if damped else max(natural, hold)

        layers = VELOCITY_LAYERS
        j = int(np.searchsorted(layers, velocity))
        if j == 0:
            x = self._layer(key, 0, n).copy()
        elif j >= len(layers):
            x = self._layer(key, len(layers) - 1, n).copy()
        else:
            w = (velocity - layers[j - 1]) / (layers[j] - layers[j - 1])
            x = (1 - w) * self._layer(key, j - 1, n) + w * self._layer(key, j, n)
        if damped and n > hold:
            x[hold:] *= np.exp(-np.arange(n - hold) / (DAMPER_TAU * sr))
        fade = min(int(0.005 * sr), n)
        x[n - fade:] *= np.linspace(1, 0, fade)
        return (x * velocity_gain(velocity)).astype(np.float32)

    # -- note lists ------------------------------------------------------------------
    def render(self, notes: list[Note], normalize: float | None = 0.9, tail: float = 0.2) -> np.ndarray:
        """Mix notes into one mono float32 signal. ``normalize`` sets the output peak
        (None keeps the absolute level, where one velocity-127 note has ~0.1 RMS)."""
        sr = self.sample_rate
        tones = [(int(round(n.start * sr)), self.tone(n.key, n.velocity, n.duration)) for n in notes]
        end = max((s + len(x) for s, x in tones), default=0)
        out = np.zeros(end + int(tail * sr), dtype=np.float32)
        for s, x in tones:
            out[s:s + len(x)] += x
        if normalize is not None and len(out):
            peak = np.abs(out).max()
            if peak > 0:
                out *= normalize / peak
        return out
