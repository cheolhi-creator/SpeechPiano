"""Klatt-style formant synthesizer.

Signal flow::

    glottal pulses (Rosenberg) ─┐
    aspiration noise ───────────┴─> cascade resonators F5..F1 ─┐
                                                               ├─> output
    frication noise ──> parallel band-pass + bypass ───────────┘

Parameters are computed per 5 ms frame from the phoneme targets, smoothed into
continuous tracks (which produces coarticulation and formant transitions), then
rendered sample by sample.
"""
from __future__ import annotations

import math

import numpy as np

from .phonemes import (AFFR, ASP, BURST, FRIC, GLIDE, LIQUID, NASAL, PHONES, SCHWA, SIL,
                       STOP, Phone)
from .prosody import Utterance, _smooth

try:  # scipy is optional; it only speeds up the IIR filtering.
    from scipy.signal import lfilter as _scipy_lfilter
except ImportError:  # pragma: no cover
    _scipy_lfilter = None

F4, F5 = 3300.0, 3750.0
B4, B5 = 250.0, 200.0
# Nasal pole/zero pair: they cancel (FNZ == FNP) except during nasal murmur, where the
# zero moves up and the pair produces the low-frequency nasal resonance.
FNP, BNP, BNZ = 270.0, 100.0, 100.0
FNZ_NASAL = 450.0

# Relative source levels, calibrated so a sustained /s/ sits ~10 dB below a vowel.
VOICE_GAIN = 1.0
ASP_GAIN = 6.0
FRIC_GAIN = 8.0

BURST_FRAMES = {"labial": 1, "alveolar": 2, "velar": 3}

TRACKS = ("F1", "F2", "F3", "B1", "B2", "B3", "AV", "AH", "AF", "FC", "FB", "FY", "FNZ")


def _lfilter(b, a, x, zi):
    if _scipy_lfilter is not None:
        return _scipy_lfilter(b, a, x, zi=zi)
    # Transposed direct form II, second order.
    b0, b1, b2 = b
    _, a1, a2 = a
    z1, z2 = zi
    y = np.empty_like(x)
    for n, xn in enumerate(x):
        yn = b0 * xn + z1
        z1 = b1 * xn - a1 * yn + z2
        z2 = b2 * xn - a2 * yn
        y[n] = yn
    return y, np.array([z1, z2])


class Resonator:
    """Two-pole digital resonator (Klatt 1980). ``peak=True`` gives ~unity gain at the
    center frequency (used for the parallel frication branch); otherwise unity DC gain."""

    def __init__(self, sr: int, peak: bool = False):
        self.sr = sr
        self.peak = peak
        self.zi = np.zeros(2)

    def __call__(self, x: np.ndarray, freq: float, bw: float) -> np.ndarray:
        if freq >= 0.48 * self.sr:
            return x
        r = math.exp(-math.pi * bw / self.sr)
        c = -r * r
        b = 2 * r * math.cos(2 * math.pi * freq / self.sr)
        if self.peak:
            g = (1 - r * r) / 2
            num = (g, 0.0, -g)
        else:
            num = (1 - b - c, 0.0, 0.0)
        y, self.zi = _lfilter(num, (1.0, -b, -c), x, self.zi)
        return y


class Antiresonator(Resonator):
    """Two-zero filter: the inverse of a unity-DC-gain resonator (nasal zero)."""

    def __call__(self, x: np.ndarray, freq: float, bw: float) -> np.ndarray:
        r = math.exp(-math.pi * bw / self.sr)
        c = -r * r
        b = 2 * r * math.cos(2 * math.pi * freq / self.sr)
        a = 1 - b - c
        y, self.zi = _lfilter((1 / a, -b / a, -c / a), (1.0, 0.0, 0.0), x, self.zi)
        return y


def _frame_targets(utt: Utterance) -> dict[str, np.ndarray]:
    """Fill per-frame target values for every parameter track."""
    segs = utt.segments
    inv = utt.phones or PHONES
    n = sum(s.frames for s in segs)
    t = {k: np.zeros(n) for k in TRACKS}
    for k in ("F1", "F2", "F3"):
        t[k][:] = np.nan  # silence frames take formants from their neighbours
    for k in ("FC", "FB", "FY"):
        t[k][:] = np.nan  # noise-free frames hold the nearest noise spectrum
    t["FNZ"][:] = FNP

    def next_sonorant(i: int) -> Phone | None:
        for s in segs[i + 1:]:
            p = inv[s.phone]
            if p.kind == SIL:
                return None
            if p.is_sonorant:
                return p
            if p.kind != ASP:
                return None
        return None

    pos = 0
    for i, seg in enumerate(segs):
        p = inv[seg.phone]
        sl = slice(pos, pos + seg.frames)
        m = seg.frames
        pos += m
        nxt = next_sonorant(i)

        formants = SCHWA if seg.phone == "AH" and seg.stress == 0 else p.formants
        bws = (60.0, 90.0, 150.0)
        av = ah = af = 0.0
        fric = None

        if p.kind == SIL:
            continue
        if p.is_vowel:
            av = 1.0 if seg.stress != 0 else 0.8
            ah = 0.03  # a little breathiness
        elif p.kind in (GLIDE, LIQUID):
            av, bws = 0.7, (70.0, 100.0, 160.0)
        elif p.kind == NASAL:
            av, bws = 0.6, (90.0, 250.0, 350.0)
            t["FNZ"][sl] = FNZ_NASAL
        elif p.kind == FRIC:
            fric = p.fric
            av = 0.35 if p.voiced else 0.0
            # Voicing weakens frication, but /v/ is already faint: without most of its
            # noise it turns into a liquid (vase -> "lace"). (Boosting /dh/ too makes it /z/.)
            af = fric[2] * ((0.9 if p.name == "V" else 0.4) if p.voiced else 1.0)
        elif p.kind == ASP:
            formants = nxt.formants if nxt else SCHWA
            ah = 0.45 if seg.phone == "HH" else 0.35
            bws = (250.0, 150.0, 200.0)

        if p.kind == STOP or p.kind == AFFR:
            # Closure, then a release (burst for stops, frication for affricates).
            if p.kind == AFFR:
                frac = 0.6 if seg.release_frac is None else seg.release_frac
                release = max(1, round(m * frac))
            else:  # burst length grows from lips to velum (~5, 10, 15 ms)
                release = min(BURST_FRAMES[p.place], max(1, m // 3))
            closure = slice(sl.start, sl.stop - release)
            rel = slice(sl.stop - release, sl.stop)
            locus = (200.0, *p.formants[1:]) if p.voiced else p.formants
            if p.place == "velar" and nxt is not None:
                # Velar F2 onset follows the vowel (locus equation F2on = 0.72 F2v + 750 Hz)
                # with F3 just above it, the "velar pinch"; a high fixed F3 that falls into
                # the vowel is the alveolar pattern (garden -> "Dardan").
                onset = 0.72 * nxt.formants[1] + 750.0
                f2 = 2 * onset - nxt.formants[1]  # targets are smoothed: onset ~ midpoint
                locus = (locus[0], f2, f2 + 350.0)
            for k, v in zip(("F1", "F2", "F3"), locus):
                t[k][sl] = v
            t["B1"][sl], t["B2"][sl], t["B3"][sl] = 80.0, 120.0, 180.0
            t["AV"][closure] = 0.12 if p.voiced else 0.0  # voice bar
            if p.kind == AFFR:
                fc, fb, gain, bypass = p.fric
            else:
                fc, fb, gain, bypass = BURST[p.place]
                if p.place == "velar" and nxt is not None:
                    fc = float(np.clip(onset, 1500.0, 3000.0))
            gain *= (seg.release if seg.release is not None
                     else _release_strength(seg, segs[i + 1] if i + 1 < len(segs) else None, inv))
            t["AF"][rel] = gain * (0.5 if p.voiced else 1.0)
            t["AV"][rel] = 0.3 if p.voiced else 0.0
            t["FC"][rel], t["FB"][rel], t["FY"][rel] = fc, fb, bypass
            continue

        if seg.phone == "_asp" and i > 0 and inv[segs[i - 1].phone].kind in (STOP, AFFR) and nxt:
            # Aspiration is excited while the articulators move: formants glide from the
            # stop's locus to the vowel, so the place cue is heard in the noise.
            start = np.array(inv[segs[i - 1].phone].formants, dtype=float)
            frac = (np.arange(m) / m)[:, None]
            track = (1 - frac) * start + frac * np.array(formants)
            t["F1"][sl], t["F2"][sl], t["F3"][sl] = track.T
        elif p.end_formants:  # diphthong: glide from the onset to the offset target
            frac = np.clip((np.arange(m) / max(1, m - 1) - 0.25) / 0.6, 0, 1)[:, None]
            track = (1 - frac) * np.array(formants) + frac * np.array(p.end_formants)
            t["F1"][sl], t["F2"][sl], t["F3"][sl] = track.T
        else:
            t["F1"][sl], t["F2"][sl], t["F3"][sl] = formants
        t["B1"][sl], t["B2"][sl], t["B3"][sl] = bws
        t["AV"][sl], t["AH"][sl], t["AF"][sl] = av, ah, af
        if fric:
            t["FC"][sl], t["FB"][sl], t["FY"][sl] = fric[0], fric[1], fric[3]

    for k in ("F1", "F2", "F3"):
        t[k] = _fill_nan(t[k], default={"F1": 500.0, "F2": 1500.0, "F3": 2500.0}[k])
    for k, v in (("FC", 3000.0), ("FB", 2000.0), ("FY", 0.0)):
        t[k] = _fill_nearest(t[k], default=v)
    for k in ("B1", "B2", "B3"):
        t[k][t[k] == 0] = {"B1": 60.0, "B2": 90.0, "B3": 150.0}[k]
    return t


def _release_strength(seg, nxt_seg, inv=PHONES) -> float:
    """Inside a word, English stops are unreleased before another stop or a nasal
    ("doctor", "kicked"). Before a consonant across a word boundary they get a weak
    release: a full burst sounds like an extra onset, none at all loses the stop
    (short bottle -> "shore bottle")."""
    if seg.phone in ("CH", "JH") or nxt_seg is None:
        return 1.0
    nxt = inv[nxt_seg.phone]
    if nxt.kind in (SIL, ASP) or nxt.is_vowel:
        return 1.0
    if seg.word_final:
        return 0.3
    return 0.0 if nxt.kind in (STOP, AFFR, NASAL) else 1.0


def _fill_nan(x: np.ndarray, default: float) -> np.ndarray:
    ok = ~np.isnan(x)
    if not ok.any():
        return np.full_like(x, default)
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def _fill_nearest(x: np.ndarray, default: float) -> np.ndarray:
    ok = np.flatnonzero(~np.isnan(x))
    if not len(ok):
        return np.full_like(x, default)
    pos = np.clip(np.searchsorted(ok, np.arange(len(x))), 1, len(ok) - 1) if len(ok) > 1 else None
    if pos is None:
        return np.full_like(x, x[ok[0]])
    left, right = ok[pos - 1], ok[pos]
    idx = np.arange(len(x))
    return x[np.where(idx - left <= right - idx, left, right)]


def build_tracks(utt: Utterance) -> dict[str, np.ndarray]:
    t = _frame_targets(utt)
    fr = 1.0 / utt.frame_ms
    for k in ("F1", "F2", "F3", "B1", "B2", "B3", "FNZ"):
        t[k] = _smooth(t[k], sigma=14 * fr)  # ~14 ms: coarticulation / transitions
    # The noise spectrum changes abruptly (a 10 ms burst must reach its own spectrum).
    for k in ("AV", "AH", "AF", "FY", "FC", "FB"):
        t[k] = _smooth(t[k], sigma=4 * fr)
    t["F0"] = utt.f0
    return t


def _rosenberg(phase: np.ndarray, open_q: float = 0.40, close_q: float = 0.16) -> np.ndarray:
    """Rosenberg glottal flow pulse, one period per unit of phase."""
    g = np.zeros_like(phase)
    rise = phase < open_q
    fall = (phase >= open_q) & (phase < open_q + close_q)
    g[rise] = 0.5 * (1 - np.cos(np.pi * phase[rise] / open_q))
    g[fall] = np.cos(np.pi * (phase[fall] - open_q) / (2 * close_q))
    return g


def render(utt: Utterance, sample_rate: int = 16000, seed: int | None = 0) -> np.ndarray:
    tracks = build_tracks(utt)
    sr = sample_rate
    hop = sr * utt.frame_ms / 1000.0
    n_frames = len(tracks["F0"])
    n = int(round(n_frames * hop))
    rng = np.random.default_rng(seed)

    pos = np.arange(n)
    centers = (np.arange(n_frames) + 0.5) * hop
    up = {k: np.interp(pos, centers, v) for k, v in tracks.items() if k in ("F0", "AV", "AH", "AF", "FY")}

    # Voicing source: Rosenberg pulses with slight vibrato and jitter.
    time = pos / sr
    f0 = up["F0"] * (1 + 0.004 * np.sin(2 * np.pi * 5.2 * time))
    f0 *= 1 + 0.003 * _smooth(rng.standard_normal(n), sigma=sr * 0.01)
    phase = np.cumsum(f0 / sr) % 1.0
    glottal = _rosenberg(phase)
    # Differentiate (lip radiation) and normalize so level is independent of sample rate.
    source = np.diff(glottal, prepend=0.0) * (sr / 100.0)

    # Aspiration noise is amplitude-modulated by the glottal cycle when voicing.
    # Differentiated (+6 dB/oct) like the voice source: turbulence at an open glottis has
    # little low-frequency energy, so aspiration shows up in F2/F3, not as a murmur.
    noise_a = 1.4 * np.diff(rng.standard_normal(n + 1))
    breath = np.where(phase < 0.5, 1.0, 0.4)
    cascade_in = VOICE_GAIN * up["AV"] * source + ASP_GAIN * up["AH"] * noise_a * breath
    # Frication is also pulsed by the glottis when voicing is on (voiced fricatives).
    fric_mod = 1.0 - np.clip(up["AV"], 0, 1) * (1.0 - breath)
    frication = FRIC_GAIN * up["AF"] * fric_mod * rng.standard_normal(n)

    out = np.zeros(n)
    cascade = [Resonator(sr) for _ in range(5)]
    nasal_pole, nasal_zero = Resonator(sr), Antiresonator(sr)
    fric_res = Resonator(sr, peak=True)
    for f in range(n_frames):
        a, b = int(round(f * hop)), int(round((f + 1) * hop))
        if b <= a:
            continue
        x = cascade_in[a:b]
        x = nasal_pole(x, FNP, BNP)
        x = nasal_zero(x, tracks["FNZ"][f], BNZ)
        x = cascade[4](x, F5, B5)
        x = cascade[3](x, F4, B4)
        x = cascade[2](x, tracks["F3"][f], tracks["B3"][f])
        x = cascade[1](x, tracks["F2"][f], tracks["B2"][f])
        x = cascade[0](x, tracks["F1"][f], tracks["B1"][f])
        fx = frication[a:b]
        y = fric_res(fx, tracks["FC"][f], tracks["FB"][f]) + up["FY"][a:b] * fx
        out[a:b] = x + y

    out = _highpass(out, sr, 60.0)
    peak = np.max(np.abs(out)) if n else 0.0
    if peak > 0:
        out *= 0.9 / peak
    return out.astype(np.float32)


def _highpass(x: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    """One-pole DC-blocking high-pass filter."""
    r = math.exp(-2 * math.pi * cutoff / sr)
    if _scipy_lfilter is not None:
        return _scipy_lfilter([1.0, -1.0], [1.0, -r], x)
    y = np.empty_like(x)
    prev_x = prev_y = 0.0
    for i, xi in enumerate(x):
        prev_y = xi - prev_x + r * prev_y
        prev_x = xi
        y[i] = prev_y
    return y
