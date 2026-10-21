"""Prosody: phoneme durations and the pitch (F0) contour.

Durations follow a simplified version of Klatt's duration rules (inherent duration
scaled by stress, cluster and phrase-final factors). Pitch is a declining baseline
with "hat" accents on stressed syllables of content words and a terminal fall or
rise depending on punctuation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lexicon import Pron
from .phonemes import AFFR, FRIC, NASAL, PHONES, STOP, lookup

FUNCTION_WORDS = set("""
a an the of to and or but nor in on at for with by from as into onto upon is are was were
be been being am do does did have has had i you he she we they me him her us them my your
his our their its it this that these those can will would should could shall may might must
than then so if not""".split())

PAUSE_MS = {",": 180, ";": 260, ":": 260, ".": 380, "!": 380, "?": 380, "": 300}


@dataclass
class Segment:
    phone: str
    stress: int  # -1 for consonants / silence
    frames: int = 0
    accent: bool = False
    dur_ms: float = 0.0
    word_final: bool = False
    release: float | None = None  # burst strength override (0 = unreleased stop)
    release_frac: float | None = None  # affricate frication share of the segment (default 0.6)


@dataclass
class PhraseSpan:
    start: int  # first segment index
    end: int  # one past the last segment index (before the pause)
    punct: str


@dataclass
class Utterance:
    segments: list[Segment]
    phrases: list[PhraseSpan]
    f0: np.ndarray  # Hz per frame
    frame_ms: float
    phones: dict | None = None  # phone inventory for the synthesizer; None = English PHONES


def _postvocalic(rest: Pron, final_word: bool) -> float:
    """Klatt's rule: a vowel is longer before a voiced consonant than before a voiceless
    one in the same word, which is a main cue to the consonant's voicing. The effect is
    largest phrase-finally and about halved elsewhere."""
    if not rest:
        f = 1.2 if final_word else 1.0
    else:
        c = PHONES[rest[0][0]]
        if c.is_vowel:
            return 1.0
        if c.kind == NASAL:
            f = 0.85
        elif c.kind in (STOP, AFFR, FRIC):
            f = (1.6 if c.kind == FRIC else 1.2) if c.voiced else 0.7
        else:
            f = 1.0
    return f if final_word else 1.0 + 0.5 * (f - 1.0)


def _segment_durations(words: list[tuple[str, Pron]]) -> list[Segment]:
    only_function = all(w in FUNCTION_WORDS for w, _ in words)
    segs: list[Segment] = []
    for wi, (word, pron) in enumerate(words):
        is_function = word in FUNCTION_WORDS and not only_function
        for j, (ph, stress) in enumerate(pron):
            p = lookup(ph)
            if p.is_vowel:
                if is_function:
                    stress = 0
                dur = p.dur
                if stress == 0:
                    dur = max(p.min_dur, dur * 0.6)
                elif stress == 2:
                    dur *= 0.85
                dur *= _postvocalic(pron[j + 1:], final_word=wi == len(words) - 1)
            else:
                stress = -1
                dur = p.dur
                prev_cons = j > 0 and not PHONES[pron[j - 1][0]].is_vowel
                next_cons = j + 1 < len(pron) and not PHONES[pron[j + 1][0]].is_vowel
                if prev_cons or next_cons:
                    dur = max(p.min_dur, dur * 0.8)
                if is_function:
                    dur = max(p.min_dur, dur * 0.85)
            segs.append(Segment(ph, stress, accent=(stress == 1 and not is_function), dur_ms=dur,
                                word_final=j == len(pron) - 1))
    # Phrase-final lengthening: from the last vowel to the end of the phrase.
    last_vowel = max((i for i, s in enumerate(segs) if s.stress >= 0), default=None)
    if last_vowel is not None:
        for s in segs[last_vowel:]:
            s.dur_ms *= 1.4 if s.stress >= 0 else 1.2
    return segs


def _insert_aspiration(segs: list[Segment]) -> list[Segment]:
    """Voiceless stops get a burst of aspiration (voice onset time) before sonorants."""
    out: list[Segment] = []
    for i, s in enumerate(segs):
        out.append(s)
        p = PHONES[s.phone]
        nxt = PHONES[segs[i + 1].phone] if i + 1 < len(segs) else None
        if p.kind == STOP and not p.voiced and nxt is not None and nxt.is_sonorant:
            stressed_next = segs[i + 1].stress == 1
            out.append(Segment("_asp", -1, dur_ms=55.0 if stressed_next else 30.0))
    return out


def plan(phrases: list[tuple[list[tuple[str, Pron]], str]], *, rate: float = 1.0,
         pitch: float = 110.0, frame_ms: float = 5.0, expressiveness: float = 1.0) -> Utterance:
    """Build an utterance from ``[(words, punct)]`` where ``words = [(text, pron)]``."""
    segs: list[Segment] = [Segment("pau", -1, dur_ms=120.0)]
    spans: list[PhraseSpan] = []
    for words, punct in phrases:
        if not words:
            continue
        phrase_segs = _insert_aspiration(_segment_durations(words))
        start = len(segs)
        segs.extend(phrase_segs)
        spans.append(PhraseSpan(start, len(segs), punct))
        segs.append(Segment("pau", -1, dur_ms=PAUSE_MS.get(punct, 300)))
    segs[-1].dur_ms = max(segs[-1].dur_ms, 150.0)

    for s in segs:
        if s.phone != "pau":
            s.dur_ms /= rate
        s.frames = max(1, round(s.dur_ms / frame_ms))

    f0 = _pitch_contour(segs, spans, pitch, frame_ms, expressiveness)
    return Utterance(segs, spans, f0, frame_ms)


def _pitch_contour(segs: list[Segment], spans: list[PhraseSpan], base: float,
                   frame_ms: float, expressiveness: float) -> np.ndarray:
    starts = np.cumsum([0] + [s.frames for s in segs])
    total = int(starts[-1])
    f0 = np.full(total, base * 0.9)
    ms = lambda frames: frames * frame_ms  # noqa: E731
    fr = lambda milliseconds: int(round(milliseconds / frame_ms))  # noqa: E731

    for span in spans:
        a, b = int(starts[span.start]), int(starts[span.end])
        n = b - a
        question = span.punct == "?"
        hi, lo = (1.05, 0.95) if question else (1.10, 0.88)
        contour = base * np.linspace(hi, lo, n)

        accent_boost = (1.4 if span.punct == "!" else 1.0) * expressiveness
        hats = np.zeros(n)
        accents = [i for i in range(span.start, span.end) if segs[i].accent]
        for k, i in enumerate(accents):
            height = base * 0.22 * (0.8 ** k) * accent_boost
            on = int(starts[i]) - a - fr(20)
            off = int(starts[i + 1]) - a + fr(30)
            ramp = max(1, fr(40))
            t = np.arange(n)
            shape = np.clip(np.minimum((t - on) / ramp, (off - t) / ramp), 0, 1)
            hats = np.maximum(hats, height * shape)
        contour = contour + hats

        # Terminal contour over the tail of the phrase.
        last_vowel = max((i for i in range(span.start, span.end) if segs[i].stress >= 0), default=None)
        tail_start = int(starts[last_vowel]) - a if last_vowel is not None else max(0, n - fr(200))
        tail = np.arange(tail_start, n)
        if len(tail):
            w = (tail - tail_start + 1) / len(tail)
            if question:
                target = base * (1.0 + 0.45 * expressiveness)
            elif span.punct in (",", ";", ":"):
                target = base * 1.02
            else:
                target = base * 0.72
            contour[tail] = (1 - w) * contour[tail] + w * target
        f0[a:b] = contour
        # Hold pitch through the following pause so voicing restarts smoothly.
        f0[b:] = contour[-1]
    return _smooth(f0, sigma=fr(25) or 1)


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(x) < 2:
        return x
    radius = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(x, radius, mode="edge")
    return np.convolve(padded, k, mode="valid")
