"""Korean voice for the formant synthesizer: phone targets and prosody.

Vowel formants are adult-male Seoul Korean averages (after Yang 1996), rounded.
Stops and affricates keep the three-way laryngeal contrast with the cues Seoul
speakers use:

  lax        moderate aspiration (VOT ~45 ms) at a phrase start, voiced between
             sonorants (바다 -> [pada] ~ [pada] with a voiced d), low pitch on the vowel
  tense      no aspiration, a longer closure, raised pitch on the vowel
  aspirated  long aspiration (VOT ~85 ms), raised pitch on the vowel

Finals ㄱ ㄷ ㅂ are unreleased (closure only).

Prosody follows the Seoul intonation model (Jun 1993/2000): each word is an
accentual phrase with the tones L H ... L H, or H H ... L H when it starts with a
tense or aspirated consonant, ㅅ/ㅆ or ㅎ; a phrase ends in a fall (L%) or, for a
question, a rise (H%). Durations are roughly syllable-timed, with phrase-final
lengthening.
"""
from __future__ import annotations

import numpy as np

from ..phonemes import (AFFR, ASP, FRIC, GLIDE, LIQUID, NASAL, SIL, STOP, VOWEL, Phone)
from ..prosody import PAUSE_MS, PhraseSpan, Segment, Utterance, _smooth
from .phones import ASPIRATED, PHONES as KO, TENSE

_S_FRIC = (5000.0, 1600.0, 0.9, 0.05)
_C_FRIC = (3200.0, 1000.0, 0.9, 0.08)  # alveolo-palatal tɕ

FORMANT_PHONES: dict[str, Phone] = {p.name: p for p in [
    # vowels: (F1, F2, F3), inherent / minimum duration in ms
    Phone("i", VOWEL, True, (290, 2250, 2950), 110, 55),
    Phone("e", VOWEL, True, (450, 1900, 2550), 115, 60),
    Phone("a", VOWEL, True, (750, 1300, 2450), 130, 70),
    Phone("eo", VOWEL, True, (560, 1120, 2600), 120, 60),
    Phone("o", VOWEL, True, (380, 730, 2350), 120, 60),
    Phone("u", VOWEL, True, (340, 1050, 2300), 115, 55),
    Phone("eu", VOWEL, True, (360, 1420, 2450), 105, 50),
    # glides
    Phone("j", GLIDE, True, (270, 2150, 3000), 45, 30),
    Phone("w", GLIDE, True, (300, 650, 2200), 45, 30),
    Phone("wg", GLIDE, True, (330, 1350, 2400), 45, 30),
    # stops: lax (voiceless / voiced allophone), tense, aspirated, unreleased final
    Phone("p", STOP, False, (400, 1000, 2150), 65, 45, place="labial"),
    Phone("b", STOP, True, (200, 1000, 2150), 45, 30, place="labial"),
    Phone("pp", STOP, False, (400, 1000, 2150), 115, 80, place="labial"),
    Phone("ph", STOP, False, (400, 1000, 2150), 95, 70, place="labial"),
    Phone("p_", STOP, False, (400, 1000, 2150), 70, 50, place="labial"),
    Phone("t", STOP, False, (400, 1700, 2600), 60, 40, place="alveolar"),
    Phone("d", STOP, True, (200, 1700, 2600), 40, 30, place="alveolar"),
    Phone("tt", STOP, False, (400, 1700, 2600), 110, 80, place="alveolar"),
    Phone("th", STOP, False, (400, 1700, 2600), 90, 70, place="alveolar"),
    Phone("t_", STOP, False, (400, 1700, 2600), 65, 45, place="alveolar"),
    Phone("k", STOP, False, (300, 1990, 2850), 65, 45, place="velar"),
    Phone("g", STOP, True, (200, 1990, 2850), 45, 30, place="velar"),
    Phone("kk", STOP, False, (300, 1990, 2850), 115, 80, place="velar"),
    Phone("kh", STOP, False, (300, 1990, 2850), 95, 70, place="velar"),
    Phone("k_", STOP, False, (300, 1990, 2850), 70, 50, place="velar"),
    # affricates (tɕ series) with a voiced lax allophone
    Phone("c", AFFR, False, (300, 2100, 2900), 90, 60, place="palatal", fric=_C_FRIC),
    Phone("dz", AFFR, True, (260, 2100, 2900), 70, 45, place="palatal", fric=_C_FRIC),
    Phone("cc", AFFR, False, (300, 2100, 2900), 125, 85, place="palatal", fric=_C_FRIC),
    Phone("ch", AFFR, False, (300, 2100, 2900), 120, 85, place="palatal", fric=_C_FRIC),
    # fricatives: lax s is short and breathy, tense ss long and strong
    Phone("s", FRIC, False, (320, 1450, 2550), 85, 55, fric=_S_FRIC),
    Phone("ss", FRIC, False, (320, 1450, 2550), 130, 90, fric=(5200.0, 1400.0, 1.15, 0.05)),
    Phone("h", ASP, False, (500, 1500, 2500), 65, 30),
    # sonorants
    Phone("m", NASAL, True, (270, 1100, 2150), 70, 45, place="labial"),
    Phone("n", NASAL, True, (270, 1500, 2550), 65, 40, place="alveolar"),
    Phone("ng", NASAL, True, (270, 2000, 2800), 85, 55, place="velar"),
    Phone("l", LIQUID, True, (330, 1700, 2750), 75, 45),  # clear l, never English dark l
    Phone("r", STOP, True, (300, 1700, 2650), 18, 12, place="alveolar"),  # tap: one brief voiced contact
    # internal
    Phone("pau", SIL, False, (500, 1500, 2500), 200, 0),
    Phone("_asp", ASP, False, (500, 1500, 2500), 50, 20),
]}

def _velar_nasal(vowel: Phone, after: Phone | None = None) -> Phone:
    """ㅇ after a given vowel (and before ``after``, between vowels: 종이). The velar cue is the "velar pinch": F2 at the closure
    follows the vowel (locus equation F2 = 0.72 F2v + 750 Hz, as the synthesizer uses
    for velar stops) with F3 just above it; a fixed high F3 sounds like ㄴ (시청 -> 시천)."""
    f2v = vowel.formants[1] if after is None else (vowel.formants[1] + after.formants[1]) / 2
    f2 = 0.72 * f2v + 750.0
    name = f"ng_{vowel.name}" + (f"_{after.name}" if after is not None else "")
    return Phone(name, NASAL, True, (270, f2, f2 + 350.0), 85, 55, place="velar")


_VOWELS = [p for p in FORMANT_PHONES.values() if p.is_vowel]
for _v in _VOWELS:
    FORMANT_PHONES[f"ng_{_v.name}"] = _velar_nasal(_v)
    for _w in _VOWELS:
        FORMANT_PHONES[f"ng_{_v.name}_{_w.name}"] = _velar_nasal(_v, _w)
# Affricate frication share: Korean tɕ has a short frication (lax ~35%, tense ~25%,
# aspirated ~40% plus aspiration); the English-style 60% default sounds like ㅅ.
_AFFR_FRAC = {"c": 0.35, "dz": 0.35, "cc": 0.25, "ch": 0.4}

_VOICED_LAX = {"p": "b", "t": "d", "k": "g", "c": "dz"}
_ASP_MS = {"lax": 45.0, ASPIRATED: 85.0, "s": 25.0}
# Onsets that start an accentual phrase high (H H ... L H).
_HIGH_ONSET = {p for p, ph in KO.items() if ph.series in (TENSE, ASPIRATED)} | {"s", "ss", "h"}


def _syllables(pron) -> list[list[int]]:
    """Group a word's phone indices into syllables: (onset) (glide) vowel (final). A
    consonant before a vowel or glide starts the next syllable; otherwise it is a final."""
    sylls: list[list[int]] = []
    cur: list[int] = []
    for i, (p, _) in enumerate(pron):
        if KO[p].is_vowel:
            sylls.append(cur + [i])
            cur = []
        elif sylls and not cur and not _starts_syllable(pron, i):
            sylls[-1].append(i)
        else:
            cur.append(i)
    if cur:
        if sylls:
            sylls[-1].extend(cur)
        else:
            sylls.append(cur)
    return sylls


def _starts_syllable(pron, i) -> bool:
    if KO[pron[i][0]].kind == "glide":
        return True
    if i + 1 == len(pron):
        return False
    nxt = KO[pron[i + 1][0]]
    return nxt.is_vowel or nxt.kind == "glide"


def _word_segments(pron, prev_sonorant: bool, phrase_final: bool) -> tuple[list[Segment], list[int], bool]:
    """Segments for one word, the index of each syllable's vowel among them, and whether
    the word ends in a sonorant. Lax stops are voiced after a sonorant inside the word
    (바다 -> [pada] with a voiced d) but not at its start: each word is an accentual
    phrase, and phrase-initial lax stops are voiceless and lightly aspirated."""
    segs: list[Segment] = []
    vowel_idx: list[int] = []
    prev_vowel = None
    sylls = _syllables(pron)
    for si, syl in enumerate(sylls):
        last_syll = phrase_final and si == len(sylls) - 1
        for i in syl:
            name = pron[i][0]
            ph = KO[name]
            nxt = KO[pron[i + 1][0]] if i + 1 < len(pron) else None
            before_sonorant = nxt is not None and (nxt.is_vowel or nxt.kind == "glide")
            synth_name = name
            asp = 0.0
            release = None
            if ph.unreleased or name == "r":
                release = 0.0
            elif ph.series == "lax" and ph.kind in ("stop", "affricate"):
                if prev_sonorant:
                    synth_name = _VOICED_LAX[name]
                elif before_sonorant:
                    asp = _ASP_MS["lax"]
            elif ph.series == ASPIRATED and before_sonorant:
                asp = _ASP_MS[ASPIRATED]
            elif name == "s" and before_sonorant:
                asp = _ASP_MS["s"]
            elif name == "ng" and prev_vowel is not None:
                synth_name = f"ng_{prev_vowel}" + (f"_{pron[i + 1][0]}" if nxt is not None and nxt.is_vowel else "")
            fp = FORMANT_PHONES[synth_name]
            dur = fp.dur
            if name == "h" and prev_sonorant:
                dur *= 0.45  # ㅎ weakens between sonorants (전화, 은행): a short breathy [ɦ]
            if fp.is_vowel and last_syll:
                dur *= 1.5
            elif last_syll:
                dur *= 1.2
            if fp.is_vowel:
                vowel_idx.append(len(segs))
            segs.append(Segment(synth_name, 0 if fp.is_vowel else -1, dur_ms=dur, release=release,
                                word_final=i == len(pron) - 1, release_frac=_AFFR_FRAC.get(synth_name)))
            if asp:
                segs.append(Segment("_asp", -1, dur_ms=asp))
            prev_sonorant = ph.kind in ("vowel", "glide", "nasal", "liquid")
            prev_vowel = name if ph.is_vowel else None
    return segs, vowel_idx, prev_sonorant


def _ap_targets(n: int, high_start: bool, final_ap: bool, punct: str) -> list[float]:
    """Tone level per syllable of one accentual phrase (1.0 = speaker baseline)."""
    L, H = 0.9, 1.12
    if n == 1:
        tones = [H if high_start else L]
    elif n == 2:
        tones = [H if high_start else L, H]
    elif n == 3:
        tones = [H if high_start else L, H, H]
    else:
        tones = [H if high_start else L, H] + [None] * (n - 4) + [L, H]
        known = [(i, t) for i, t in enumerate(tones) if t is not None]
        xs, ys = zip(*known)
        tones = list(np.interp(range(n), xs, ys))
    if final_ap:  # the intonation phrase's boundary tone replaces the AP-final H
        if punct == "?":
            tones[-1] = 1.35
        elif punct in (",", ";", ":"):
            tones[-1] = 1.05
        else:
            tones[-1] = 0.75
    return tones


def plan(phrases, *, rate: float = 1.0, pitch: float = 110.0, frame_ms: float = 5.0,
         expressiveness: float = 1.0) -> Utterance:
    """Korean ``[(words, punct)]`` (from ``ko.text_to_phrases``) -> Utterance."""
    segs: list[Segment] = [Segment("pau", -1, dur_ms=120.0)]
    spans: list[PhraseSpan] = []
    anchors: list[tuple[int, float]] = []  # (segment index of a vowel, pitch factor)
    for words, punct in phrases:
        if not words:
            continue
        start = len(segs)
        n_words = len(words)
        for wi, (_, pron) in enumerate(words):
            if not pron:
                continue
            final_word = wi == n_words - 1
            word_segs, vowels, _ = _word_segments(pron, False, final_word)
            first = pron[0][0]
            tones = _ap_targets(len(vowels), first in _HIGH_ONSET, final_word, punct)
            # Declination across the phrase.
            decl = 1.05 - 0.12 * wi / max(1, n_words - 1)
            base_idx = len(segs)
            onset_raise = {}
            for k, v in enumerate(vowels):
                prev = word_segs[v - 1].phone if v > 0 else None
                if prev == "_asp" and v > 1:
                    prev = word_segs[v - 2].phone
                raise_ = 1.06 if prev in _HIGH_ONSET else 1.0
                onset_raise[k] = raise_
            for k, v in enumerate(vowels):
                level = 1.0 + (tones[k] - 1.0) * expressiveness
                anchors.append((base_idx + v, level * decl * onset_raise[k]))
            segs.extend(word_segs)
        spans.append(PhraseSpan(start, len(segs), punct))
        segs.append(Segment("pau", -1, dur_ms=PAUSE_MS.get(punct, 300)))
    segs[-1].dur_ms = max(segs[-1].dur_ms, 150.0)

    for s in segs:
        if s.phone != "pau":
            s.dur_ms /= rate
        s.frames = max(1, round(s.dur_ms / frame_ms))

    starts = np.cumsum([0] + [s.frames for s in segs])
    total = int(starts[-1])
    if anchors:
        xs = [(starts[i] + starts[i + 1]) / 2 for i, _ in anchors]
        ys = [pitch * f for _, f in anchors]
        f0 = np.interp(np.arange(total), xs, ys)
    else:
        f0 = np.full(total, pitch)
    f0 = _smooth(f0, sigma=max(1, round(20 / frame_ms)))
    return Utterance(segs, spans, f0, frame_ms, phones=FORMANT_PHONES)
