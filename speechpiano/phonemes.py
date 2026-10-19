"""Phoneme inventory (ARPAbet) with acoustic targets for the formant synthesizer.

Formant values are adult-male targets after Klatt (1980) and Peterson & Barney (1952).
Durations are "inherent" and "minimum" durations in milliseconds after Klatt's
duration rules.
"""
from __future__ import annotations

from dataclasses import dataclass

VOWEL = "vowel"
DIPH = "diphthong"
STOP = "stop"
AFFR = "affricate"
FRIC = "fricative"
NASAL = "nasal"
LIQUID = "liquid"
GLIDE = "glide"
ASP = "aspirate"
SIL = "silence"

SONORANT_KINDS = {VOWEL, DIPH, NASAL, LIQUID, GLIDE}
VOWEL_KINDS = {VOWEL, DIPH}


@dataclass(frozen=True)
class Phone:
    name: str
    kind: str
    voiced: bool
    formants: tuple[float, float, float]
    dur: float
    min_dur: float
    end_formants: tuple[float, float, float] | None = None  # diphthong glide target
    place: str | None = None  # stops / affricates
    fric: tuple[float, float, float, float] | None = None  # (center Hz, bw Hz, gain, bypass)

    @property
    def is_vowel(self) -> bool:
        return self.kind in VOWEL_KINDS

    @property
    def is_sonorant(self) -> bool:
        return self.kind in SONORANT_KINDS


def _v(name, f, dur, mind, end=None):
    return Phone(name, DIPH if end else VOWEL, True, f, dur, mind, end)


_S_FRIC = (5500.0, 1400.0, 1.0, 0.04)
_SH_FRIC = (2700.0, 900.0, 0.9, 0.08)
_F_FRIC = (4500.0, 4000.0, 0.15, 0.22)
_TH_FRIC = (5000.0, 3500.0, 0.15, 0.18)

_PHONE_LIST = [
    # Monophthongs
    _v("IY", (310, 2020, 2960), 155, 55),
    _v("IH", (400, 1800, 2570), 135, 40),
    _v("EH", (580, 1800, 2600), 150, 70),
    _v("AE", (680, 1700, 2430), 230, 80),
    _v("AA", (700, 1220, 2600), 240, 100),
    _v("AO", (600, 990, 2570), 240, 100),
    _v("UH", (450, 1100, 2350), 160, 60),
    _v("UW", (320, 950, 2250), 210, 70),
    _v("AH", (620, 1220, 2550), 140, 60),
    _v("ER", (470, 1270, 1540), 180, 80),
    # Diphthongs
    _v("EY", (480, 1720, 2520), 190, 70, (330, 2200, 2600)),
    _v("AY", (660, 1200, 2550), 250, 150, (400, 1880, 2500)),
    _v("AW", (640, 1230, 2550), 240, 100, (420, 940, 2350)),
    _v("OW", (540, 1100, 2300), 220, 80, (450, 900, 2300)),
    _v("OY", (550, 960, 2400), 280, 150, (360, 1820, 2450)),
    # Glides and liquids
    Phone("W", GLIDE, True, (290, 610, 2150), 80, 60),
    Phone("Y", GLIDE, True, (260, 2070, 3020), 80, 60),
    Phone("R", LIQUID, True, (310, 1060, 1380), 80, 60),
    Phone("L", LIQUID, True, (310, 1050, 2880), 80, 40),
    # Nasals
    Phone("M", NASAL, True, (270, 1100, 2150), 70, 50, place="labial"),
    Phone("N", NASAL, True, (270, 1500, 2550), 60, 35, place="alveolar"),
    Phone("NG", NASAL, True, (270, 2000, 2800), 95, 60, place="velar"),
    # Fricatives
    Phone("F", FRIC, False, (340, 1100, 2080), 100, 80, fric=_F_FRIC),
    Phone("V", FRIC, True, (220, 1100, 2080), 60, 40, fric=_F_FRIC),
    Phone("TH", FRIC, False, (320, 1290, 2540), 90, 60, fric=_TH_FRIC),
    Phone("DH", FRIC, True, (270, 1290, 2540), 50, 30, fric=_TH_FRIC),
    Phone("S", FRIC, False, (320, 1390, 2530), 105, 60, fric=_S_FRIC),
    Phone("Z", FRIC, True, (240, 1390, 2530), 75, 40, fric=_S_FRIC),
    Phone("SH", FRIC, False, (300, 1840, 2750), 105, 80, fric=_SH_FRIC),
    Phone("ZH", FRIC, True, (280, 1650, 2500), 70, 40, fric=_SH_FRIC),
    Phone("HH", ASP, False, (500, 1500, 2500), 80, 20),
    # Stops (formants are the place-of-articulation loci)
    Phone("P", STOP, False, (400, 1000, 2150), 85, 50, place="labial"),
    Phone("B", STOP, True, (200, 1000, 2150), 85, 60, place="labial"),
    Phone("T", STOP, False, (400, 1700, 2600), 75, 50, place="alveolar"),
    Phone("D", STOP, True, (200, 1700, 2600), 75, 50, place="alveolar"),
    Phone("K", STOP, False, (300, 1990, 2850), 80, 60, place="velar"),
    Phone("G", STOP, True, (200, 1990, 2850), 80, 60, place="velar"),
    # Affricates
    Phone("CH", AFFR, False, (350, 1800, 2820), 120, 80, place="post", fric=_SH_FRIC),
    Phone("JH", AFFR, True, (260, 1800, 2820), 100, 60, place="post", fric=_SH_FRIC),
    # Internal: silence and stop aspiration (VOT)
    Phone("pau", SIL, False, (500, 1500, 2500), 200, 0),
    Phone("_asp", ASP, False, (500, 1500, 2500), 50, 20),
]

PHONES: dict[str, Phone] = {p.name: p for p in _PHONE_LIST}

# Reduced (unstressed) vowel quality: central schwa.
SCHWA = (500.0, 1500.0, 2500.0)

# Burst spectra by place of articulation: (center Hz, bw Hz, gain, bypass)
BURST = {
    "labial": (1200.0, 2000.0, 0.25, 0.35),
    "alveolar": (4200.0, 1600.0, 1.2, 0.05),
    "velar": (2300.0, 800.0, 1.3, 0.05),
    "post": (2700.0, 900.0, 0.9, 0.08),
}


def lookup(name: str) -> Phone:
    try:
        return PHONES[name]
    except KeyError:
        raise ValueError(f"unknown phoneme: {name!r}") from None
