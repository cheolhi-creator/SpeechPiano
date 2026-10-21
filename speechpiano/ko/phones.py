"""Korean phone inventory (Seoul standard), as pronounced after the G2P's sound rules.

Names are ASCII so they can sit in symbol tables and test files; ``IPA`` gives each
phone's IPA. Stops and affricates come in three laryngeal series: lax (k), tense (kk)
and aspirated (kh). Finals are unreleased (k_, t_, p_). ㅐ/ㅔ are merged to e, as in
the speech of most Seoul speakers.
"""
from __future__ import annotations

from dataclasses import dataclass

VOWEL, GLIDE, STOP, AFFR, FRIC, NASAL, LIQUID, ASP = (
    "vowel", "glide", "stop", "affricate", "fricative", "nasal", "liquid", "aspirate")
LAX, TENSE, ASPIRATED = "lax", "tense", "aspirated"


@dataclass(frozen=True)
class KoPhone:
    name: str
    ipa: str
    kind: str
    place: str | None = None
    series: str | None = None  # lax / tense / aspirated for obstruents
    unreleased: bool = False

    @property
    def is_vowel(self) -> bool:
        return self.kind == VOWEL


_LIST = [
    KoPhone("p", "p", STOP, "labial", LAX),
    KoPhone("pp", "p͈", STOP, "labial", TENSE),
    KoPhone("ph", "pʰ", STOP, "labial", ASPIRATED),
    KoPhone("t", "t", STOP, "alveolar", LAX),
    KoPhone("tt", "t͈", STOP, "alveolar", TENSE),
    KoPhone("th", "tʰ", STOP, "alveolar", ASPIRATED),
    KoPhone("k", "k", STOP, "velar", LAX),
    KoPhone("kk", "k͈", STOP, "velar", TENSE),
    KoPhone("kh", "kʰ", STOP, "velar", ASPIRATED),
    KoPhone("c", "tɕ", AFFR, "palatal", LAX),
    KoPhone("cc", "t͈ɕ", AFFR, "palatal", TENSE),
    KoPhone("ch", "tɕʰ", AFFR, "palatal", ASPIRATED),
    KoPhone("s", "s", FRIC, "alveolar", LAX),
    KoPhone("ss", "s͈", FRIC, "alveolar", TENSE),
    KoPhone("h", "h", ASP, "glottal"),
    KoPhone("p_", "p̚", STOP, "labial", unreleased=True),
    KoPhone("t_", "t̚", STOP, "alveolar", unreleased=True),
    KoPhone("k_", "k̚", STOP, "velar", unreleased=True),
    KoPhone("m", "m", NASAL, "labial"),
    KoPhone("n", "n", NASAL, "alveolar"),
    KoPhone("ng", "ŋ", NASAL, "velar"),
    KoPhone("l", "l", LIQUID, "alveolar"),  # final ㄹ and ㄹㄹ
    KoPhone("r", "ɾ", LIQUID, "alveolar"),  # initial ㄹ between vowels
    KoPhone("j", "j", GLIDE, "palatal"),
    KoPhone("w", "w", GLIDE, "labial"),
    KoPhone("wg", "ɰ", GLIDE, "velar"),  # the glide of ㅢ
    KoPhone("i", "i", VOWEL),
    KoPhone("e", "e", VOWEL),
    KoPhone("a", "a", VOWEL),
    KoPhone("eo", "ʌ", VOWEL),
    KoPhone("o", "o", VOWEL),
    KoPhone("u", "u", VOWEL),
    KoPhone("eu", "ɯ", VOWEL),
]
PHONES: dict[str, KoPhone] = {p.name: p for p in _LIST}
IPA = {p.name: p.ipa for p in _LIST}

# Initial consonant letter -> phone (ㅇ is silent; ㄹ is r here, l after a final ㄹ).
INITIAL_PHONE = {
    "ㄱ": "k", "ㄲ": "kk", "ㅋ": "kh", "ㄷ": "t", "ㄸ": "tt", "ㅌ": "th",
    "ㅂ": "p", "ㅃ": "pp", "ㅍ": "ph", "ㅈ": "c", "ㅉ": "cc", "ㅊ": "ch",
    "ㅅ": "s", "ㅆ": "ss", "ㅎ": "h", "ㄴ": "n", "ㅁ": "m", "ㄹ": "r", "ㅇ": None,
}
# The seven finals left after neutralization.
FINAL_PHONE = {"ㄱ": "k_", "ㄷ": "t_", "ㅂ": "p_", "ㄴ": "n", "ㅁ": "m", "ㅇ": "ng", "ㄹ": "l"}
# Vowel letter -> (glide or None, vowel).
MEDIAL_PHONES = {
    "ㅏ": (None, "a"), "ㅐ": (None, "e"), "ㅑ": ("j", "a"), "ㅒ": ("j", "e"),
    "ㅓ": (None, "eo"), "ㅔ": (None, "e"), "ㅕ": ("j", "eo"), "ㅖ": ("j", "e"),
    "ㅗ": (None, "o"), "ㅘ": ("w", "a"), "ㅙ": ("w", "e"), "ㅚ": ("w", "e"),
    "ㅛ": ("j", "o"), "ㅜ": (None, "u"), "ㅝ": ("w", "eo"), "ㅞ": ("w", "e"),
    "ㅟ": ("w", "i"), "ㅠ": ("j", "u"), "ㅡ": (None, "eu"), "ㅢ": ("wg", "i"),
    "ㅣ": (None, "i"),
}
