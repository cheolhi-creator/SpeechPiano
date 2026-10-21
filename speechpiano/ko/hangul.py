"""Hangul syllables <-> (initial, medial, final) jamo, by Unicode arithmetic.

Jamo are the compatibility letters (ㄱ, ㅏ, ...); a missing final is "".
"""
from __future__ import annotations

INITIALS = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
MEDIALS = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
FINALS = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")

_BASE, _LAST = 0xAC00, 0xD7A3
_INITIAL_ID = {c: i for i, c in enumerate(INITIALS)}
_MEDIAL_ID = {c: i for i, c in enumerate(MEDIALS)}
_FINAL_ID = {c: i for i, c in enumerate(FINALS)}


def is_syllable(ch: str) -> bool:
    return len(ch) == 1 and _BASE <= ord(ch) <= _LAST


def decompose(ch: str) -> list[str]:
    """'각' -> ['ㄱ', 'ㅏ', 'ㄱ']; '가' -> ['ㄱ', 'ㅏ', '']."""
    i = ord(ch) - _BASE
    initial, rest = divmod(i, 588)
    medial, final = divmod(rest, 28)
    return [INITIALS[initial], MEDIALS[medial], FINALS[final]]


def compose(initial: str, medial: str, final: str = "") -> str:
    return chr(_BASE + _INITIAL_ID[initial] * 588 + _MEDIAL_ID[medial] * 28 + _FINAL_ID[final])


def syllables(word: str) -> list[list[str]]:
    """Decompose every Hangul syllable of ``word``; other characters are dropped."""
    return [decompose(c) for c in word if is_syllable(c)]


def join(sylls: list[list[str]]) -> str:
    return "".join(compose(*s) for s in sylls)
