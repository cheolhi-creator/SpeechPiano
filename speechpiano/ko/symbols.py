"""Token inventory for a Korean neural voice: the same layout as the English
``neural.symbols`` (^ word sp word ... punct $), with Korean phones and no stress digits.
"""
from __future__ import annotations

from ..neural.symbols import BOS, EOS, PAD, PUNCT, SP
from . import text_to_phrases
from .g2p import KoreanG2P
from .phones import PHONES

SYMBOLS = [PAD, BOS, EOS] + PUNCT + list(PHONES) + [SP]
SYMBOL_ID = {s: i for i, s in enumerate(SYMBOLS)}


def phrases_to_symbols(phrases) -> list[str]:
    syms = [BOS]
    for pi, (words, punct) in enumerate(phrases):
        for wi, (_, pron) in enumerate(words):
            if wi > 0:
                syms.append(SP)
            syms += [p for p, _ in pron]
        if punct or pi == len(phrases) - 1:
            syms.append(punct or ".")
    return syms + [EOS]


def text_to_symbols(text: str, g2p: KoreanG2P | None = None) -> list[str]:
    return phrases_to_symbols(text_to_phrases(text, g2p))


def encode(symbols: list[str]) -> list[int]:
    return [SYMBOL_ID[s] for s in symbols]
