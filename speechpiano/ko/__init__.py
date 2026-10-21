"""Korean front end: text normalization, rule-based G2P and the phone inventory."""
from __future__ import annotations

from .g2p import KoreanG2P
from .normalize import normalize

__all__ = ["KoreanG2P", "normalize", "text_to_phrases"]


def text_to_phrases(text: str, g2p: KoreanG2P | None = None):
    """Text -> [([(word, pron)], punct)], the same shape as the English front end's
    ``neural.symbols.text_to_phrases``."""
    g2p = g2p or KoreanG2P()
    out = []
    for p in normalize(text):
        prons = g2p.phrase(p.words)
        words = [(w, pron) for w, pron in zip(p.words, prons) if pron]
        if words:
            out.append((words, p.punct))
    return out
