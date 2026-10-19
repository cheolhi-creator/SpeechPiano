"""Token inventory for the neural backend and the text -> token front end.

Tokens are ARPAbet phones (vowels keep their stress digit), phrase punctuation
(which absorbs pauses), an optional pause token between words, and utterance
start/end silence. Text goes through the same
normalizer and G2P as the formant synthesizer, so both backends read text identically.
"""
from __future__ import annotations

from ..g2p import G2P
from ..lexicon import Pron
from ..normalize import normalize
from ..phonemes import PHONES

PAD = "<pad>"
BOS, EOS = "^", "$"
SP = "sp"  # optional pause between words; ~1 frame when the speaker doesn't pause
PUNCT = [",", ".", "?", "!", ";", ":"]

_VOWELS = [p for p, ph in PHONES.items() if ph.is_vowel]
_CONSONANTS = [p for p, ph in PHONES.items() if not ph.is_vowel and p not in ("pau", "_asp")]
SYMBOLS = [PAD, BOS, EOS] + PUNCT + _CONSONANTS + [f"{v}{s}" for v in _VOWELS for s in "012"] + [SP]
SYMBOL_ID = {s: i for i, s in enumerate(SYMBOLS)}

Phrases = list[tuple[list[tuple[str, Pron]], str]]  # [([(word, pron)], punct)]


def phone_symbol(phone: str, stress: int) -> str:
    return f"{phone}{max(stress, 0)}" if PHONES[phone].is_vowel else phone


def text_to_phrases(text: str, g2p: G2P) -> Phrases:
    phrases = normalize(text, known_word=lambda w: w in g2p.lexicon)
    g2p.prefetch(w for p in phrases for w in p.words)  # batch the neural G2P
    out = []
    for p in phrases:
        words = [(w, pron) for w in p.words if (pron := g2p(w))]
        if words:
            out.append((words, p.punct))
    return out


def phrases_to_symbols(phrases: Phrases) -> list[str]:
    """The token layout shared by training and inference:
    ^ word sp word ... punct word sp word ... punct $  (the last phrase always ends
    in punctuation, '.' if the text had none)."""
    syms = [BOS]
    for pi, (words, punct) in enumerate(phrases):
        for wi, (_, pron) in enumerate(words):
            if wi > 0:
                syms.append(SP)
            syms += [phone_symbol(p, s) for p, s in pron]
        if punct or pi == len(phrases) - 1:
            syms.append(punct or ".")
    return syms + [EOS]


def text_to_symbols(text: str, g2p: G2P) -> list[str]:
    return phrases_to_symbols(text_to_phrases(text, g2p))


def make_g2p(cmudict_path=None) -> G2P:
    """The G2P used for both training and inference: built-in lexicon, then CMUdict,
    then letter-to-sound rules. Train and inference must use the same configuration."""
    from ..lexicon import Lexicon
    lex = Lexicon()
    if cmudict_path:
        lex.load_cmudict(cmudict_path)
    return G2P(lex)


def encode(symbols: list[str]) -> list[int]:
    return [SYMBOL_ID[s] for s in symbols]
