"""Text normalization: raw text -> phrases of pronounceable words.

Expands numbers, currency, percentages, common abbreviations and acronyms, and
splits the text into phrases at punctuation so prosody can shape each one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
SCALES = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")]

ABBREVIATIONS = {
    "mr": "mister", "mrs": "missus", "ms": "miz", "dr": "doctor", "st": "saint",
    "jr": "junior", "sr": "senior", "vs": "versus", "etc": "et cetera", "prof": "professor",
    "mt": "mount", "ave": "avenue", "no": "number",
}
# Abbreviations that are only expanded when followed by a period.
_NEEDS_PERIOD = {"no", "st"}

_IRREGULAR_ORDINALS = {"one": "first", "two": "second", "three": "third", "five": "fifth",
                       "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}

LETTER_PREFIX = "#"  # marks a word that should be spelled as a letter name

_TOKEN_RE = re.compile(
    # Commas are thousands separators only when followed by exactly three digits, so
    # "in 1984, we" keeps its year reading and its phrase break.
    r"(?P<num>[$£€]?-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?(?:%|st|nd|rd|th)?)"
    r"|(?P<word>[A-Za-z]+(?:['’][A-Za-z]+)*)"
    r"|(?P<punct>[.,;:!?]+)"
)


@dataclass
class Phrase:
    words: list[str] = field(default_factory=list)
    punct: str = ""  # one of "", ".", ",", "?", "!", ";", ":"


def number_to_words(n: int) -> list[str]:
    if n < 0:
        return ["minus"] + number_to_words(-n)
    if n < 20:
        return [ONES[n]]
    if n < 100:
        tens, ones = divmod(n, 10)
        return [TENS[tens]] + ([ONES[ones]] if ones else [])
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return [ONES[hundreds], "hundred"] + (number_to_words(rest) if rest else [])
    for value, name in SCALES:
        if n >= value:
            high, rest = divmod(n, value)
            return number_to_words(high) + [name] + (number_to_words(rest) if rest else [])
    raise AssertionError("unreachable")


def year_to_words(n: int) -> list[str]:
    """1984 -> nineteen eighty four; 2005 -> two thousand five."""
    high, low = divmod(n, 100)
    if 2000 <= n < 2010 or n % 1000 == 0:
        return number_to_words(n)
    if low == 0:
        return number_to_words(high) + ["hundred"]
    if low < 10:
        return number_to_words(high) + ["oh"] + number_to_words(low)
    return number_to_words(high) + number_to_words(low)


def ordinal_words(n: int) -> list[str]:
    words = number_to_words(n)
    last = words[-1]
    if last in _IRREGULAR_ORDINALS:
        words[-1] = _IRREGULAR_ORDINALS[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return words


def _expand_number(tok: str) -> list[str]:
    currency = {"$": "dollars", "£": "pounds", "€": "euros"}.get(tok[0])
    if currency:
        tok = tok[1:]
    percent = tok.endswith("%")
    tok = tok.rstrip("%")
    suffix = tok[-2:] if tok[-2:] in ("st", "nd", "rd", "th") else ""
    if suffix:
        tok = tok[:-2]
    had_comma = "," in tok
    tok = tok.replace(",", "")
    whole, _, frac = tok.partition(".")
    n = int(whole)

    if suffix:
        return ordinal_words(n)
    if currency:
        words = number_to_words(n) + [currency if n != 1 else currency[:-1]]
        if frac:
            cents = int((frac + "0")[:2])
            if cents:
                words += ["and"] + number_to_words(cents) + ["cents" if cents != 1 else "cent"]
        return words
    looks_like_year = not (frac or percent or had_comma) and 1100 <= n <= 2099
    words = year_to_words(n) if looks_like_year else number_to_words(n)
    if frac:
        words += ["point"] + [ONES[int(d)] for d in frac]
    if percent:
        words.append("percent")
    return words


def _is_acronym(word: str) -> bool:
    if len(word) < 2 or not word.isupper():
        return False
    return len(word) <= 3 or not re.search(r"[AEIOUY]", word)


def normalize(text: str, known_word=lambda w: False) -> list[Phrase]:
    """Split text into phrases of lowercase words.

    ``known_word`` lets the caller (the lexicon) veto acronym spelling for words it
    knows, e.g. "IT" vs "it".
    """
    tokens = [(m.lastgroup, m.group()) for m in _TOKEN_RE.finditer(text)]
    phrases: list[Phrase] = []
    current = Phrase()
    i = 0
    while i < len(tokens):
        kind, tok = tokens[i]
        if kind == "num":
            current.words.extend(_expand_number(tok))
        elif kind == "word":
            word = tok.replace("’", "'")
            lower = word.lower()
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            followed_by_period = nxt is not None and nxt[0] == "punct" and nxt[1].startswith(".")
            if lower in ABBREVIATIONS and (followed_by_period or lower not in _NEEDS_PERIOD):
                current.words.extend(ABBREVIATIONS[lower].split())
                if followed_by_period and nxt[1] == ".":
                    # Treat the abbreviation's period as part of the word, unless it ends the text.
                    if i + 2 < len(tokens):
                        i += 1
            elif _is_acronym(word) and not known_word(lower):
                current.words.extend(LETTER_PREFIX + c.lower() for c in word)
            elif len(word) == 1 and word.isalpha() and lower not in ("a", "i"):
                current.words.append(LETTER_PREFIX + lower)
            else:
                current.words.append(lower.replace("'", ""))
        else:  # punctuation ends a phrase
            mark = tok[-1] if tok[-1] in "?!" else tok[0]
            if current.words:
                current.punct = mark
                phrases.append(current)
                current = Phrase()
            elif phrases and mark in "?!":
                phrases[-1].punct = mark
        i += 1
    if current.words:
        phrases.append(current)
    return phrases
