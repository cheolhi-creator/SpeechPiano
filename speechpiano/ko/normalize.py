"""Korean text normalization: raw text -> phrases of Hangul words (eojeol).

Numbers are read in Sino-Korean (일, 이, 삼) unless a native counter follows
(세 개, 두 시, 스무 살); phone numbers are read digit by digit; Latin letters are
spelled with their Korean names (TV -> 티브이). Text is split into phrases at
punctuation, as in the English normalizer.
"""
from __future__ import annotations

import re

from ..normalize import Phrase

SINO = ["영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
_SINO_UNITS = ["", "십", "백", "천"]
_SINO_BIG = ["", "만", "억", "조", "경"]
NATIVE_ONES = ["", "하나", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉"]
NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
# Forms used before a counter: 한 개, 두 시, 스무 살
_ATTRIBUTIVE = {"하나": "한", "둘": "두", "셋": "세", "넷": "네", "스물": "스무"}
# Counters that take native numbers (up to 99).
NATIVE_COUNTERS = ("개", "명", "시", "살", "마리", "권", "잔", "병", "장", "대", "벌", "켤레",
                   "송이", "그릇", "가지", "군데", "달", "시간", "곳", "사람", "번째", "채",
                   "척", "쌍", "통", "판", "차례", "번")  # 분/초 stay Sino: 세 시 삼십 분
LETTERS = {
    "a": "에이", "b": "비", "c": "씨", "d": "디", "e": "이", "f": "에프", "g": "지",
    "h": "에이치", "i": "아이", "j": "제이", "k": "케이", "l": "엘", "m": "엠", "n": "엔",
    "o": "오", "p": "피", "q": "큐", "r": "알", "s": "에스", "t": "티", "u": "유",
    "v": "브이", "w": "더블유", "x": "엑스", "y": "와이", "z": "제트",
}
_MONTHS = {6: "유월", 10: "시월"}

_TOKEN_RE = re.compile(
    r"(?P<phone>\d{2,3}-\d{3,4}-\d{4})"
    r"|(?P<num>[₩$]?-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?%?)"
    r"|(?P<word>[가-힣A-Za-z]+)"
    r"|(?P<punct>[.,;:!?…]+)"
)


def sino(n: int) -> str:
    """12345 -> 만이천삼백사십오 (one string, as written in Hangul)."""
    if n == 0:
        return "영"
    if n < 0:
        return "마이너스 " + sino(-n)
    groups = []
    k = 0
    while n:
        n, g = divmod(n, 10000)
        if g:
            s = ""
            for u in range(3, -1, -1):
                d = (g // 10 ** u) % 10
                if d:
                    s += ("" if d == 1 and u > 0 else SINO[d]) + _SINO_UNITS[u]
            if g == 1 and k == 1:
                s = ""  # 10000 -> 만, not 일만
            groups.append(s + _SINO_BIG[k])
        k += 1
    return "".join(reversed(groups))


def native(n: int, attributive: bool = False) -> str:
    """1..99 in native Korean; ``attributive`` gives the form before a counter."""
    tens, ones = divmod(n, 10)
    if not ones:
        word = NATIVE_TENS[tens]
        return _ATTRIBUTIVE.get(word, word) if attributive else word
    last = NATIVE_ONES[ones]
    if attributive:
        last = _ATTRIBUTIVE.get(last, last)
    return NATIVE_TENS[tens] + last


def _digits(s: str) -> list[str]:
    return ["공" if c == "0" else SINO[int(c)] for c in s if c.isdigit()]


def _read_number(tok: str, next_word: str) -> tuple[list[str], str]:
    """-> (words, how much of next_word was consumed as a counter: '' or the word)."""
    currency = tok[0] if tok[0] in "₩$" else ""
    tok = tok.lstrip("₩$")
    percent = tok.endswith("%")
    tok = tok.rstrip("%").replace(",", "")
    whole, _, frac = tok.partition(".")
    n = int(whole)
    if frac:
        words = [sino(n) + "점" + "".join(SINO[int(d)] for d in frac)]
    elif next_word.startswith("월") and n in _MONTHS:
        return [_MONTHS[n] + next_word[1:]], next_word
    elif any(next_word.startswith(c) for c in NATIVE_COUNTERS) and 0 < n < 100:
        if next_word.startswith("번째") and n == 1:
            return ["첫"], ""
        return [native(n, attributive=True)], ""
    else:
        words = [sino(n)]
    if percent:
        words.append("퍼센트")
    if currency == "₩":
        words.append("원")
    elif currency == "$":
        words.append("달러")
    return words, ""


def _spell_latin(word: str) -> str:
    return "".join(LETTERS[c] for c in word.lower())


def normalize(text: str) -> list[Phrase]:
    tokens = [(m.lastgroup, m.group()) for m in _TOKEN_RE.finditer(text)]
    phrases: list[Phrase] = []
    current = Phrase()
    skip_next = False
    for i, (kind, tok) in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue
        nxt = tokens[i + 1][1] if i + 1 < len(tokens) and tokens[i + 1][0] == "word" else ""
        if kind == "phone":
            current.words.append("".join(_digits(tok)))
        elif kind == "num":
            words, consumed = _read_number(tok, nxt)
            current.words.extend(words)
            skip_next = bool(consumed)
        elif kind == "word":
            # Latin letters are spelled; a Hangul ending stays attached (TV를 -> 티브이를).
            word = re.sub(r"[A-Za-z]+", lambda m: _spell_latin(m.group()), tok)
            current.words.append(word)
        else:
            mark = "?" if "?" in tok else "!" if "!" in tok else "." if tok[0] in ".…" else tok[0]
            if current.words:
                current.punct = mark
                phrases.append(current)
                current = Phrase()
            elif phrases and mark in "?!":
                phrases[-1].punct = mark
    if current.words:
        phrases.append(current)
    return phrases
