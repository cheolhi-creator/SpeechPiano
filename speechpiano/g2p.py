"""Grapheme-to-phoneme conversion.

Words are looked up in the lexicon first; unknown words go through context-sensitive
letter-to-sound rules in the style of the NRL rules (Elovitz et al., 1976).

Each rule is ``(left, match, right, phones)``: if ``match`` occurs at the current
position, with ``left`` matching just before it and ``right`` just after it, emit
``phones`` and advance past ``match``. Rules are tried in order; the first wins.

Context symbols:
    ' '  word boundary          '#'  one or more vowels
    ':'  zero or more consonants '^'  one consonant
    '.'  a voiced consonant      '+'  a front vowel (E I Y)
    '%'  a suffix (E ER ES ED ING ELY)
    '&'  a sibilant (S C G Z X J CH SH)
    '@'  a consonant after which long U is /uw/ (T S R D L Z N J TH CH SH)
    '!'  a voiceless consonant (P K F S X C CH SH)
"""
from __future__ import annotations

import os
import re

from .lexicon import Lexicon, Pron
from .phonemes import PHONES

_CONS = "[BCDFGHJKLMNPQRSTVWXZ]"
_SYMBOLS = {
    "#": "[AEIOUY]+",
    ":": _CONS + "*",
    "^": _CONS,
    ".": "[BDVGJLMNRWZ]",
    "+": "[EIY]",
    "%": "(?:ING|ELY|ER|ES|ED|E)",
    "&": "(?:SH|CH|[SCGZXJ])",
    "@": "(?:TH|CH|SH|[TSRDLZNJ])",
    "!": "(?:CH|SH|[PKFSXC])",
}

_RULE_TEXT = r"""
A |  | A | " " | AH
A | " " | ARE | " " | AA R
A | " " | AR | O | AH R
A |  | AR | # | EH R
A | ^ | AS | # | EY S
A |  | A | WA | AH
A |  | AW |  | AO
A | " :" | ANY |  | EH N IY
A |  | A | ^+# | EY
A | #: | ALLY |  | AH L IY
A | " " | AL | # | AH L
A |  | AGAIN |  | AH G EH N
A | #: | AG | E | IH JH
A |  | A | ^+:# | AE
A | " :" | A | "^+ " | EY
A |  | A | ^% | EY
A | " " | ARR |  | AH R
A |  | ARR |  | AE R
A | " :" | AR | " " | AA R
A |  | AR | " " | ER
A |  | AR |  | AA R
A |  | AIR |  | EH R
A |  | AI |  | EY
A |  | AY |  | EY
A |  | AUGH | T | AO
A |  | AUGH |  | AE F
A |  | AU |  | AO
A | #: | AL | " " | AH L
A | #: | ALS | " " | AH L Z
A |  | ALK |  | AO K
A |  | AL | ^ | AO L
A | " :" | ABLE |  | EY B AH L
A |  | ABLE |  | AH B AH L
A |  | ANG | + | EY N JH
A |  | A |  | AE
B | " " | BE | ^# | B IH
B |  | BEING |  | B IY IH NG
B | " " | BOTH | " " | B OW TH
B | " " | BUS | # | B IH Z
B |  | BUIL |  | B IH L
B | M | B | " " |
B | M | B | "S " |
B | M | B | "ED " |
B | M | B | ING |
B | DE | B | T |
B | DOU | B | T |
B |  | BB |  | B
B |  | B |  | B
C | " " | CH | ^ | K
C | ^E | CH |  | K
C |  | CH |  | CH
C | " S" | CI | # | S AY
C |  | CI | A | SH
C |  | CI | O | SH
C |  | CI | EN | SH
C |  | C | + | S
C |  | CK |  | K
C |  | COM | % | K AH M
C |  | CC | + | K S
C |  | CC |  | K
C |  | C |  | K
D | #: | DED | " " | D IH D
D | .E | D | " " | D
D |  | DD |  | D
D |  | D |  | D
E | T | ED | " " | IH D
E | D | ED | " " | IH D
E | #:! | ED | " " | T
E | #: | ED | " " | D
E | & | ES | " " | IH Z
E | #:! | ES | " " | S
E | #: | ES | " " | Z
E | #: | ELY | " " | L IY
E | #: | EMENT |  | M EH N T
E |  | EFUL |  | F UH L
E | #: | E | " " |
E | " :" | E | " " | IY
E |  | EV | ER | EH V
E | " " | EVEN |  | IY V EH N
E |  | E | ^% | IY
E |  | ERR |  | EH R
E |  | ERI | # | IY R IY
E | #: | ER | # | ER
E |  | ER | # | EH R
E |  | ER |  | ER
E | @ | EW |  | UW
E |  | EW |  | Y UW
E |  | EIGH |  | EY
E |  | EE |  | IY
E |  | EARN |  | ER N
E | " " | EAR | ^ | ER
E |  | EAR |  | IH R
E | " R" | EA | D% | IY
E |  | EA | D | EH
E |  | EA | "THE " | IY
E |  | EA | THED | IY
E |  | EA | THING | IY
E | N | EATH |  | IY TH
E |  | EA | TH | EH
E |  | EA | "VE " | IY
E |  | EA | "VES " | IY
E |  | EA | "VED " | IY
E |  | EA | VING | IY
E |  | EA | V | EH
E |  | EA | LTH | EH
E |  | EA | LOUS | EH
E |  | EA | SUR | EH
E |  | EA | SANT | EH
E |  | EA | PON | EH
E |  | EA | NT | EH
E |  | EA |  | IY
E |  | EI |  | IY
E | #:^ | EY | " " | IY
E | #:^ | EY | "S " | IY
E |  | EY |  | EY
E |  | EU |  | Y UW
E | G | E | OU |
E |  | E | O | IY
E |  | E |  | EH
F |  | FUL |  | F UH L
F |  | FF |  | F
F |  | F |  | F
G |  | GIV |  | G IH V
G | " " | G | I^ | G
G |  | GE | T | G EH
G | SU | GGES |  | G JH EH S
G |  | GG |  | G
G |  | GREAT |  | G R EY T
G | # | GH |  |
G |  | GH |  | G
G |  | G | + | JH
G |  | G |  | G
H | " " | HAV |  | HH AE V
H | " " | HERE |  | HH IY R
H | " " | HOUR |  | AW ER
H |  | HOW |  | HH AW
H |  | H | # | HH
H |  | H |  |
I | " " | IN |  | IH N
I | " " | I | " " | AY
I |  | IN | D% | AY N
I |  | IN | D# | IH N
I |  | IN | D | AY N
I |  | IER |  | IY ER
I | #:R | IED |  | IY D
I | " :" | IED | " " | AY D
I | PL | IED | " " | AY D
I |  | IED | " " | IY D
I | " :" | IES | " " | AY Z
I | PL | IES | " " | AY Z
I |  | IES | " " | IY Z
I |  | IEN |  | IY EH N
I |  | IE | T | AY EH
I | " :" | I | % | AY
I |  | I | % | IY
I |  | IE |  | IY
I |  | IGH |  | AY
I |  | ILD |  | AY L D
I |  | IGN | " " | AY N
I |  | IGN | ^ | AY N
I |  | IGN | % | AY N
I |  | IQUE |  | IY K
I |  | I | ^+:# | IH
I |  | IR | # | AY R
I |  | IZ | % | AY Z
I |  | IS | % | AY Z
I |  | I | D% | AY
I | +^ | I | ^+ | IH
I |  | I | T% | AY
I | #^: | I | ^+ | IH
I |  | I | ^ING | AY
I |  | I | ^I | IH
I |  | I | "TY " | IH
I |  | I | TIES | IH
I | DR | I | VER | AY
I |  | I | VER | IH
I |  | I | ^+ | AY
I |  | IR |  | ER
I |  | I |  | IH
J |  | J |  | JH
K | " " | K | N |
K |  | K |  | K
L |  | LO | C# | L OW
L | L | L |  |
L | ^ | LE | " " | AH L
L | ^ | LES | " " | AH L Z
L |  | LEAD |  | L IY D
L |  | L |  | L
M |  | MOV |  | M UW V
M |  | MM |  | M
M |  | M |  | M
N | E | NG | + | N JH
N |  | NG | R | NG G
N |  | NG | # | NG G
N |  | NGL | % | NG G AH L
N |  | NG |  | NG
N |  | NK |  | NG K
N | " " | NOW | " " | N AW
N |  | NN |  | N
N |  | N |  | N
O |  | OF | " " | AH V
O |  | OROUGH |  | ER OW
O | #: | OR | " " | ER
O | #: | ORS | " " | ER Z
O | #: | OR | "Y " | ER
O |  | OR |  | AO R
O | " " | ONE |  | W AH N
O | " " | OVER |  | OW V ER
O | " " | ONLY |  | OW N L IY
O | " " | ONCE |  | W AH N S
O |  | OW | D | AW
O | D | OWN |  | AW N
O | T | OWN |  | AW N
O |  | OW |  | OW
O |  | OV |  | AH V
O |  | O | ^% | OW
O |  | O | ^EN | OW
O |  | O | ^I# | OW
O |  | OL | D | OW L
O |  | OUGHT |  | AO T
O |  | OUGH |  | AH F
O | " " | OU |  | AW
O | H | OU | S# | AW
O |  | OUS |  | AH S
O |  | OUR |  | AO R
O |  | OULD |  | UH D
O | ^ | OU | ^L | AH
O |  | OUP |  | UW P
O |  | OU |  | AW
O |  | OY |  | OY
O |  | OING |  | OW IH NG
O |  | OI |  | OY
O |  | OOR |  | AO R
O |  | OOK |  | UH K
O |  | OOD |  | UH D
O |  | OO |  | UW
O | SH | OE |  | UW
O |  | O | E | OW
O |  | O | " " | OW
O |  | OA |  | OW
O |  | O | NG | AO
O | I | ON |  | AH N
O | #: | ON | " " | AH N
O | #^ | ON |  | AH N
O |  | O | "ST " | OW
O |  | OF | ^ | AO F
O |  | OTHER |  | AH DH ER
O |  | OSS | " " | AO S
O |  | O | MM | AA
O | #:^ | OM |  | AH M
O |  | O |  | AA
P |  | PH |  | F
P |  | PEOP |  | P IY P
P |  | POW |  | P AW
P |  | PUT | " " | P UH T
P |  | PP |  | P
P |  | P |  | P
Q |  | QUAR |  | K W AO R
Q |  | QU |  | K W
Q |  | Q |  | K
R | " " | RE | ^# | R IY
R |  | RR |  | R
R |  | R |  | R
S |  | SH |  | SH
S | # | SION |  | ZH AH N
S |  | SOME |  | S AH M
S | # | SUR | # | ZH ER
S |  | SUR | # | SH ER
S | # | SU | # | ZH UW
S | # | SSU | # | SH UW
S | # | SED | " " | Z D
S | # | S | # | Z
S |  | SAID |  | S EH D
S | ^ | SION |  | SH AH N
S |  | S | S |
S | . | S | " " | Z
S | #:.E | S | " " | Z
S | #:^## | S | " " | Z
S | #:^# | S | " " | S
S | U | S | " " | S
S | " :#" | S | " " | Z
S | " " | SCH |  | S K
S |  | S | C+ |
S | # | SM |  | Z M
S |  | S |  | S
T | " " | THE | " " | DH AH
T |  | TO | " " | T UW
T |  | THAT | " " | DH AE T
T | " " | THIS | " " | DH IH S
T | " " | THEY |  | DH EY
T | " " | THERE |  | DH EH R
T |  | THER |  | DH ER
T |  | THEIR |  | DH EH R
T | " " | THAN | " " | DH AE N
T | " " | THEM | " " | DH EH M
T |  | THESE | " " | DH IY Z
T | " " | THEN |  | DH EH N
T |  | THROUGH |  | TH R UW
T |  | THOSE |  | DH OW Z
T |  | THOUGH | " " | DH OW
T | " " | THUS |  | DH AH S
T |  | TH |  | TH
T | #: | TED | " " | T IH D
T | S | TI | #N | CH
T |  | TI | O | SH
T |  | TI | A | SH
T |  | TIEN |  | SH AH N
T |  | TUR | # | CH ER
T |  | TU | A | CH UW
T | " " | TWO |  | T UW
T |  | TT |  | T
T |  | T |  | T
U | " " | UN | I | Y UW N
U | " " | UN |  | AH N
U | " " | UPON |  | AH P AO N
U | @ | UR | # | UH R
U |  | UR | # | Y UH R
U |  | UR |  | ER
U |  | U | "^ " | AH
U |  | U | ^^ | AH
U |  | UY |  | AY
U | " G" | U | # |
U | G | U | % |
U | G | U | # | W
U | #N | U |  | Y UW
U | @ | U |  | UW
U |  | U |  | Y UW
V |  | VIEW |  | V Y UW
V |  | V |  | V
W | " " | WERE |  | W ER
W |  | WA | S | W AA
W |  | WA | T | W AA
W |  | WHERE |  | W EH R
W |  | WHAT |  | W AH T
W |  | WHOL |  | HH OW L
W |  | WHO |  | HH UW
W |  | WH |  | W
W |  | WAR |  | W AO R
W |  | WOR | ^ | W ER
W |  | WR |  | R
W |  | W |  | W
X |  | X |  | K S
Y |  | YOUNG |  | Y AH NG
Y | " " | YOU |  | Y UW
Y | " " | YES |  | Y EH S
Y | " " | Y |  | Y
Y | PPL | Y | " " | AY
Y | #:^ | Y | " " | IY
Y | #:^ | Y | I | IY
Y | " :" | Y | " " | AY
Y | " :" | Y | # | AY
Y | " :" | Y | ^+:# | IH
Y | " :" | Y | ^# | AY
Y |  | Y |  | IH
Z |  | ZZ |  | Z
Z |  | Z |  | Z
"""


def _compile_context(pattern: str) -> str:
    return "".join(_SYMBOLS.get(c, re.escape(c)) for c in pattern)


def _field(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        return text[1:-1]
    return text


def _load_rules() -> dict[str, list[tuple[re.Pattern, str, re.Pattern, list[str]]]]:
    rules: dict[str, list] = {}
    for line in _RULE_TEXT.strip().splitlines():
        key, left, match, right, phones = (_field(part) for part in line.split("|"))
        left_re = re.compile("(?:" + _compile_context(left) + ")$")
        right_re = re.compile(_compile_context(right))
        rules.setdefault(key, []).append((left_re, match, right_re, phones.split()))
    return rules


RULES = _load_rules()

# Stress placement (stress_syllable). Suffixes that don't move stress are stripped first,
# with the number of syllables each one adds.
_NEUTRAL_SUFFIXES = (("fully", 2), ("ably", 2), ("able", 2), ("ments", 1), ("ment", 1),
                     ("ness", 1), ("less", 1), ("ful", 1), ("ly", 1), ("ings", 1), ("ing", 1),
                     ("ers", 1), ("er", 1), ("s", 0))
# Stress on the last syllable / the one before the suffix / two before (counted from the end
# of the word including the suffix's own syllables).
_FINAL_SUFFIXES = ("eer", "eers", "oon", "ique", "esque", "ette", "aire", "self", "selves")
_PENULT_SUFFIXES = ("tion", "sion", "cian", "cial", "tial", "cious", "tious", "cient", "tient",
                    "ic", "ics", "ever")
_ANTEPENULT_SUFFIXES = ("ity", "ety", "ify", "ogy", "aphy", "ical", "ible", "ibly", "ular",
                        "ulous", "ial", "ian", "ious", "ia", "ient", "ience", "iency", "ior",
                        "ium", "ual", "uous")
_LONG_ANTEPENULT_SUFFIXES = ("ate", "ize", "ise", "ism", "ist")  # only with 3+ syllables
# Unstressed prefixes: stress falls on the following syllable.
_PREFIXES = ("be", "de", "re", "pre", "con", "com", "dis", "mis", "ex", "pro", "sup", "sub",
             "e", "im", "in", "un", "with", "ob", "oc", "sus", "suc", "trans")
_STRESSED_PREFIXES = ("inter", "uni")  # interest, interview, union, unit

def letters_to_sounds(word: str) -> list[str]:
    text = " " + word.upper() + " "
    phones: list[str] = []
    i = 1
    while i < len(text) - 1:
        letter = text[i]
        for left_re, match, right_re, out in RULES.get(letter, ()):
            if (text.startswith(match, i)
                    and left_re.search(text, 0, i)
                    and right_re.match(text, i + len(match))):
                phones.extend(out)
                i += len(match)
                break
        else:
            i += 1  # not a letter we have rules for
    return phones


def stress_syllable(word: str, n: int, first_vowel: str = "") -> int:
    """Index of the primary-stressed syllable of a word with n syllables (vowels).
    first_vowel is the word's first vowel phone, if known (about vs agent)."""
    w = word.lower()
    while n >= 2:
        if w.endswith(_FINAL_SUFFIXES):
            return n - 1
        if w.endswith(_PENULT_SUFFIXES):
            return n - 2
        if w.endswith(_ANTEPENULT_SUFFIXES) and n >= 3:
            return n - 3
        if w.endswith(_LONG_ANTEPENULT_SUFFIXES) and n >= 3:
            return n - 3
        if w.endswith(("ies", "ied")) and len(w) > 4:  # copies -> copy
            w = w[:-3] + "y"
            continue
        if w.endswith(("ed", "es")) and len(w) > 4:  # -ed/-es add a syllable after t d / s x z ch sh
            n -= (w[-3] in "td") if w.endswith("ed") else (w[-3] in "sxz" or w.endswith(("ches", "shes")))
            w = w[:-2]
            continue
        for suffix, syl in _NEUTRAL_SUFFIXES:  # suffixes that leave the stem's stress alone
            stem = w[:-len(suffix)]
            if w.endswith(suffix) and len(stem) >= 3 and n - syl >= 1:
                w, n = stem, n - syl
                break
        else:
            break
    if n < 2:
        return 0
    if (n == 2 and w.endswith(("le", "y", "ow")) and not w.endswith(("ay", "oy", "ply"))
            and w[-3] not in "aeiou" and not w.startswith(("be", "de", "re"))):
        return 0  # apple, angry, empty, elbow; not below, away, employ, supply
    if (len(w) > 4 and not w.startswith(_STRESSED_PREFIXES)
            and any(w.startswith(p) and not (p[-1] in "aeiou" and w[len(p)] in "aeiou")
                    for p in _PREFIXES)):
        return 1  # not beetle, dealer, reason
    if (w.startswith("a") and len(w) > 4 and w[1] not in "aeiouy"
            and first_vowel not in ("EY", "AO")):
        return 1  # about, again, away; not agent, april
    return 0


def assign_stress(word: str, phones: list[str]) -> Pron:
    vowel_idx = [i for i, p in enumerate(phones) if PHONES[p].is_vowel]
    n = len(vowel_idx)
    stressed = min(stress_syllable(word, n, phones[vowel_idx[0]] if n else ""), n - 1) if n else 0
    w = word.lower()
    stress_at = {idx: (1 if k == stressed else 0) for k, idx in enumerate(vowel_idx)}
    if stressed == 1 and w.startswith("un") and not w.startswith("uni"):
        stress_at[vowel_idx[0]] = 2  # un- keeps a full vowel: uncommon is not "in common"
    pron = [(p, stress_at.get(i, -1)) for i, p in enumerate(phones)]
    if n >= 2:
        # Reduce unstressed full vowels to schwa: AE/AA anywhere (commission, texas),
        # EH in the last syllable (garden, taken, agent), -ain (mountain, certain).
        for k, idx in enumerate(vowel_idx):
            p, s = pron[idx]
            if s == 0 and (p in ("AE", "AA") or (k == n - 1 and (
                    p == "EH" or (p == "EY" and w.endswith(("ain", "ains")))))):
                pron[idx] = ("AH", 0)
    return pron


_VOICELESS = {"P", "T", "K", "F", "TH", "S", "SH", "CH", "HH"}
_SIBILANTS = {"S", "Z", "SH", "ZH", "CH", "JH"}


def _suffix_phones(stem: list[str], suffix: str) -> list[str]:
    """-s / -ed / -ing after a stem, voiced or not by the stem's last phone."""
    last = stem[-1] if stem else ""
    if suffix == "s":
        return ["IH", "Z"] if last in _SIBILANTS else ["S"] if last in _VOICELESS else ["Z"]
    if suffix == "ed":
        return ["IH", "D"] if last in ("T", "D") else ["T"] if last in _VOICELESS else ["D"]
    return ["IH", "NG"]


def fix_suffix_voicing(word: str, phones: list[str]) -> list[str]:
    """The rules pick -s/-ed voicing from letters; redo it from the preceding phone
    when the ending is a bare consonant (laughed -> T, states -> S)."""
    w = word.lower()
    if len(phones) < 2 or PHONES[phones[-2]].is_vowel:
        return phones
    if w.endswith("ed") and phones[-1] in ("T", "D") and phones[-2] not in ("T", "D"):
        return phones[:-1] + _suffix_phones(phones[:-1], "ed")
    if (w.endswith("s") and not w.endswith(("ss", "us", "is")) and phones[-1] in ("S", "Z")
            and phones[-2] not in _SIBILANTS):
        return phones[:-1] + _suffix_phones(phones[:-1], "s")
    return phones


_NEURAL_CACHE: dict = {}


def _load_neural(spec):
    """spec: "auto" (the default weights if present), False/None (off), or a path."""
    if not spec:
        return None
    from .g2p_neural import DEFAULT_WEIGHTS, NeuralG2P
    path = DEFAULT_WEIGHTS if spec == "auto" else spec
    if not os.path.exists(path):
        if spec == "auto":
            return None
        raise FileNotFoundError(f"G2P weights not found: {path}")
    key = os.path.abspath(path)
    if key not in _NEURAL_CACHE:
        _NEURAL_CACHE[key] = NeuralG2P(path)
    return _NEURAL_CACHE[key]


class G2P:
    """Lexicon -> inflected lexicon word -> neural model (if its weights exist) -> rules."""

    def __init__(self, lexicon: Lexicon | None = None, neural="auto"):
        self.lexicon = lexicon or Lexicon()
        self.neural = _load_neural(neural)
        self._neural_cache: dict[str, Pron | None] = {}

    def _needs_model(self, word: str) -> bool:
        w = word.lower()
        return (self.neural is not None and w.isalpha() and w.isascii() and w not in self._neural_cache
                and self.lexicon.get(w) is None and self._inflected(w) is None)

    def prefetch(self, words) -> None:
        """Run the neural model once, batched, for every word in ``words`` that will need it.
        Optional: __call__ works without it, one word at a time."""
        todo = sorted({w.lower() for w in words if self._needs_model(w)})
        for i in range(0, len(todo), 64):
            chunk = todo[i:i + 64]
            for w, syms in zip(chunk, self.neural.symbols_batch(chunk)):
                pron = self.neural.to_pron(syms)
                self._neural_cache[w] = pron if any(s >= 0 for _, s in pron) else None  # needs a vowel

    def __call__(self, word: str) -> Pron:
        pron = self.lexicon.get(word)
        if pron is not None:
            return pron
        pron = self._inflected(word.lower())
        if pron is not None:
            return pron
        if self._needs_model(word):
            self.prefetch([word])
        pron = self._neural_cache.get(word.lower())
        if pron is not None:
            return list(pron)
        return assign_stress(word, fix_suffix_voicing(word, letters_to_sounds(word)))

    def _inflected(self, w: str) -> Pron | None:
        """An -s/-es/-ed/-ing form of a lexicon word (climbed -> climb + D), or an
        -ies/-ied form of a -y word (copied -> copy + D)."""
        if len(w) > 4 and w.endswith(("ies", "ied")) and w[-4] not in "aeiou":
            base = self(w[:-3] + "y")
            return base + [("Z" if w.endswith("s") else "D", -1)]
        candidates = []
        if w.endswith("s") and not w.endswith(("ss", "us", "is")):
            candidates.append((w[:-1], "s"))
            if w.endswith(("ses", "xes", "zes", "ches", "shes")):
                candidates.append((w[:-2], "s"))
        elif w.endswith("ed"):
            candidates += [(w[:-1], "ed"), (w[:-2], "ed")]
            if len(w) > 4 and w[-3] == w[-4]:
                candidates.append((w[:-3], "ed"))
        elif w.endswith("ing"):
            candidates += [(w[:-3], "ing"), (w[:-3] + "e", "ing")]
            if len(w) > 5 and w[-4] == w[-5]:
                candidates.append((w[:-4], "ing"))
        for stem, suffix in candidates:
            if len(stem.rstrip("e")) < 3:  # not thing -> the + ing
                continue
            base = self.lexicon.get(stem)
            if base is not None:
                return base + [(p, 0 if PHONES[p].is_vowel else -1)
                               for p in _suffix_phones([p for p, _ in base], suffix)]
        return None
