"""Pronunciation lexicon: words whose spelling the letter-to-sound rules get wrong.

Entries use ARPAbet with CMUdict-style stress digits (0 unstressed, 1 primary,
2 secondary). A full CMUdict file can be merged in with ``Lexicon.load_cmudict``.
"""
from __future__ import annotations

import re
from pathlib import Path

Pron = list[tuple[str, int]]  # [(phone, stress)], stress is -1 for consonants

_BUILTIN = """
a AH0
an AE1 N
the DH AH0
of AH0 V
to T UW0
and AE1 N D
or AO1 R
but B AH1 T
is IH1 Z
are AA1 R
was W AA1 Z
were W ER1
be B IY1
been B IH1 N
being B IY1 IH0 NG
am AE1 M
do D UW1
does D AH1 Z
did D IH1 D
done D AH1 N
have HH AE1 V
has HH AE1 Z
had HH AE1 D
i AY1
you Y UW1
he HH IY1
she SH IY1
we W IY1
they DH EY1
me M IY1
him HH IH1 M
her HH ER1
us AH1 S
them DH EH1 M
my M AY1
your Y AO1 R
his HH IH1 Z
our AW1 ER0
their DH EH1 R
its IH1 T S
it IH1 T
this DH IH1 S
that DH AE1 T
these DH IY1 Z
those DH OW1 Z
what W AH1 T
which W IH1 CH
who HH UW1
whom HH UW1 M
why W AY1
where W EH1 R
when W EH1 N
how HH AW1
there DH EH1 R
here HH IY1 R
hear HH IY1 R
in IH1 N
on AA1 N
at AE1 T
for F AO1 R
from F R AH1 M
with W IH1 DH
by B AY1
as AE1 Z
into IH1 N T UW0
onto AA1 N T UW0
about AH0 B AW1 T
above AH0 B AH1 V
again AH0 G EH1 N
against AH0 G EH1 N S T
because B IH0 K AH1 Z
before B IH0 F AO1 R
after AE1 F T ER0
also AO1 L S OW0
only OW1 N L IY0
once W AH1 N S
any EH1 N IY0
many M EH1 N IY0
very V EH1 R IY0
every EH1 V R IY0
other AH1 DH ER0
another AH0 N AH1 DH ER0
some S AH1 M
come K AH1 M
one W AH1 N
two T UW1
three TH R IY1
four F AO1 R
five F AY1 V
six S IH1 K S
seven S EH1 V AH0 N
eight EY1 T
nine N AY1 N
ten T EH1 N
eleven IH0 L EH1 V AH0 N
twelve T W EH1 L V
thirteen TH ER1 T IY1 N
fourteen F AO1 R T IY1 N
fifteen F IH1 F T IY1 N
sixteen S IH1 K S T IY1 N
seventeen S EH1 V AH0 N T IY1 N
eighteen EY1 T IY1 N
nineteen N AY1 N T IY1 N
twenty T W EH1 N T IY0
thirty TH ER1 T IY0
forty F AO1 R T IY0
fifty F IH1 F T IY0
sixty S IH1 K S T IY0
seventy S EH1 V AH0 N T IY0
eighty EY1 T IY0
ninety N AY1 N T IY0
hundred HH AH1 N D R AH0 D
thousand TH AW1 Z AH0 N D
million M IH1 L Y AH0 N
billion B IH1 L Y AH0 N
trillion T R IH1 L Y AH0 N
zero Z IH1 R OW0
oh OW1
point P OY1 N T
minus M AY1 N AH0 S
percent P ER0 S EH1 N T
dollar D AA1 L ER0
dollars D AA1 L ER0 Z
cent S EH1 N T
cents S EH1 N T S
first F ER1 S T
second S EH1 K AH0 N D
third TH ER1 D
fourth F AO1 R TH
fifth F IH1 F TH
eighth EY1 T TH
ninth N AY1 N TH
twelfth T W EH1 L F TH
dont D OW1 N T
doesnt D AH1 Z AH0 N T
didnt D IH1 D AH0 N T
cant K AE1 N T
wont W OW1 N T
isnt IH1 Z AH0 N T
arent AA1 R AH0 N T
im AY1 M
ive AY1 V
youre Y UH1 R
thats DH AE1 T S
lets L EH1 T S
mister M IH1 S T ER0
missus M IH1 S IH0 Z
miz M IH1 Z
doctor D AA1 K T ER0
saint S EY1 N T
professor P R AH0 F EH1 S ER0
hello HH AH0 L OW1
world W ER1 L D
speech S P IY1 CH
piano P IY0 AE1 N OW0
voice V OY1 S
computer K AH0 M P Y UW1 T ER0
synthesis S IH1 N TH AH0 S IH0 S
synthesizer S IH1 N TH AH0 S AY2 Z ER0
library L AY1 B R EH2 R IY0
language L AE1 NG G W AH0 JH
machine M AH0 SH IY1 N
music M Y UW1 Z IH0 K
people P IY1 P AH0 L
water W AO1 T ER0
woman W UH1 M AH0 N
women W IH1 M AH0 N
said S EH1 D
says S EH1 Z
give G IH1 V
live L IH1 V
love L AH1 V
move M UW1 V
eye AY1
key K IY1
head HH EH1 D
read R IY1 D
great G R EY1 T
break B R EY1 K
friend F R EH1 N D
should SH UH1 D
would W UH1 D
could K UH1 D
want W AA1 N T
know N OW1
now N AW1
new N UW1
two T UW1
work W ER1 K
word W ER1 D
good G UH1 D
today T AH0 D EY1
tomorrow T AH0 M AA1 R OW0
yesterday Y EH1 S T ER0 D EY2
morning M AO1 R N IH0 NG
please P L IY1 Z
thank TH AE1 NG K
thanks TH AE1 NG K S
welcome W EH1 L K AH0 M
quick K W IH1 K
brown B R AW1 N
fox F AA1 K S
jumps JH AH1 M P S
over OW1 V ER0
lazy L EY1 Z IY0
dog D AO1 G
scratch S K R AE1 CH
built B IH1 L T
build B IH1 L D
text T EH1 K S T
sound S AW1 N D
letter L EH1 T ER0
name N EY1 M
just JH AH1 S T
well W EH1 L
yes Y EH1 S
no N OW1
not N AA1 T
can K AE1 N
will W IH1 L
so S OW1
go G OW1
see S IY1
day D EY1
way W EY1
like L AY1 K
time T AY1 M
make M EY1 K
year Y IH1 R
through TH R UW1
though DH OW1
thought TH AO1 T
enough IH0 N AH1 F
answer AE1 N S ER0
listen L IH1 S AH0 N
english IH1 NG G L IH0 SH
bury B EH1 R IY0
climb K L AY1 M
comb K OW1 M
deaf D EH1 F
polite P AH0 L AY1 T
tiger T AY1 G ER0
""".strip()

LETTER_NAMES = {
    "a": "EY1", "b": "B IY1", "c": "S IY1", "d": "D IY1", "e": "IY1", "f": "EH1 F",
    "g": "JH IY1", "h": "EY1 CH", "i": "AY1", "j": "JH EY1", "k": "K EY1", "l": "EH1 L",
    "m": "EH1 M", "n": "EH1 N", "o": "OW1", "p": "P IY1", "q": "K Y UW1", "r": "AA1 R",
    "s": "EH1 S", "t": "T IY1", "u": "Y UW1", "v": "V IY1", "w": "D AH1 B AH0 L Y UW0",
    "x": "EH1 K S", "y": "W AY1", "z": "Z IY1",
}


def parse_pron(text: str) -> Pron:
    out: Pron = []
    for tok in text.split():
        m = re.fullmatch(r"([A-Z]+)([012])?", tok.upper())
        if not m:
            raise ValueError(f"bad phoneme token: {tok!r}")
        out.append((m.group(1), int(m.group(2)) if m.group(2) else -1))
    return out


def format_pron(pron: Pron) -> str:
    return " ".join(p if s < 0 else f"{p}{s}" for p, s in pron)


class Lexicon:
    def __init__(self, load_builtin: bool = True):
        self._entries: dict[str, Pron] = {}
        if load_builtin:
            for line in _BUILTIN.splitlines():
                word, _, pron = line.partition(" ")
                self._entries[word] = parse_pron(pron)
        for letter, pron in LETTER_NAMES.items():
            self._entries["#" + letter] = parse_pron(pron)

    def __contains__(self, word: str) -> bool:
        return word.lower() in self._entries

    def get(self, word: str) -> Pron | None:
        pron = self._entries.get(word.lower())
        return list(pron) if pron is not None else None

    def add(self, word: str, pron: str | Pron) -> None:
        self._entries[word.lower()] = parse_pron(pron) if isinstance(pron, str) else list(pron)

    def load_cmudict(self, path: str | Path, overwrite: bool = False) -> int:
        """Merge a CMUdict-format file (``WORD  PH1 PH2 ...``). Returns entries added.
        The file is parsed once per process (~2 s) and cached; later loads only merge."""
        added = 0
        for word, pron in _parsed_cmudict(path):
            if overwrite or word not in self._entries:
                self._entries[word] = pron
                added += 1
        return added


_CMUDICT_CACHE: dict = {}


def _parsed_cmudict(path) -> list[tuple[str, Pron]]:
    """(word, pron) pairs in file order, alternates skipped and apostrophes dropped.
    The prons are shared between lexicons; Lexicon.get returns copies."""
    p = Path(path).resolve()
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _CMUDICT_CACHE:
        pairs = []
        with open(p, encoding="latin-1") as f:
            for line in f:
                if not line.strip() or line.startswith(";;;"):
                    continue
                word, _, pron = line.strip().partition(" ")
                word = word.lower()
                if "(" in word:  # alternate pronunciations: keep the first
                    continue
                try:
                    pairs.append((word.replace("'", ""), parse_pron(pron)))
                except ValueError:
                    continue
        _CMUDICT_CACHE[key] = pairs
    return _CMUDICT_CACHE[key]
