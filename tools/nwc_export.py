"""Write a NoteWorthy score as nwctxt text, with lyrics placed or fixed.

python tools/nwc_export.py song.nwc -o song.nwctxt [--lyrics S,A=choir.txt] \
    [--lyric-edit "STAFF:old=new #2"]... [--check]

Reads any .nwc: NoteWorthy 2.7x (its embedded text) or the older binary formats
(1.30-2.05, decoded by speechpiano.nwc_binary). NoteWorthy Composer 2.7x opens the
.nwctxt, and the other tools here read it like a .nwc.

--lyrics STAFF[,STAFF]=FILE sets those staves' lyric from a text file you provide, as
loose as pasted text: every Hangul character is one syllable; English words are split
into syllables (by rule; a word you hyphenate, wea-ry, is split where you put the
hyphens); "_" or a dash standing alone ("Oo -") holds a note; punctuation, dashes and text in parentheses are ignored. --lyric-edit rules are those of nwc_to_ustx.py (holds the text lacks,
syllable fixes, "#N" picks occurrences), applied after --lyrics. --check reports, per
lyric staff, syllables left over or notes left without one, and its phrases (the
syllables between rests) for reading against the score.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speechpiano.nwc import _fields, _lyric_syllables, edit_lyrics, nwctxt_from_file, parse_nwctxt  # noqa: E402

TOKEN = re.compile(r"(?:(?<=\s)|^)[-–—]+(?=\s|$)|[가-힣]|_|[A-Za-z]+(?:['’][A-Za-z]+)*(?:-[A-Za-z]+(?:['’][A-Za-z]+)*)*")
VOWELS = "aeiouy"
# Consonant pairs that start a syllable together (kept with the following vowel).
ONSETS = {"bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gh", "gl", "gr", "kn", "ph", "pl", "pr",
          "sh", "sk", "sl", "sm", "sn", "sp", "st", "sw", "th", "tr", "tw", "wh", "wr", "str", "thr", "shr"}


def english_syllables(word: str) -> list[str]:
    """Split an English word into sung syllables by rule: one per vowel group, less a
    silent final e / es / ed; consonants between vowel groups go with the next syllable,
    or are shared out when there are several (moun-tains, stor-my, si-lence)."""
    w = word.lower()
    groups = [(m.start(), m.end()) for m in re.finditer(r"[aeiouy]+", w)]
    if groups and groups[0] == (0, 1) and w[0] == "y" and len(w) > 1:
        groups = groups[1:]                              # y- at the start is a consonant
    if len(groups) > 1:
        a, b = groups[-1]
        tail = w[a:]
        silent = (tail == "e" and not re.search(r"[^aeiouy]le$", w)) or                  (tail in ("es", "ed") and not re.search(r"(?:[^aeiouy]l|[cgsxz]|ch|sh)es$|[td]ed$", w))
        if silent:
            groups = groups[:-1]
    if len(groups) <= 1:
        return [word]
    cuts = []
    for (a1, b1), (a2, _) in zip(groups, groups[1:]):
        cluster = w[b1:a2]                               # consonants between the groups
        if len(cluster) <= 1 or cluster in ONSETS:
            cuts.append(b1)                              # all to the next syllable: a-while
        elif cluster[-2:] in ONSETS:
            cuts.append(a2 - 2)                          # keep a pair together: moun-tains, hun-dred
        else:
            cuts.append(b1 + len(cluster) // 2)
    pieces, start = [], 0
    for c in cuts:
        pieces.append(word[start:c]); start = c
    pieces.append(word[start:])
    return pieces


def syllables_from_text(raw: str) -> list[str]:
    """Sung syllables (and "_" holds) of loosely formatted text, in order."""
    raw = re.sub(r"\([^)]*\)", " ", raw)            # notes in parentheses
    out = []
    for tok in TOKEN.findall(raw):
        if re.fullmatch(r"[-–—]+", tok):                 # a lone dash holds the note before
            out.append("_")
        elif "-" in tok:                                 # the writer's own split
            out += [t for t in tok.split("-") if t]
        elif re.match(r"[A-Za-z]", tok):
            out += english_syllables(tok)
        else:
            out.append(tok)
    return out


def export(text: str, edits: dict[str, list[str]], lyrics: dict[str, list[str]] | None = None) -> str:
    lyrics = lyrics or {}
    out, staff, has_lyric = [], None, False

    def lyric_line(tokens: list[str]) -> str:
        return '|Lyric1|Text:"' + " ".join(tokens).replace('"', '\\"') + '"'

    for line in text.splitlines():
        if line.startswith("|AddStaff"):
            staff, has_lyric = _fields(line)[1].get("Name", "").strip('"'), False
        elif line.startswith("|Lyric1") and (staff in edits or staff in lyrics):
            tokens = lyrics.get(staff) or _lyric_syllables(_fields(line)[1].get("Text", ""))
            line = lyric_line(edit_lyrics(tokens, edits.get(staff, [])))
            has_lyric = True
        elif staff in lyrics and not has_lyric and line.startswith(("|Clef", "|Key", "|Note", "|Chord", "|Rest")):
            out.append(lyric_line(edit_lyrics(lyrics[staff], edits.get(staff, []))))   # staff had no lyric line
            has_lyric = True
        out.append(line)
    return "\n".join(out) + "\n"


def check(nwctxt: str, staves: list[str]) -> None:
    song = parse_nwctxt(nwctxt)
    for name in staves:
        st = song.staff(name)
        sung = [e for e in st.events if e.midi is not None and not e.melisma]
        placed = sum(1 for e in sung if e.syllable)
        print(f"== {name}: {len(st.lyrics)} syllables, {len(sung)} notes to sing "
              f"({len(sung) - placed} without a syllable, {max(0, len(st.lyrics) - st.lyrics.count('_') - placed)} syllables left over)")
        phrase, start = [], None
        for e in st.events + [None]:
            if e is None or e.midi is None:
                if phrase:
                    print(f"   bar {start.bar:3d} {int(start.start // 60)}:{start.start % 60:04.1f}  {''.join(phrase)}")
                phrase = []
                continue
            if not phrase:
                start = e
            phrase.append(e.syllable or ("~" if e.melisma else "?"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nwc")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--lyrics", action="append", default=[], help="STAFF[,STAFF]=FILE")
    ap.add_argument("--lyric-edit", action="append", default=[], help="STAFF:old=new [#N,...]")
    ap.add_argument("--check", action="store_true", help="report how the lyrics fit the notes")
    args = ap.parse_args()
    edits: dict[str, list[str]] = {}
    for e in args.lyric_edit:
        staff, rule = e.split(":", 1)
        edits.setdefault(staff, []).append(rule)
    lyrics: dict[str, list[str]] = {}
    for spec in args.lyrics:
        staves, path = spec.split("=", 1)
        syllables = syllables_from_text(Path(path).read_text(encoding="utf-8-sig"))
        for staff in staves.split(","):
            lyrics[staff] = syllables
    result = export(nwctxt_from_file(args.nwc), edits, lyrics)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(result, encoding="utf-8")
    print(f"-> {args.out}")
    if args.check:
        check(result, list(dict.fromkeys(list(lyrics) + list(edits))))


if __name__ == "__main__":
    main()
