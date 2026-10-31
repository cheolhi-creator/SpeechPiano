"""Split divided voice staves (chords) into a 1st and a 2nd staff, for printing.

python tools/split_divisi.py song.nwctxt -o song_print.nwctxt --staff S=S1,S2 --staff T=T1,T2 [--drop NAME]

Each chord keeps its highest note in the 1st staff and its lowest in the 2nd; single notes
go to both. The lyric goes with both. Each new staff is checked to read the pitches its voice had
in the chords (an accidental only the other voice carried could change a later note of
the bar; that stops with the beat to fix). --drop leaves a staff out (e.g. a duplicate).
An empty name keeps one voice only: --staff Sop=S1, --staff Staff-1=,S2.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speechpiano.nwc import _fields, parse_nwctxt  # noqa: E402

STEP = re.compile(r"([#bnxv]?)(-?\d+)(.*)")


def staves_of(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    head, staves = [], []
    for line in lines:
        if line.startswith("|AddStaff"):
            staves.append([line])
        elif staves:
            staves[-1].append(line)
        else:
            head.append(line)
    return head, staves


def name_of(staff: list[str]) -> str:
    return _fields(staff[0])[1]["Name"].strip('"')


def voice(staff: list[str], name: str, top: bool) -> list[str]:
    """One voice of a divided staff: chords keep their top (or bottom) note."""
    out = [re.sub(r'Name:"[^"]*"\|Label:"[^"]*"', f'Name:"{name}"|Label:"{name}"', staff[0])]
    for line in staff[1:]:
        if line.startswith("|Chord|") and "Pos2" not in line:
            toks = _fields(line)[1]["Pos"].split(",")
            pick = (max if top else min)(toks, key=lambda t: int(STEP.match(t).group(2)))
            line = re.sub(r"\|Pos:[^|]*", "|Pos:" + pick, line).replace("|Chord|", "|Note|", 1)
        out.append(line)
    return out


def chord_pitches(song, name):
    by_beat = {}
    for beat, _, midi in song.staff(name).pitches:
        by_beat.setdefault(round(beat, 4), []).append(midi)
    return by_beat


def check(original: str, split: list[str], src: str, name: str, top: bool) -> None:
    """Each staff must read the pitches its voice had in the chords (an accidental only the
    other voice carried would change a later note of the bar)."""
    want = chord_pitches(parse_nwctxt(original), src)
    for beat, _, midi in parse_nwctxt("\n".join(split)).staff(name).pitches:
        ps = want.get(round(beat, 4))
        if ps and midi != (max if top else min)(ps):
            raise SystemExit(f"{name}: beat {beat:g} reads {midi}, the chord had {ps}; "
                             "write that note's accidental out by hand")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nwctxt")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--staff", action="append", default=[], help="NAME=FIRST,SECOND")
    ap.add_argument("--drop", action="append", default=[])
    args = ap.parse_args()
    text = Path(args.nwctxt).read_text(encoding="utf-8")
    head, staves = staves_of(text.split("\n"))
    splits = dict(s.split("=", 1) for s in args.staff)
    out = list(head)
    for staff in staves:
        name = name_of(staff)
        if name in args.drop:
            continue
        if name in splits:
            first, second = splits[name].split(",")
            for new, top in ((first, True), (second, False)):
                if not new:                     # "NAME=S1," keeps only the 1st voice
                    continue
                v = voice(staff, new, top)
                check(text, head + v, name, new, top)
                out += v
        else:
            out += staff
    Path(args.out).write_text("\n".join(out), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
