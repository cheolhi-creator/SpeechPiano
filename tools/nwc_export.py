"""Write a NoteWorthy score as nwctxt text, with lyric fixes applied.

python tools/nwc_export.py song.nwc -o song.nwctxt [--lyric-edit "STAFF:old=new #2"]...

Reads any .nwc: NoteWorthy 2.7x (its embedded text) or the older binary formats
(1.30-2.05, decoded by speechpiano.nwc_binary). NoteWorthy Composer 2.7x opens the
.nwctxt, and the other tools here read it like a .nwc. --lyric-edit rules are those of
nwc_to_ustx.py (holds "_" the text lacks, syllable fixes, "#N" picks occurrences); the
edited staff's lyric is rewritten as one line of syllables.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speechpiano.nwc import _fields, _lyric_syllables, edit_lyrics, nwctxt_from_file  # noqa: E402


def export(text: str, edits: dict[str, list[str]]) -> str:
    out, staff = [], None
    for line in text.splitlines():
        if line.startswith("|AddStaff"):
            staff = _fields(line)[1].get("Name", "").strip('"')
        elif line.startswith("|Lyric1") and staff in edits:
            tokens = edit_lyrics(_lyric_syllables(_fields(line)[1].get("Text", "")), edits[staff])
            line = '|Lyric1|Text:"' + " ".join(tokens).replace('"', '\\"') + '"'
        out.append(line)
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nwc")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--lyric-edit", action="append", default=[], help="STAFF:old=new [#N,...]")
    args = ap.parse_args()
    edits: dict[str, list[str]] = {}
    for e in args.lyric_edit:
        staff, rule = e.split(":", 1)
        edits.setdefault(staff, []).append(rule)
    text = nwctxt_from_file(args.nwc)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(export(text, edits), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
