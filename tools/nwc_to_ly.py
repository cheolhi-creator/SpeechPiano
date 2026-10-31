"""Engrave a NoteWorthy Composer score to PDF with LilyPond.

python tools/nwc_to_ly.py song.nwc -o score.ly [--pdf] [--lilypond G:\\Hobby\\lilypond\\lilypond-2.26.0]

Writes every staff as NoteWorthy stores it: pitches as letter + accidental (so they read
as entered), durations with dots and triplets, ties, slurs, chords (split chords as two
voices), lyrics (Korean set in Malgun Gothic), clefs, keys, time signatures and tempo
marks, with a bar number on every bar for reference. Staves listed in --piano (default
RH,LH) form a piano grand staff under the others. Grace notes, dynamics, articulations
and text are not written. Spoken or shouted notes are printed with x noteheads: --spoken
names their syllables (every note of a tie is marked), --spoken-bars whole bar ranges
of the vocal staves (those not in --piano). The pitch rules are the reader's (speechpiano.nwc), so this
shows what the singers and piano in tools/nwc_to_ustx.py were given.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speechpiano.nwc import ACC, CLEF_MIDDLE, LETTERS, _fields, _lyric_syllables, edit_lyrics, nwctxt_from_file  # noqa: E402

LY_DUR = {"Whole": "1", "Half": "2", "4th": "4", "8th": "8", "16th": "16", "32nd": "32", "64th": "64"}
DUR_FRAC = {"Whole": Fraction(4), "Half": Fraction(2), "4th": Fraction(1), "8th": Fraction(1, 2),
            "16th": Fraction(1, 4), "32nd": Fraction(1, 8), "64th": Fraction(1, 16)}
LY_ACC = {-2: "eses", -1: "es", 0: "", 1: "is", 2: "isis"}
LY_CLEF = {"Treble": "treble", "Bass": "bass", "Alto": "alto", "Tenor": "tenor", "Percussion": "percussion"}


def dur_beats(dur: str) -> Fraction:
    flags = dur.split(",")
    b = DUR_FRAC[flags[0]]
    if "DblDotted" in flags:
        b *= Fraction(7, 4)
    elif "Dotted" in flags:
        b *= Fraction(3, 2)
    if any(f.startswith("Triplet") for f in flags):
        b *= Fraction(2, 3)
    return b


def ly_dur(dur: str) -> str:
    flags = dur.split(",")
    return LY_DUR[flags[0]] + ("." * (2 if "DblDotted" in flags else 1 if "Dotted" in flags else 0))


MAJOR_BY_SHARPS = ["c", "g", "d", "a", "e", "b", "fis", "cis"]
MAJOR_BY_FLATS = ["c", "f", "bes", "ees", "aes", "des", "ges", "ces"]


def key_command(sig: str, tonic: str | None) -> str:
    accs = {s[0]: ACC[s[1]] for s in sig.split(",") if len(s) == 2}
    if tonic:
        name = tonic[0].lower() + LY_ACC[accs.get(tonic[0], 0)]
    else:   # no tonic given (older files): the major key with this signature
        sharps, flats = sum(1 for a in accs.values() if a > 0), sum(1 for a in accs.values() if a < 0)
        name = MAJOR_BY_SHARPS[sharps] if sharps else MAJOR_BY_FLATS[flats]
    return f"\\key {name} \\major"


def ly_text(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def lyric_words(text: str) -> str:
    """NWC Lyric1 text -> LilyPond lyricmode: '_' holds a note, '-' joins syllables."""
    text = text.strip('"').replace("\\n", " ").replace("\\r", " ").replace("\\'", "'")
    out = []
    for word in text.split():
        parts = [p for p in word.split("-")]
        for i, p in enumerate(parts):
            if p:
                out.append("_" if p == "_" else ly_text(p))
            if i + 1 < len(parts) and parts[i + 1]:
                out.append("--")
    return " ".join(out)


class StaffWriter:
    def __init__(self, name: str, tempo_marks: bool, lyric_edits: list[str] = (), spoken: tuple = ()):
        self.name, self.tempo_marks, self.lyric_edits = name, tempo_marks, list(lyric_edits)
        self.clef, self.octave_shift = CLEF_MIDDLE["Treble"], 0
        self.key: dict[str, int] = {}
        self.bar_acc: dict[tuple[str, int], int] = {}
        self.out: list[str] = []
        self.lyrics = ""
        self.slur_open = False
        self.prev_slur = False
        self.tuplet_open = False
        self.split: dict | None = None  # an open block of split-chord voices (start_split)
        self.bar = 1
        self.measure = "1"      # LilyPond length of a full bar, for whole (bar) rests
        self.measure_beats = Fraction(4)
        self.beat = Fraction(0)
        self.spoken = spoken        # (start, end) beat spans printed as spoken (x noteheads)
        self.tied_from: dict = {}   # staff position -> LilyPond pitch, tied from the previous note
        self.tying: dict = {}

    def pitch(self, token: str) -> tuple[str, bool]:
        m = re.match(r"([#bnxv]?)(-?\d+)(\^?)", token)
        acc, step = m.group(1), int(m.group(2))
        letter0, octave0 = self.clef
        idx = LETTERS.index(letter0) + step
        letter, octv = LETTERS[idx % 7], octave0 + idx // 7
        tie = m.group(3) == "^"
        if acc:
            self.bar_acc[(letter, octv)] = ACC[acc]
        elif (letter, octv) in self.tied_from:
            # A tie carries its note's accidental over bar lines and key changes.
            p = self.tied_from[(letter, octv)]
        if acc or (letter, octv) not in self.tied_from:
            alter = self.bar_acc.get((letter, octv), self.key.get(letter, 0))
            o = octv + self.octave_shift // 12
            p = letter.lower() + LY_ACC[alter] + ("'" * (o - 3) if o >= 3 else "," * (3 - o))
        if tie:
            self.tying[(letter, octv)] = p
        return p, tie

    def chord(self, pos: str, dur: str) -> str:
        notes = [self.pitch(tok) for tok in pos.split(",")]
        if len(notes) == 1:
            p, tie = notes[0]
            return p + ly_dur(dur) + ("~" if tie else "")
        inner = " ".join(p + ("~" if tie else "") for p, tie in notes)
        return f"<{inner}>{ly_dur(dur)}"

    def start_split(self, item: str, beats: Fraction) -> None:
        """A split chord's second set (Dur2/Pos2) sounds in a voice of its own, from now
        for its own length. One that starts while another still sounds (NoteWorthy's
        RestChords overlap) gets the next free voice; gaps are spacer rests."""
        now, end = self.beat, self.beat + beats
        if self.split is None:
            self.split = {"start": now, "end": end, "main": [], "voices": [[[item], end]]}
            return
        sp = self.split
        for voice in sp["voices"]:
            if voice[1] <= now:
                if voice[1] < now:
                    voice[0].append(spacer(now - voice[1]))
                voice[0].append(item)
                voice[1] = end
                break
        else:
            sp["voices"].append([([spacer(now - sp["start"])] if now > sp["start"] else []) + [item], end])
        sp["end"] = max(sp["end"], end)

    def emit(self, item: str, beats: Fraction) -> None:
        sp = self.split
        if sp is None:
            self.out.append(item)
            return
        sp["main"].append(item)
        if self.beat + beats >= sp["end"]:
            self.split = None
            voices = [" ".join(sp["main"])]
            for items, end in sp["voices"]:
                if end < sp["end"]:
                    items.append(spacer(sp["end"] - end))
                voices.append(" ".join(items))
            self.out.append("<< { " + " } \\\\ { ".join(voices) + " } >>")

    def feed(self, kind: str, f: dict[str, str]) -> None:
        if kind == "Clef":
            self.clef = CLEF_MIDDLE.get(f.get("Type", "Treble"), CLEF_MIDDLE["Treble"])
            self.octave_shift = {"Octave Up": 12, "Octave Down": -12}.get(f.get("OctaveShift", ""), 0)
            clef = LY_CLEF.get(f.get("Type", "Treble"), "treble") + {12: "^8", -12: "_8"}.get(self.octave_shift, "")
            self.out.append(f'\\clef "{clef}"')
        elif kind == "Key":
            self.key = {s[0]: ACC[s[1]] for s in f.get("Signature", "C").split(",") if len(s) == 2}
            self.out.append(key_command(f.get("Signature", "C"), f.get("Tonic")))
        elif kind == "TimeSig":
            sig = f.get("Signature", "4/4")
            self.out.append(f"\\time {ly_time(sig)}")
            num, den = map(int, ly_time(sig).split("/"))
            self.measure = "1" if num == den else f"{den}*{num}"
            self.measure_beats = Fraction(4 * num, den)
        elif kind == "Tempo" and self.tempo_marks:
            base = f.get("Base", "4th")
            self.out.append(f"\\tempo {ly_dur(base)} = {f.get('Tempo', '120')}")
        elif kind == "Lyric1":
            if self.lyric_edits:
                tokens = edit_lyrics(_lyric_syllables(f.get("Text", "")), self.lyric_edits)
                self.lyrics = " ".join("_" if t == "_" else ly_text(t) for t in tokens)
            else:
                self.lyrics = lyric_words(f.get("Text", ""))
        elif kind == "Bar":
            if self.bar == 1 and 0 < self.beat < self.measure_beats:
                # A short first bar is a pickup: tell LilyPond before its first note.
                first = next((i for i, x in enumerate(self.out)
                              if not x.startswith(("\\clef", "\\key", "\\time", "\\tempo"))), len(self.out))
                self.out.insert(first, f"\\partial 16*{int(self.beat * 4)}")
            self.bar += 1
            self.bar_acc = {}
            if self.split is None:
                self.out.append(f"| % {self.bar}")
        elif kind in ("Note", "Chord", "Rest", "RestChord"):
            dur = f.get("Dur", "4th")
            flags = dur.split(",")
            if "Grace" in flags:
                return
            prefix = ""
            if "Triplet=First" in flags and not self.tuplet_open:
                prefix, self.tuplet_open = "\\tuplet 3/2 { ", True
            beats = dur_beats(dur)
            if kind == "Rest" and dur == "Whole":
                item = "R" + self.measure      # NoteWorthy's whole rest fills the bar
                beats = self.measure_beats
            elif kind in ("Rest", "RestChord"):
                item = "r" + ly_dur(dur)       # a RestChord's notes are in Pos2, below
            else:
                item = self.chord(f.get("Pos", "0"), dur)
                if any(a - 1e-6 <= self.beat < b - 1e-6 for a, b in self.spoken):
                    item = "\\xNote " + item
                slur = "Slur" in flags
                if slur and not self.prev_slur:
                    item += "("
                    self.slur_open = True
                elif not slur and self.prev_slur and self.slur_open:
                    item += ")"
                    self.slur_open = False
                self.prev_slur = slur
            if kind != "Rest" and "Pos2" in f:
                beats2 = dur_beats(f.get("Dur2", dur))
                v2 = self.chord(f["Pos2"], f.get("Dur2", dur))
                # The longer set is held in a voice of its own; the shorter one moves on.
                if beats2 >= beats:
                    self.start_split(v2, beats2)
                else:
                    self.start_split(item, beats)
                    item, beats = v2, beats2
            self.tied_from, self.tying = self.tying, {}
            if "Triplet=End" in flags and self.tuplet_open:
                item += " }"
                self.tuplet_open = False
            self.emit(prefix + item, beats)
            self.beat += beats

    def music(self) -> str:
        if self.slur_open:
            self.out.append(")")
        lines, line = [], []
        for item in self.out:
            line.append(item)
            if item.startswith("|"):
                lines.append("  " + " ".join(line))
                line = []
        if line:
            lines.append("  " + " ".join(line))
        return "\n".join(lines)


def spacer(beats: Fraction) -> str:
    """An invisible rest of that many quarter notes."""
    return f"s1*{Fraction(beats) / 4}"


def ly_time(sig: str) -> str:
    return {"Common": "4/4", "AllaBreve": "2/2"}.get(sig, sig)


def convert(nwctxt: str, piano: list[str], title: str, lyric_edits: dict[str, list[str]] | None = None,
            spoken: dict[str, list] | None = None) -> str:
    staves: list[tuple[str, list]] = []
    for line in nwctxt.splitlines():
        if not line.startswith("|"):
            continue
        kind, f = _fields(line)
        if kind == "AddStaff":
            staves.append((f.get("Name", str(len(staves))).strip('"'), []))
        elif staves:
            staves[-1][1].append((kind, f))
    writers = []
    for i, (name, lines) in enumerate(staves):
        w = StaffWriter(name, tempo_marks=i == 0, lyric_edits=(lyric_edits or {}).get(name, []),
                        spoken=tuple((spoken or {}).get(name, ())))
        if i == 0:   # one set of tempo marks, from whichever staff holds them
            tempos = [ln for _, ls in staves for ln in ls if ln[0] == "Tempo"]
            w.tempo_marks = bool(tempos) and any(k == "Tempo" for k, _ in lines)
        for kind, f in lines:
            w.feed(kind, f)
        writers.append(w)

    def staff_block(w: StaffWriter) -> str:
        var = re.sub(r"[^A-Za-z]", "", w.name) or "staff"
        block = (f'    \\new Staff = "{var}" \\with {{ instrumentName = {ly_text(w.name)} }} {{\n'
                 f"{w.music()}\n    }}\n")
        if w.lyrics:
            block += f'    \\new Lyrics \\lyricsto "{var}v" {{ {w.lyrics} }}\n'
            block = block.replace(f'\\new Staff = "{var}" \\with {{ instrumentName = {ly_text(w.name)} }} {{\n',
                                  f'\\new Staff = "{var}" \\with {{ instrumentName = {ly_text(w.name)} }} '
                                  f'\\new Voice = "{var}v" {{\n', 1)
        return block

    choir = [w for w in writers if w.name not in piano]
    keys = [w for w in writers if w.name in piano]
    body = "  \\new ChoirStaff <<\n" + "".join(staff_block(w) for w in choir) + "  >>\n"
    if keys:
        body += "  \\new PianoStaff <<\n" + "".join(staff_block(w) for w in keys) + "  >>\n"
    return f'''\\version "2.24.0"
\\header {{ title = {ly_text(title)} tagline = ##f }}
\\paper {{ #(set-paper-size "a4") }}
\\layout {{
  \\context {{ \\Score
    barNumberVisibility = #all-bar-numbers-visible
    \\override BarNumber.break-visibility = ##(#t #t #t)
    \\override BarNumber.font-size = #-1
  }}
  \\context {{ \\Lyrics \\override LyricText.font-name = "Malgun Gothic" }}
}}
\\score {{
<<
{body}>>
}}
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nwc")
    ap.add_argument("-o", "--out", required=True, help=".ly file to write")
    ap.add_argument("--piano", default="RH,LH", help="staves to set as a piano grand staff")
    ap.add_argument("--title", help="default: the file name")
    ap.add_argument("--lyric-edit", action="append", default=[],
                    help='STAFF:old=new, as nwc_to_ustx.py --lyric-edit, e.g. "S:Ah (ah) 주=Ah (ah) _ _ _ 주"')
    ap.add_argument("--spoken", help="syllables that are spoken or shouted, printed with x noteheads "
                                     "(comma-separated, e.g. 허이)")
    ap.add_argument("--spoken-bars", help="bar ranges spoken on every vocal staff, e.g. 60-63,153-156")
    ap.add_argument("--pdf", action="store_true", help="also engrave the PDF with LilyPond")
    ap.add_argument("--lilypond", default=r"G:\Hobby\lilypond\lilypond-2.26.0", help="LilyPond folder")
    args = ap.parse_args()
    text = nwctxt_from_file(args.nwc)
    edits: dict[str, list[str]] = {}
    for e in args.lyric_edit:
        staff, rule = e.split(":", 1)
        edits.setdefault(staff, []).append(rule)
    spoken: dict[str, list] = {}
    if args.spoken or args.spoken_bars:
        from speechpiano.nwc import parse_nwctxt
        words = set(args.spoken.split(",")) if args.spoken else set()
        bars = [tuple(int(x) for x in r.split("-")) if "-" in r else (int(r), int(r))
                for r in (args.spoken_bars or "").split(",") if r]
        piano = set(args.piano.split(","))
        song = parse_nwctxt(text, edits)
        for name in song.staff_names:
            # A tied note is one event: its span covers every note of the tie.
            spoken[name] = [(Fraction(e.beat).limit_denominator(96), Fraction(e.beat + e.beats).limit_denominator(96))
                            for e in song.staff(name).events if e.midi is not None and (
                                e.syllable in words or (name not in piano and any(a <= e.bar <= b for a, b in bars)))]
    ly = convert(text, [s for s in args.piano.split(",") if s], args.title or Path(args.nwc).stem, edits, spoken)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ly, encoding="utf-8")
    print(f"-> {out}")
    if args.pdf:
        exe = Path(args.lilypond) / "bin" / "lilypond.exe"
        r = subprocess.run([str(exe), "-o", str(out.with_suffix("")), str(out)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        sys.stderr.write(r.stderr[-4000:])
        if r.returncode != 0:
            raise SystemExit(f"lilypond failed ({r.returncode})")
        print(f"-> {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
