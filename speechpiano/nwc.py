"""Read NoteWorthy Composer files (.nwc 2.7x, or exported .nwctxt): one staff's notes,
rests and lyric syllables.

    >>> song = read_nwc("song.nwc")
    >>> song.staff_names                       # ['S', 'A', 'T', 'B', 'RH', 'LH']
    >>> events = song.staff("B").events        # notes and rests with times, pitches, syllables

.nwc 2.75 files are "[NWZ]" + zlib, and the decompressed file carries the nwctxt text.
Older binary-only .nwc files are not supported (export them as .nwctxt).

Lyrics: each note takes the next syllable of Lyric1, except notes that continue a slur
or a tie (melisma) and grace notes. A "_" syllable is a melisma placeholder.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

DUR_BEATS = {"Whole": 4.0, "Half": 2.0, "4th": 1.0, "8th": 0.5, "16th": 0.25, "32nd": 0.125, "64th": 0.0625}
# MIDI note on the middle staff line, per clef.
# Tempo marks' beat unit, as NoteWorthy writes it (Base:...), in quarter notes.
TEMPO_BASE = {"Eighth": 0.5, "Eighth Dotted": 0.75, "Quarter": 1.0, "Quarter Dotted": 1.5,
              "Half": 2.0, "Half Dotted": 3.0}
CLEF_MIDDLE = {"Treble": ("B", 4), "Bass": ("D", 3), "Alto": ("C", 4), "Tenor": ("A", 3), "Percussion": ("D", 3)}
LETTERS = "CDEFGAB"
SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACC = {"#": 1, "b": -1, "n": 0, "x": 2, "v": -2}


@dataclass
class Event:
    bar: int                 # 1-based bar number (a pickup bar counts as a bar)
    beat: float              # start, in quarter notes from the song start
    beats: float             # length in quarter notes (ties merged into the first note)
    start: float             # seconds
    seconds: float
    midi: int | None         # None for a rest
    syllable: str | None = None   # lyric syllable starting on this note
    melisma: bool = False    # continues the previous note's syllable (slur)


@dataclass
class Staff:
    name: str
    events: list[Event] = field(default_factory=list)
    lyrics: list[str] = field(default_factory=list)
    # Every sounding pitch, chords included (events keep only a chord's first pitch, the
    # sung line): (start beat, length in beats, MIDI), ties merged per pitch.
    pitches: list[tuple[float, float, int]] = field(default_factory=list)


@dataclass
class Song:
    staves: dict[str, Staff]
    tempos: list[tuple[float, float]] = field(default_factory=lambda: [(0.0, 120.0)])  # (beat, quarter notes/min)

    @property
    def staff_names(self) -> list[str]:
        return list(self.staves)

    def staff(self, name: str) -> Staff:
        return self.staves[name]

    def seconds(self, beat: float) -> float:
        """Song time at a beat, through the tempo map."""
        t = 0.0
        for (b0, q), (b1, _) in zip(self.tempos, self.tempos[1:] + [(float("inf"), 0.0)]):
            if beat <= b0:
                break
            t += (min(beat, b1) - b0) * 60 / q
        return t


def nwctxt_from_file(path: str | Path) -> str:
    """The nwctxt text of a .nwc: its embedded copy (2.7x), or decoded from the binary
    format (1.30-2.05, speechpiano.nwc_binary)."""
    raw = Path(path).read_bytes()
    data = zlib.decompress(raw[6:]) if raw.startswith(b"[NWZ]") else raw
    i = data.find(b"!NoteWorthyComposer")
    if i < 0:
        from .nwc_binary import binary_to_nwctxt
        return binary_to_nwctxt(raw)
    return data[i:].decode("utf-8", errors="replace")


def _fields(line: str) -> tuple[str, dict[str, str]]:
    parts = line.strip().split("|")[1:]
    kind, out = parts[0], {}
    for p in parts[1:]:
        if ":" in p:
            k, v = p.split(":", 1)
            out[k] = v
    return kind, out


def _beats(dur: str) -> float:
    flags = dur.split(",")
    b = DUR_BEATS[flags[0]]
    if "DblDotted" in flags:
        b *= 1.75
    elif "Dotted" in flags:
        b *= 1.5
    if any(f.startswith("Triplet") for f in flags):
        b *= 2 / 3
    return b


def _lyric_syllables(text: str) -> list[str]:
    text = text.strip('"').replace("\\n", " ").replace("\\r", " ")
    return [t for t in re.split(r"[\s\-]+", text) if t]


def parse_nwctxt(text: str, lyric_edits: dict[str, list[str]] | None = None) -> Song:
    """lyric_edits: per staff, rules "old tokens=new tokens" applied once each to the
    staff's lyric syllables before they are attached to notes, e.g. holds the text lacks:
    {"S": ["Ah (ah) 주=Ah (ah) _ _ _ 주"]}."""
    staves: dict[str, Staff] = {}
    cur: Staff | None = None
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        kind, f = _fields(line)
        if kind == "AddStaff":
            cur = Staff(f.get("Name", str(len(staves))).strip('"'))
            staves[cur.name] = cur
            cur._lines = []  # type: ignore[attr-defined]
        elif cur is not None:
            cur._lines.append((kind, f))  # type: ignore[attr-defined]
    tempos: list[tuple[float, float]] = []
    for st in staves.values():
        tempos += _interpret(st, (lyric_edits or {}).get(st.name, []))
    # Tempo marks usually sit in one staff but apply to all: one song-wide tempo map.
    tempos = sorted(set(tempos)) or [(0.0, 120.0)]
    if tempos[0][0] > 0:
        tempos.insert(0, (0.0, tempos[0][1]))
    tb = [b for b, _ in tempos]
    ts = [0.0]
    for (b0, q0), (b1, _) in zip(tempos, tempos[1:]):
        ts.append(ts[-1] + (b1 - b0) * 60 / q0)

    def sec(beat: float) -> float:
        import bisect
        i = bisect.bisect_right(tb, beat) - 1
        return ts[i] + (beat - tb[i]) * 60 / tempos[i][1]

    for st in staves.values():
        for ev in st.events:
            ev.start = sec(ev.beat)
            ev.seconds = sec(ev.beat + ev.beats) - ev.start
    return Song(staves, tempos)


def edit_lyrics(lyrics: list[str], rules: list[str]) -> list[str]:
    """Replace runs of tokens matching each rule's left side by its right side: the first
    run, or the runs listed by a trailing "#2,3" (counted as the text stands then)."""
    lyrics = list(lyrics)
    for rule in rules:
        which = [1]
        m = re.search(r"\s#([\d,]+)\s*$", rule)
        if m:
            which = [int(k) for k in m.group(1).split(",")]
            rule = rule[:m.start()]
        old, new = (side.split() for side in rule.split("="))
        found = [i for i in range(len(lyrics) - len(old) + 1) if lyrics[i:i + len(old)] == old]
        if not found or max(which) > len(found):
            raise ValueError(f"lyric edit {rule!r}: {' '.join(old)} found {len(found)} times, wanted #{which}")
        for k in sorted(which, reverse=True):
            i = found[k - 1]
            lyrics[i:i + len(old)] = new
    return lyrics


def _interpret(st: Staff, lyric_edits: list[str] = ()) -> list[tuple[float, float]]:
    """Fills st.events (times in beats; seconds set later) and returns its tempo marks."""
    clef, octave_shift = CLEF_MIDDLE["Treble"], 0
    key: dict[str, int] = {}
    bar_acc: dict[tuple[str, int], int] = {}
    beat, bar, tempos = 0.0, 1, []
    lyrics: list[str] = []
    prev_slur = prev_tie = False
    tied_to: Event | None = None
    open_ties: dict[tuple[str, int], list] = {}   # by staff position
    bar_beats = 4.0
    for kind, f in st._lines:  # type: ignore[attr-defined]
        if kind == "Clef":
            clef = CLEF_MIDDLE.get(f.get("Type", "Treble"), CLEF_MIDDLE["Treble"])
            octave_shift = {"Octave Up": 12, "Octave Down": -12}.get(f.get("OctaveShift", ""), 0)
        elif kind == "Key":
            key = {s[0]: ACC[s[1]] for s in f.get("Signature", "C").split(",") if len(s) == 2}
        elif kind == "TimeSig":
            sig = f.get("Signature", "4/4")
            num, den = {"Common": (4, 4), "AllaBreve": (2, 2)}.get(sig) or map(int, sig.split("/"))
            bar_beats = num * 4 / den
        elif kind == "Tempo":
            base = f.get("Base", "Quarter")
            base = TEMPO_BASE[base] if base in TEMPO_BASE else _beats(base)
            tempos.append((beat, float(f.get("Tempo", 120)) * base))
        elif kind == "Lyric1":
            lyrics = _lyric_syllables(f.get("Text", ""))
        elif kind == "Bar":
            bar += 1
            bar_acc = {}
        elif kind in ("Note", "Chord", "Rest", "RestChord"):
            dur = f.get("Dur", "4th")
            if "Grace" in dur.split(","):
                continue
            b = _beats(dur)
            if kind == "Rest" and dur == "Whole":
                b = bar_beats          # a whole rest fills its bar, whatever the time signature
            if kind == "Rest" or (kind == "RestChord" and "Pos2" not in f):
                st.events.append(Event(bar, beat, b, 0.0, 0.0, None))
                prev_slur = prev_tie = False
                tied_to = None
            else:
                def pitch(token: str) -> tuple[int, bool, tuple[str, int]]:
                    """MIDI, tied-to-next, and the staff position (letter, octave). A note
                    tied from the previous one at the same position keeps that note's
                    pitch: NoteWorthy carries the accidental over the tie, across bar
                    lines and key changes."""
                    m = re.match(r"([#bnxv]?)(-?\d+)(\^?)", token)
                    acc, step = m.group(1), int(m.group(2))
                    letter0, octave0 = clef
                    idx = LETTERS.index(letter0) + step
                    letter, octv = LETTERS[idx % 7], octave0 + idx // 7
                    if acc:
                        bar_acc[(letter, octv)] = ACC[acc]
                    held = open_ties.get((letter, octv))
                    if not acc and held is not None and abs(held[0] + held[1] - beat) < 1e-6:
                        return held[2], m.group(3) == "^", (letter, octv)
                    alter = bar_acc.get((letter, octv), key.get(letter, 0))
                    midi = 12 * (octv + 1) + SEMI[letter] + alter + octave_shift
                    return midi, m.group(3) == "^", (letter, octv)

                # A split chord (Dur2/Pos2) holds its second set for its own length;
                # the score moves on by the shorter one.
                # A RestChord is a rest in one voice over notes (Pos2) in the other.
                sets = [] if kind == "RestChord" else [(f.get("Pos", "0"), b)]
                if "Pos2" in f:
                    b2 = _beats(f.get("Dur2", dur))
                    sets.append((f["Pos2"], b2))
                    b = min(b, b2)
                first_midi, first_tie, first_place = pitch(sets[0][0].split(",")[0])
                still_open = {}
                for tokens, length in sets:
                    for tok in tokens.split(","):
                        p, tied, place = pitch(tok)
                        held = open_ties.pop(place, None)
                        if held is not None and abs(held[0] + held[1] - beat) < 1e-6:
                            held[1] += length
                        else:
                            held = [beat, length, p]
                            st.pitches.append(held)  # type: ignore[arg-type]
                        if tied:
                            still_open[place] = held
                open_ties = still_open
                midi, tie = first_midi, first_tie
                if prev_tie and tied_to is not None and tied_to.midi == midi:
                    tied_to.beats += b
                else:
                    ev = Event(bar, beat, b, 0.0, 0.0, midi, melisma=prev_slur)
                    st.events.append(ev)
                    tied_to = ev
                prev_slur = "Slur" in dur.split(",")
                prev_tie = tie
            beat += b
    if lyric_edits:
        lyrics = edit_lyrics(lyrics, list(lyric_edits))
    st.lyrics = lyrics
    st.pitches = [tuple(p) for p in st.pitches]
    # Attach syllables: every note that starts a syllable takes the next one. A "_"
    # syllable takes a note without starting one: the note holds the previous vowel.
    i = 0
    for ev in st.events:
        if ev.midi is None or ev.melisma:
            continue
        if i < len(lyrics) and lyrics[i] == "_":
            ev.melisma = True
            i += 1
        elif i < len(lyrics):
            ev.syllable = lyrics[i]
            i += 1
    del st._lines  # type: ignore[attr-defined]
    return tempos


def read_nwc(path: str | Path, lyric_edits: dict[str, list[str]] | None = None) -> Song:
    """A .nwc (2.7x) or .nwctxt file; lyric_edits as in parse_nwctxt."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace") if p.suffix.lower() == ".nwctxt" else nwctxt_from_file(p)
    return parse_nwctxt(text, lyric_edits)
