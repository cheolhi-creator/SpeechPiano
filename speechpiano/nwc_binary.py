"""Decode binary NoteWorthy Composer files (formats 1.30-2.05) to nwctxt text.

NoteWorthy 2.7x files carry an nwctxt copy that speechpiano.nwc reads directly; older
files (and some re-saved ones) are binary only. binary_to_nwctxt() turns those into the
same text form, so read_nwc() handles both. Written from the format as documented by
reading nwc-viewer's parser (github.com/zz85/nwc-viewer); covers what the reader and
the score tools use (staves, clefs, keys, time signatures, tempos, bars, notes, chords
with split voices, rests, ties, slurs, triplets, grace notes, lyrics) and skips the
rest (dynamics, text, pedals, ...) after reading past it.
"""
from __future__ import annotations

import struct
import zlib

V130, V150, V155, V170, V175 = 0x011E, 0x0132, 0x0137, 0x0146, 0x014B
V200, V201, V202, V205, V275 = 0x0200, 0x0201, 0x0202, 0x0205, 0x024B
SUPPORTED = {V130, V150, V155, V170, V175, V200, V201, V202, V205}

HEADER = b"[NoteWorthy ArtWare]\0\0\0[NoteWorthy Composer]\0"
DUR_NAMES = ["Whole", "Half", "4th", "8th", "16th", "32nd", "64th"]
CLEF_TYPES = ["Treble", "Bass", "Alto", "Tenor", "Percussion"]
OCTAVE_SHIFTS = ["", "Octave Up", "Octave Down"]
TEMPO_BASES = ["Eighth", "Eighth Dotted", "Quarter", "Quarter Dotted", "Half", "Half Dotted"]
ACCIDENTALS = ["#", "b", "n", "x", "v", ""]
STEPS = "ABCDEFG"                      # key signature bit i = letter STEPS[i]
SHARP_ORDER, FLAT_ORDER = "FCGDAEB", "BEADGCF"

# object types
CLEF, KEY, BAR, ENDING, INSTRUMENT, TIMESIG, TEMPO, DYNAMIC, NOTE, REST, NOTE_CM = range(11)
PEDAL, FLOWDIR, MPC, TEMPVAR, DYNVAR, PERFORM, TEXT, REST_CM, USER, SPACER = range(11, 21)


def decode_text(b: bytes) -> str:
    for enc in ("utf-8", "cp949", "cp1252"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    return b.decode("latin-1")


def guess_encoding(samples: list[bytes]) -> str:
    """One encoding for the whole file: short CP949 syllables can pass as UTF-8 by chance,
    so decide on the longer strings (title, author) rather than string by string."""
    text = b" ".join(x for x in samples if any(c > 0x7F for c in x))
    if not text:
        return "cp949"
    for enc in ("utf-8", "cp949", "cp1252"):
        try:
            text.decode(enc)
            return enc
        except UnicodeDecodeError:
            pass
    return "latin-1"


class Reader:
    def __init__(self, data: bytes):
        self.b, self.pos = data, 0
        self.encoding: str | None = None

    def u8(self) -> int:
        v = self.b[self.pos]
        self.pos += 1
        return v

    def i8(self) -> int:
        return struct.unpack_from("<b", self.b, self._adv(1))[0]

    def i16(self) -> int:
        return struct.unpack_from("<h", self.b, self._adv(2))[0]

    def u16(self) -> int:
        return struct.unpack_from("<H", self.b, self._adv(2))[0]

    def raw(self, n: int) -> bytes:
        return self.b[self._adv(n):self.pos]

    def skip(self, n: int) -> None:
        self._adv(n)

    def _adv(self, n: int) -> int:
        if self.pos + n > len(self.b):
            raise ValueError(f"unexpected end of data at {self.pos:#x}")
        p = self.pos
        self.pos += n
        return p

    def raw_string(self) -> bytes:
        end = self.b.index(b"\0", self.pos)
        s = self.b[self.pos:end]
        self.pos = end + 1
        return s

    def string(self) -> str:
        raw = self.raw_string()
        return raw.decode(self.encoding, errors="replace") if self.encoding else decode_text(raw)

    def word(self) -> str:
        """A margin value: up to a space or NUL."""
        start = self.pos
        while self.pos < len(self.b) and self.b[self.pos] > 32:
            self.pos += 1
        s = self.b[start:self.pos].decode("latin-1")
        self.pos += 1
        return s

    def skip_zeros(self) -> None:
        while self.pos < len(self.b) and self.b[self.pos] == 0:
            self.pos += 1


# --- objects -----------------------------------------------------------------

class Obj:
    def __init__(self, kind: int):
        self.kind, self.children = kind, []


def read_object(r: Reader, v: int) -> Obj:
    if v >= V205:
        kind = r.u8()
        r.skip(1)
    else:
        kind = r.i16()
    o = Obj(kind)
    if v >= V170:
        o.visible = r.u8()
    if kind == CLEF:
        o.clef, o.shift = r.i16(), r.i16()
    elif kind == KEY:
        o.flat = r.u8(); r.skip(1)
        o.sharp = r.u8(); r.skip(7)
        if v >= V205:
            o.tonic = r.i16()
    elif kind == BAR:
        o.style, o.repeat = r.u8(), r.u8()
    elif kind == ENDING:
        r.skip(2 + (3 if v >= V205 else 0))
    elif kind == INSTRUMENT:
        if v < V170:
            r.skip(6)
        elif v < V200:
            r.skip(8)
        else:
            r.skip(8); r.string(); r.skip(9)
    elif kind == TIMESIG:
        o.beats, o.beat_type, o.style = r.i16(), r.i16(), r.i16()
    elif kind == TEMPO:
        r.i8(); r.u8()
        o.value, o.base = r.i16(), r.u8()
        if v < V170:
            r.skip(2)
        o.text = r.string()
    elif kind == DYNAMIC:
        r.skip(7 if v >= V170 else 6)
    elif kind == NOTE:
        o.duration = r.u8()
        o.data2 = r.raw(3)
        o.attr1 = r.raw(2)
        o.pos = r.i8()
        o.attr2 = r.raw(1)
        if v <= V170:
            r.skip(2)
        if v >= V200 and o.attr2[0] & 0x40:
            r.skip(1)                                   # stem length
    elif kind in (REST, REST_CM):
        o.duration = r.u8()
        o.data2 = r.raw(5)
        if v > V150:
            r.i16()                                     # vertical offset
        if kind == REST_CM:
            o.count = r.i16()
    elif kind == NOTE_CM:
        o.data1 = r.raw(12 if v <= V170 else 8)
        if v >= V200 and o.data1[7] & 0x40:
            r.skip(1)
        o.count = r.i16()
    elif kind == PEDAL:
        r.skip(3 if v >= V170 else (4 if v <= V155 else 2))
    elif kind == FLOWDIR:
        r.skip(4 if v >= V170 else 2)
    elif kind == MPC:
        r.skip(2 + (0x1E if v <= V155 else 32))
    elif kind == TEMPVAR:
        r.skip(4)
    elif kind in (DYNVAR, PERFORM):
        r.skip(3 if v >= V170 else 2)
    elif kind == TEXT:
        r.skip(3 if v >= V170 else 2)
        o.text = r.string()
    elif kind == SPACER:
        r.skip((2 if v >= V205 else 1) + 2)
    else:
        raise ValueError(f"unknown object type {kind} at {r.pos:#x}")
    if kind in (NOTE_CM, REST_CM):
        o.children = [read_object(r, v) for _ in range(o.count)]
    return o


def note_dur(o: Obj) -> str:
    """Dur: value of a note (or rest) object."""
    if o.kind == NOTE:
        dot_byte, tri = o.attr1[0], o.data2[1] & 0x0C
    else:
        dot_byte, tri = o.data2[3], o.data2[1] & 0x0C
    parts = [DUR_NAMES[o.duration & 0x0F] if (o.duration & 0x0F) < len(DUR_NAMES) else "4th"]
    if dot_byte & 0x01:
        parts.append("DblDotted")
    elif dot_byte & 0x04:
        parts.append("Dotted")
    parts += {0x04: ["Triplet=First"], 0x08: ["Triplet"], 0x0C: ["Triplet=End"]}.get(tri, [])
    if o.kind == NOTE:
        slur = o.attr1[1] & 0x03                         # 1 start, 2 end, 3 middle
        if slur in (1, 3):
            parts.append("Slur")
        if o.attr1[1] & 0x20:
            parts.append("Grace")
        if o.attr1[0] & 0x02:
            parts.append("Staccato")
        if o.attr1[0] & 0x20:
            parts.append("Accent")
    return ",".join(parts)


def note_pos(o: Obj) -> str:
    acc = o.attr2[0] & 0x07
    return (ACCIDENTALS[acc] if acc < len(ACCIDENTALS) else "") + str(-o.pos) + ("^" if o.attr1[0] & 0x10 else "")


def lyric_opt(o: Obj) -> str:
    flag = ((o.data2[1] >> 7) & 1) | ((o.data2[2] & 1) << 1)
    return {1: "Lyric=Always", 2: "Lyric=Never"}.get(flag, "")


def stem(o: Obj) -> int:
    return (o.data2[1] & 0x30) >> 4


def key_signature(o: Obj) -> str:
    names = [s + "#" for s in SHARP_ORDER if o.sharp >> STEPS.index(s) & 1]
    names += [s + "b" for s in FLAT_ORDER if not o.sharp and o.flat >> STEPS.index(s) & 1]
    return ",".join(names) or "C"


def object_line(o: Obj) -> str | None:
    if o.kind == CLEF:
        shift = OCTAVE_SHIFTS[o.shift] if 0 <= o.shift < len(OCTAVE_SHIFTS) else ""
        return f"|Clef|Type:{CLEF_TYPES[o.clef] if 0 <= o.clef < 5 else 'Treble'}" + (f"|OctaveShift:{shift}" if shift else "")
    if o.kind == KEY:
        return f"|Key|Signature:{key_signature(o)}"
    if o.kind == TIMESIG:
        sig = {1: "Common", 2: "AllaBreve"}.get(o.style, f"{o.beats}/{1 << o.beat_type}")
        return f"|TimeSig|Signature:{sig}"
    if o.kind == TEMPO:
        base = TEMPO_BASES[o.base] if o.base < len(TEMPO_BASES) else "Quarter"
        return f"|Tempo|Tempo:{o.value}" + (f"|Base:{base}" if base != "Quarter" else "") + (
            f'|Text:"{o.text}"' if o.text else "")
    if o.kind == BAR:
        return "|Bar"
    if o.kind == TEXT:
        return f'|Text|Text:"{o.text}"'
    if o.kind == NOTE:
        opts = lyric_opt(o)
        return f"|Note|Dur:{note_dur(o)}|Pos:{note_pos(o)}" + (f"|Opts:{opts}" if opts else "")
    if o.kind == REST:
        return f"|Rest|Dur:{note_dur(o)}"
    if o.kind == NOTE_CM:
        notes = [c for c in o.children if c.kind == NOTE]
        if not notes:
            return None
        first = notes[0]
        main = [n for n in notes if note_dur(n) == note_dur(first) and stem(n) == stem(first)]
        second = [n for n in notes if n not in main]
        order = lambda ns: ",".join(note_pos(n) for n in sorted(ns, key=lambda n: -n.pos))
        line = f"|Chord|Dur:{note_dur(first)}|Pos:{order(main)}"
        if second:
            line += f"|Dur2:{note_dur(second[0])}|Pos2:{order(second)}"
        opts = lyric_opt(first)
        return line + (f"|Opts:{opts}" if opts else "")
    if o.kind == REST_CM:
        notes = [c for c in o.children if c.kind == NOTE]
        line = f"|RestChord|Dur:{note_dur(o)}"
        if notes:
            line += f"|Dur2:{note_dur(notes[0])}|Pos2:" + ",".join(note_pos(n) for n in sorted(notes, key=lambda n: -n.pos))
        return line
    return None


# --- file --------------------------------------------------------------------

def read_staff(r: Reader, v: int) -> dict:
    st = {"name": r.string()}
    if v >= V200:
        st["label"] = r.string()
        r.string()                                      # instrument name
        if v >= V205:
            r.string()
    st["group"] = r.string()
    r.u8()                                              # ending bar
    st["muted"] = bool(r.u8() & 1)
    r.skip(1)
    st["channel"] = r.u8()
    r.skip(1 + 1 + 1 + 1 + 3)
    st["patch"] = r.u8()
    if v >= V155:
        r.skip(1)
    if v >= V200:
        r.skip(8)
    r.u8(); r.skip(1)                                   # staff type, style
    r.i16(); r.i16()                                    # boundaries
    if v >= V175:
        r.u8()                                          # lines
    st["layer_with_next"] = bool(r.u16() & 1)
    st["transposition"] = r.i16() if v >= V150 else 0
    r.skip(4)                                           # volume, pan
    if v <= V155:
        r.skip(2)
    else:
        r.skip(3)
    n_lyrics = r.i16()
    if n_lyrics & 0xFFFF == 0xCDCD:
        n_lyrics = 0
    if n_lyrics > 0 and v >= V150:
        r.skip(4)
    st["lyrics"] = []
    for _ in range(n_lyrics):
        size = r.i16()
        if size > 0:
            r.skip(2)
            start = r.pos
            r.skip(2)
            # Each syllable is NUL-terminated and carries the separator before it
            # (a space, or CR for a line break) at its start.
            syllables = []
            while True:
                s = r.string()
                if not s:
                    break
                syllables.append(s)
            st["lyrics"].append("".join(syllables))
            r.pos = start + size
        else:
            st["lyrics"].append("")
    if n_lyrics > 0:
        r.skip(2)
    r.skip(2)
    count = r.i16()
    if v > V150:
        count -= 2
    objs = [read_object(r, v) for _ in range(count)]
    if v >= V205:                       # a few objects past the count (the closing bar)
        while r.pos + 1 < len(r.b) and r.b[r.pos] <= 23 and r.b[r.pos + 1] == 0:
            objs.append(read_object(r, v))
    elif v > V150 and objs and objs[-1].kind in (NOTE_CM, REST_CM):
        for _ in range(2):              # the count's -2 is wrong after a chord
            if r.pos + 1 >= len(r.b) or struct.unpack_from("<h", r.b, r.pos)[0] not in range(0, 19):
                break
            objs.append(read_object(r, v))
    st["objects"] = objs
    return st


def read_binary(data: bytes) -> dict:
    """Parse a binary NWC (compressed or not) into {version, title, ..., staves}."""
    if data.startswith(b"[NWZ]"):
        data = zlib.decompress(data[6:])
    if not data.startswith(HEADER):
        raise ValueError("not a NoteWorthy Composer file")
    r = Reader(data)
    r.pos = len(HEADER)
    r.skip_zeros()
    v = r.u16()
    if v not in SUPPORTED:
        raise ValueError(f"NoteWorthy format {v >> 8}.{v & 0xFF:02d} is not supported here")
    song = {"version": v}
    r.skip(1); r.skip_zeros(); r.string(); r.skip_zeros(); r.string()
    if v >= V200:
        r.skip(8)
    else:
        r.skip_zeros()
    r.i16()
    title, author = r.raw_string(), r.raw_string()
    r.encoding = guess_encoding([title, author])
    song["encoding"] = r.encoding
    song["title"], song["author"] = title.decode(r.encoding, "replace"), author.decode(r.encoding, "replace")
    song["lyricist"] = r.string() if v >= V200 else ""
    song["copyright1"], song["copyright2"], song["comment"] = r.string(), r.string(), r.string()
    r.skip(2 + 5 + 1 + 1)
    song["start_bar"] = r.i16()
    if v >= V130:
        for _ in range(4):
            r.word()
    r.skip(1 + 2)
    if v > V130:
        r.skip(32 + 1)
    if v >= V200:
        r.string()
    r.i16()                                             # staff size
    for _ in range(0 if v <= V130 else (10 if v <= V170 else 12)):
        r.string(); r.skip(4)
    if v == V170 and r.b[r.pos] not in (0, 0xFF):
        for _ in range(2):
            r.string(); r.skip(4)
    r.skip(1 + 1 + 2)
    if v >= V205:
        r.skip(14)
    elif v >= V200:
        def plausible(p):
            n = r.b[p] | r.b[p + 1] << 8
            return 0 < n <= 256 and (r.b[p + 2] == 0 or r.b[p + 2] >= 0x20)
        if not plausible(r.pos) or plausible(r.pos + 1):
            r.skip(1)
    n_staves = r.i16()
    song["staves"] = [read_staff(r, v) for _ in range(n_staves)]
    song["unread_bytes"] = len(r.b) - r.pos
    return song


def binary_to_nwctxt(data: bytes) -> str:
    song = read_binary(data)
    q = lambda s: '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    out = ["!NoteWorthyComposer(2.75)",
           f"|SongInfo|Title:{q(song['title'])}|Author:{q(song['author'])}|Lyricist:{q(song['lyricist'])}"]
    for st in song["staves"]:
        out.append(f"|AddStaff|Name:{q(st['name'])}|Label:{q(st.get('label', ''))}|Group:{q(st['group'])}")
        out.append(f"|StaffProperties|Muted:{'Y' if st['muted'] else 'N'}|Channel:{st['channel'] + 1}")
        for i, text in enumerate(st["lyrics"]):
            if text.strip():
                # Quote first, then line breaks (CR, LF or both) become nwctxt's \n escape
                # (quoting after would double its backslash).
                text = q(text.replace("\r\n", "\n").replace("\r", "\n")).replace("\n", "\\n")
                out.append(f"|Lyric{i + 1}|Text:{text}")
        out += [line for o in st["objects"] if (line := object_line(o))]
    out.append("!NoteWorthyComposer-End")
    return "\n".join(out) + "\n"
