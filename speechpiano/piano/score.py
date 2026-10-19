"""Note lists: the piano's input format.

A note list is a plain text file, one note per line, in seconds:

    # start  duration  note  velocity
    0.000    0.500     C4    80
    0.000    0.500     E4    64
    0.500    1.000     60    100        # MIDI numbers work too (60 = C4)

- start, duration: seconds (floats). Notes may overlap freely (chords, re-strikes).
- note: a name (C4, F#3, Bb2, A0..C8; C4 = middle C = MIDI 60) or a MIDI number 21-108.
- velocity: key strike strength, 1-127 like MIDI (decimals allowed and kept; MIDI export
  rounds). It sets loudness and brightness.
- Columns are separated by whitespace or commas; ``#`` at the start of a line or after
  whitespace starts a comment (so ``F#3`` is still a note name); a header row
  (``start,duration,note,velocity``) is skipped.

Times are absolute rather than in beats, so a note list can describe speech-rate
material (tens of strikes per second) as easily as music. ``write_midi`` exports the
same notes as a Standard MIDI File for playback on any real piano sound.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

LOWEST_KEY, HIGHEST_KEY = 21, 108  # A0 .. C8: the 88 keys
NUM_KEYS = HIGHEST_KEY - LOWEST_KEY + 1

_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]*)(-?\d)$")
_COMMENT_RE = re.compile(r"(^|\s)#.*$")  # '#' after whitespace; 'F#3' is a note


@dataclass
class Note:
    start: float      # seconds
    duration: float   # seconds the key is held
    key: int          # MIDI note number, 21 (A0) .. 108 (C8)
    velocity: float   # 1..127

    @property
    def end(self) -> float:
        return self.start + self.duration


def note_number(name: str | int) -> int:
    """'C4' -> 60, 'F#3' -> 54, 'Bb2' -> 46, '69' -> 69."""
    if isinstance(name, int):
        key = name
    elif name.strip().lstrip("-").isdigit():
        key = int(name)
    else:
        m = _NOTE_RE.match(name.strip())
        if not m:
            raise ValueError(f"bad note name {name!r}")
        letter, accidentals, octave = m.groups()
        key = 12 * (int(octave) + 1) + _STEPS[letter.upper()] + accidentals.count("#") - accidentals.count("b")
    if not LOWEST_KEY <= key <= HIGHEST_KEY:
        raise ValueError(f"note {name!r} is outside the piano's range A0-C8")
    return key


def note_name(key: int) -> str:
    return f"{_NAMES[key % 12]}{key // 12 - 1}"


def key_frequency(key: int | float) -> float:
    """Equal-tempered fundamental, A4 = 440 Hz."""
    return 440.0 * 2.0 ** ((key - 69) / 12.0)


def parse_notes(text: str) -> list[Note]:
    notes = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = _COMMENT_RE.sub("", line).strip()
        if not line:
            continue
        cols = [c for c in re.split(r"[\s,;]+", line) if c]
        if cols[0].lower() == "start":
            continue
        if len(cols) != 4:
            raise ValueError(f"line {lineno}: expected 'start duration note velocity', got {line!r}")
        try:
            start, dur, vel = float(cols[0]), float(cols[1]), float(cols[3])
            key = note_number(cols[2])
        except ValueError as e:
            raise ValueError(f"line {lineno}: {e}") from None
        if dur <= 0 or start < 0:
            raise ValueError(f"line {lineno}: start must be >= 0 and duration > 0")
        notes.append(Note(start, dur, key, min(max(vel, 1.0), 127.0)))
    return notes


def read_notes(path: str | Path) -> list[Note]:
    return parse_notes(Path(path).read_text(encoding="utf-8"))


def format_notes(notes: Iterable[Note]) -> str:
    lines = ["# start  duration  note  velocity"]
    for n in sorted(notes, key=lambda n: (n.start, n.key)):
        lines.append(f"{n.start:.4f} {n.duration:.4f} {note_name(n.key):<4s} {n.velocity:.2f}")
    return "\n".join(lines) + "\n"


def write_notes(path: str | Path, notes: Iterable[Note]) -> Path:
    Path(path).write_text(format_notes(notes), encoding="utf-8")
    return Path(path)


def action_report(notes: Iterable[Note], release_gap: float = 0.03) -> dict:
    """How hard a note list is on a real piano action (one actuator per key).

    restrike_ms_*: time between consecutive strikes of the same key.
    restrike_held: share of re-strikes that come before the previous note of that key has
        been released and the key has had release_gap seconds to rise.
    strikes_per_10ms_max: most keys struck in one 10 ms window.
    """
    notes = sorted(notes, key=lambda n: (n.key, n.start))
    gaps, held, windows = [], 0, {}
    for a, b in zip(notes, notes[1:]):
        if a.key == b.key:
            gaps.append(b.start - a.start)
            held += b.start < a.end + release_gap - 1e-9
    for n in notes:
        w = int(n.start * 100 + 1e-6)
        windows[w] = windows.get(w, 0) + 1
    vel = sorted(n.velocity for n in notes)
    span = max((n.end for n in notes), default=0.0)
    pct = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")  # noqa: E731
    gaps.sort()
    return {
        "notes_per_second": len(notes) / span if span else 0.0,
        "restrike_ms_min": 1000 * gaps[0] if gaps else None,
        "restrike_ms_median": 1000 * pct(gaps, 0.5) if gaps else None,
        "restrike_under_65ms": sum(g < 0.065 for g in gaps) / len(gaps) if gaps else 0.0,
        "restrike_held": held / len(gaps) if gaps else 0.0,
        "strikes_per_10ms_max": max(windows.values(), default=0),
        "velocity_min": vel[0] if vel else None,
        "velocity_median": pct(vel, 0.5),
    }


def schedule_for_action(notes: Iterable[Note], latency_base: float = 0.004,
                        latency_per_velocity: float = 0.5) -> list[Note]:
    """Shift each note earlier by its actuator latency, so the hammer reaches the string on
    time: a soft stroke travels slower, latency = latency_base + latency_per_velocity /
    velocity seconds (8 ms at velocity 127, 29 ms at 20, 37 ms at 15 with the defaults,
    which are placeholders to calibrate on the actual instrument). Times are then offset so
    the earliest command is at 0; key-up times stay where they were (durations change)."""
    notes = list(notes)
    lat = [latency_base + latency_per_velocity / max(n.velocity, 1.0) for n in notes]
    offset = max(0.0, max((la - n.start for n, la in zip(notes, lat)), default=0.0))
    return [Note(n.start - la + offset, n.duration + la, n.key, n.velocity) for n, la in zip(notes, lat)]


def write_midi(path: str | Path, notes: Iterable[Note], ticks_per_second: int = 1000) -> Path:
    """Standard MIDI File (format 0, one track, piano program). Tempo is set so one tick
    is 1/ticks_per_second seconds, so times survive exactly."""
    tpq = 500  # ticks per quarter; tempo below makes a quarter last tpq/ticks_per_second s
    usec_per_quarter = round(1e6 * tpq / ticks_per_second)
    events = []  # (tick, order, bytes): note-offs sort before note-ons at the same tick
    for n in notes:
        on, off = round(n.start * ticks_per_second), round(n.end * ticks_per_second)
        vel = int(min(max(round(n.velocity), 1), 127))
        events.append((on, 1, bytes([0x90, n.key, vel])))
        events.append((max(off, on + 1), 0, bytes([0x80, n.key, 0])))
    events.sort(key=lambda e: (e[0], e[1]))

    def vlq(v: int) -> bytes:
        out = [v & 0x7F]
        while v > 0x7F:
            v >>= 7
            out.append((v & 0x7F) | 0x80)
        return bytes(reversed(out))

    track = vlq(0) + b"\xff\x51\x03" + usec_per_quarter.to_bytes(3, "big")
    track += vlq(0) + b"\xc0\x00"  # program 0: acoustic grand piano
    now = 0
    for tick, _, data in events:
        track += vlq(tick - now) + data
        now = tick
    track += vlq(0) + b"\xff\x2f\x00"
    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq) + b"MTrk" + struct.pack(">I", len(track)) + track
    Path(path).write_bytes(data)
    return Path(path)
