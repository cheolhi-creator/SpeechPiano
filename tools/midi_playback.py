"""Simulate playing a fitted note list on a digital piano over a 5-pin DIN MIDI cable
(e.g. a Yamaha YDP-123 behind a USB-MIDI interface), then render it.

What the simulation applies, in order:
  velocity   MIDI velocities are integers 1..127.
  cable      31,250 baud, 10 bits per byte. Every note is a note-on and a note-off
             (note-on with velocity 0), 2 bytes each with running status, so one message
             takes 0.64 ms and the line carries ~780 notes/s at most. Messages queue in time
             order: in a burst, later notes start late. Plus 0-1 ms of USB/interface jitter.
  polyphony  at most VOICES sounding notes (a released note keeps its voice until its damper
             tail ends; undamped treble keys ring on). A new note over the limit steals the
             oldest voice, which is faded out in 5 ms.
The sound of each note is still this project's synthesizer: --seed 1 is the instrument the
fit used (stands in for fitting to recordings of the real piano's own keys), any other seed
is an instrument the fit never heard (stands in for playing an unfitted note list).

python tools/midi_playback.py SRC_DIR OUT_DIR [--voices 64] [--seed 1]
Reads SRC_DIR/*.notes, writes OUT_DIR/<id>.wav (16 kHz), .notes (as played) and
playback.json (delays, stolen voices).
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from speechpiano.piano import Note, read_notes, write_notes  # noqa: E402
from speechpiano.piano.fit import SAMPLE_RATE  # noqa: E402
from speechpiano.piano.synth import PianoSynth  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402

MESSAGE_SECONDS = 2 * 10 / 31250   # 2 bytes (running status) x 10 bits at 31,250 baud
JITTER_SECONDS = 0.001


def through_cable(notes: list[Note], seed: int = 0) -> tuple[list[Note], dict]:
    """Integer velocities and serialized note-on/note-off timing."""
    rng = np.random.default_rng(seed)
    events = []  # (scheduled time, order, note index, is_on)
    for i, n in enumerate(notes):
        events.append((n.start, 1, i, True))
        events.append((n.end, 0, i, False))  # offs first at equal times, as a sequencer sends them
    events.sort()
    free = 0.0
    on, off = {}, {}
    for t, _, i, is_on in events:
        sent = max(t, free)
        free = sent + MESSAGE_SECONDS
        (on if is_on else off)[i] = sent + MESSAGE_SECONDS + rng.uniform(0, JITTER_SECONDS)
    played, delays = [], []
    for i, n in enumerate(notes):
        start = on[i]
        delays.append(start - n.start)
        played.append(Note(start, max(off[i] - start, 0.001), n.key,
                           float(min(max(round(n.velocity), 1), 127))))
    d = np.array(delays) * 1000
    return played, {"delay_ms_median": float(np.median(d)), "delay_ms_p95": float(np.percentile(d, 95)),
                    "delay_ms_max": float(d.max())}


def render_with_voices(synth: PianoSynth, notes: list[Note], voices: int,
                       normalize: float = 0.9) -> tuple[np.ndarray, dict]:
    """Mix notes, letting at most ``voices`` sound at once (oldest voice stolen)."""
    sr = synth.sample_rate
    order = sorted(range(len(notes)), key=lambda i: notes[i].start)
    tones = {i: synth.tone(notes[i].key, notes[i].velocity, notes[i].duration) for i in order}
    starts = {i: int(round(notes[i].start * sr)) for i in order}
    cut = {}
    active = []  # heap of (start sample, note index): oldest first
    stolen = 0
    for i in order:
        s = starts[i]
        active = [(a, j) for a, j in active if a + len(tones[j]) > s and j not in cut]
        heapq.heapify(active)
        while len(active) >= voices:
            _, j = heapq.heappop(active)
            cut[j] = s
            stolen += 1
        heapq.heappush(active, (s, i))
    end = max(starts[i] + len(tones[i]) for i in order) + int(0.2 * sr)
    out = np.zeros(end, dtype=np.float32)
    fade = int(0.005 * sr)
    for i in order:
        x = tones[i]
        if i in cut:
            keep = max(cut[i] - starts[i], 1)
            x = x[:keep + fade].copy()
            f = min(fade, len(x))
            x[len(x) - f:] *= np.linspace(1, 0, f)
        out[starts[i]:starts[i] + len(x)] += x
    peak = np.abs(out).max()
    if peak > 0:
        out *= normalize / peak
    return out, {"notes": len(notes), "stolen": stolen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--voices", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1, help="synth seed; 1 = the fitted instrument")
    args = ap.parse_args()
    synth = PianoSynth(SAMPLE_RATE, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"voices": args.voices, "seed": args.seed, "clips": {}}
    for path in sorted(args.src.glob("*.notes")):
        played, cable = through_cable(read_notes(path))
        y, poly = render_with_voices(synth, played, args.voices)
        write_wav(args.out / f"{path.stem}.wav", y, SAMPLE_RATE)
        write_notes(args.out / f"{path.stem}.notes", played)
        report["clips"][path.stem] = {**cable, **poly}
        print(f"{path.stem}: {poly['notes']} notes, {poly['stolen']} stolen, delay median "
              f"{cable['delay_ms_median']:.1f} ms / p95 {cable['delay_ms_p95']:.1f} / max {cable['delay_ms_max']:.1f}")
    (args.out / "playback.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
