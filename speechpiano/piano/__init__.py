"""Piano tone generator and speech-to-piano conversion.

    >>> from speechpiano.piano import PianoSynth, read_notes
    >>> synth = PianoSynth(44100)
    >>> audio = synth.render(read_notes("samples/piano/demo.notes"))

    python -m speechpiano.piano song.notes -o song.wav [--midi song.mid]
"""
from __future__ import annotations

from .score import (HIGHEST_KEY, LOWEST_KEY, NUM_KEYS, Note, action_report, format_notes, key_frequency,
                    note_name, note_number, parse_notes, read_notes, schedule_for_action, write_midi,
                    write_notes)
from .synth import PianoSynth, gain_to_velocity, soften_treble, velocity_gain

__all__ = ["Note", "PianoSynth", "read_notes", "parse_notes", "write_notes", "format_notes",
           "write_midi", "note_name", "note_number", "key_frequency", "velocity_gain",
           "gain_to_velocity", "soften_treble", "action_report", "schedule_for_action", "LOWEST_KEY", "HIGHEST_KEY", "NUM_KEYS"]
