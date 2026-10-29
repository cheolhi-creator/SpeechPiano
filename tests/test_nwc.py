"""Tests for the NoteWorthy Composer reader."""
import unittest

from speechpiano.nwc import parse_nwctxt

SONG = r"""!NoteWorthyComposer(2.75)
|AddStaff|Name:"S"
|Clef|Type:Treble
|Key|Signature:F#,C#|Tonic:D
|TimeSig|Signature:4/4
|Tempo|Tempo:60|Pos:9
|Rest|Dur:Half
|Bar
|AddStaff|Name:"B"
|Lyric1|Text:"우 주 의\n작 곡"
|Clef|Type:Bass
|Key|Signature:F#,C#|Tonic:D
|Rest|Dur:4th
|Note|Dur:8th|Pos:0
|Note|Dur:8th,Slur|Pos:2
|Note|Dur:8th|Pos:b1
|Note|Dur:8th|Pos:1
|Bar
|Note|Dur:4th,Dotted|Pos:-1^
|Note|Dur:8th|Pos:-1
|Note|Dur:Half|Pos:3
!NoteWorthyComposer-End
"""


class NwcTest(unittest.TestCase):
    def test_bass_staff(self):
        song = parse_nwctxt(SONG)
        self.assertEqual(song.staff_names, ["S", "B"])
        ev = song.staff("B").events
        notes = [e for e in ev if e.midi is not None]
        # D3; F#3 (key) slurred to Eb3 (flat in this bar), Eb3 again (accidental lasts the
        # bar); then C#3 tied, G3.
        self.assertEqual([e.midi for e in notes], [50, 54, 51, 51, 49, 55])
        self.assertEqual([e.syllable for e in notes], ["우", "주", None, "의", "작", "곡"])
        self.assertTrue(notes[2].melisma)
        self.assertEqual(notes[4].beats, 2.0)              # tie merged
        self.assertAlmostEqual(notes[0].start, 1.0)        # tempo from the S staff: 60
        self.assertAlmostEqual(notes[-1].seconds, 2.0)


if __name__ == "__main__":
    unittest.main()
