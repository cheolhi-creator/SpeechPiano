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

    def test_underscore_syllable_holds_the_previous_vowel(self):
        song = parse_nwctxt(r"""!NoteWorthyComposer(2.75)
|AddStaff|Name:"S"
|Lyric1|Text:"Ooo-_ (Ooo)-_ _ 거 치"
|Clef|Type:Treble
|Note|Dur:4th|Pos:0
|Note|Dur:4th|Pos:1
|Note|Dur:4th|Pos:2
|Note|Dur:4th|Pos:3
|Note|Dur:4th|Pos:2
|Note|Dur:4th|Pos:1
|Note|Dur:4th|Pos:0
!NoteWorthyComposer-End
""")
        ev = song.staff("S").events
        self.assertEqual([e.syllable for e in ev], ["Ooo", None, "(Ooo)", None, None, "거", "치"])
        self.assertEqual([e.melisma for e in ev], [False, True, False, True, True, False, False])

    def test_lyric_edit_adds_holds_and_moves_later_syllables(self):
        text = r"""!NoteWorthyComposer(2.75)
|AddStaff|Name:"S"
|Lyric1|Text:"Ah 주 님"
|Clef|Type:Treble
|Note|Dur:4th|Pos:0
|Note|Dur:4th|Pos:1
|Note|Dur:4th|Pos:2
|Note|Dur:4th|Pos:3
!NoteWorthyComposer-End
"""
        self.assertEqual([e.syllable for e in parse_nwctxt(text).staff("S").events], ["Ah", "주", "님", None])
        ev = parse_nwctxt(text, {"S": ["Ah 주=Ah _ 주"]}).staff("S").events
        self.assertEqual([e.syllable for e in ev], ["Ah", None, "주", "님"])
        self.assertTrue(ev[1].melisma)

    def test_lyric_edit_picks_occurrences(self):
        from speechpiano.nwc import edit_lyrics
        text = "높 여 심 / 높 여 심 / 높 여 심".split()
        self.assertEqual(" ".join(edit_lyrics(text, ["높 여 심=높 _ 여 심 #2"])),
                         "높 여 심 / 높 _ 여 심 / 높 여 심")
        self.assertEqual(" ".join(edit_lyrics(text, ["높 여=X #1,3"])), "X 심 / 높 여 심 / X 심")
        with self.assertRaises(ValueError):
            edit_lyrics(text, ["높 여=X #4"])

    def test_tie_keeps_its_accidental_whole_rest_fills_the_bar(self):
        song = parse_nwctxt(r"""!NoteWorthyComposer(2.75)
|AddStaff|Name:"B"
|Clef|Type:Bass
|Key|Signature:C
|Tempo|Tempo:120|Base:Eighth
|Note|Dur:Half|Pos:#2
|Note|Dur:Half|Pos:2^
|Bar
|Key|Signature:Bb,Eb
|Note|Dur:Whole|Pos:2
|Bar
|TimeSig|Signature:10/8
|Rest|Dur:Whole
|Bar
|Note|Dur:4th|Pos:2
!NoteWorthyComposer-End
""")
        ev = song.staff("B").events
        # F#3, F#3 tied over the bar line and the key change (no F# in the new key), a
        # whole rest lasting the 10/8 bar, then F3.
        self.assertEqual([(e.midi, e.beats) for e in ev], [(54, 2.0), (54, 6.0), (None, 5.0), (53, 1.0)])
        self.assertAlmostEqual(song.seconds(1.0), 1.0)     # 120 eighths a minute = 60 quarters

    def test_piano_chords_and_tempo_map(self):
        song = parse_nwctxt(r"""!NoteWorthyComposer(2.75)
|AddStaff|Name:"RH"
|Clef|Type:Treble
|Tempo|Tempo:60|Pos:9
|Chord|Dur:4th|Pos:-6,-4^,-2
|Chord|Dur:4th|Pos:-6,-4,-1
|Tempo|Tempo:120|Pos:9
|Chord|Dur:8th|Pos:1|Dur2:Half|Pos2:-6,-4
|Note|Dur:8th|Pos:2
!NoteWorthyComposer-End
""")
        rh = song.staff("RH")
        # C4 E4 G4, then C4 again, E4 held over (tie), A4; then C5 (8th) over C4 E4 (half), and D5.
        self.assertEqual(sorted(rh.pitches), sorted([
            (0.0, 1.0, 60), (0.0, 2.0, 64), (0.0, 1.0, 67), (1.0, 1.0, 60), (1.0, 1.0, 69),
            (2.0, 0.5, 72), (2.0, 2.0, 60), (2.0, 2.0, 64), (2.5, 0.5, 74)]))
        self.assertEqual([e.midi for e in rh.events], [60, 60, 72, 74])   # first pitch only
        self.assertAlmostEqual(song.seconds(2.0), 2.0)                   # 60 BPM
        self.assertAlmostEqual(song.seconds(3.0), 2.5)                   # then 120


if __name__ == "__main__":
    unittest.main()
