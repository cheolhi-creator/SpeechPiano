import tempfile
import unittest
from pathlib import Path

import numpy as np

from speechpiano.piano import (Note, PianoSynth, format_notes, gain_to_velocity, note_name,
                               note_number, parse_notes, velocity_gain, write_midi)


class ScoreTest(unittest.TestCase):
    def test_note_names(self):
        self.assertEqual(note_number("C4"), 60)
        self.assertEqual(note_number("A0"), 21)
        self.assertEqual(note_number("C8"), 108)
        self.assertEqual(note_number("F#3"), 54)
        self.assertEqual(note_number("Bb2"), 46)
        self.assertEqual(note_number("69"), 69)
        self.assertEqual(note_name(61), "C#4")
        with self.assertRaises(ValueError):
            note_number("C9")

    def test_parse_and_roundtrip(self):
        text = "start,duration,note,velocity\n0 0.5 C4 80  # comment\n0.25, 1.0, 64, 127\n\n"
        notes = parse_notes(text)
        self.assertEqual([(n.key, n.velocity) for n in notes], [(60, 80), (64, 127)])
        again = parse_notes(format_notes(notes))
        self.assertEqual([(n.start, n.duration, n.key, n.velocity) for n in again],
                         [(n.start, n.duration, n.key, n.velocity) for n in notes])
        with self.assertRaises(ValueError):
            parse_notes("0 0.5 C4")

    def test_sharps_survive_comments(self):
        notes = parse_notes("# header\n0 0.5 F#3 80 # comment\n0.5,0.5,G#4,70\n")
        self.assertEqual([n.key for n in notes], [54, 68])
        self.assertEqual([n.key for n in parse_notes(format_notes(notes))], [54, 68])

    def test_midi_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_midi(Path(d) / "x.mid", [Note(0, 0.5, 60, 90), Note(0.5, 0.5, 62, 70)])
            data = p.read_bytes()
        self.assertEqual(data[:4], b"MThd")
        self.assertIn(b"MTrk", data)
        self.assertEqual(data.count(bytes([0x90, 60, 90])), 1)


class SynthTest(unittest.TestCase):
    synth = PianoSynth(22050)

    def test_pitch(self):
        x = self.synth.tone(69, 90, 1.0)  # A4
        seg = x[2205:13230]
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), 1 / 22050)
        lo = freqs < 600
        self.assertAlmostEqual(freqs[lo][spec[lo].argmax()], 440, delta=4)

    def test_velocity_and_damper(self):
        soft, loud = self.synth.tone(60, 30, 0.3), self.synth.tone(60, 120, 0.3)
        self.assertGreater(np.abs(loud).max(), 5 * np.abs(soft).max())
        x = self.synth.tone(60, 100, 0.2)
        self.assertLess(len(x), int(0.6 * 22050))  # damped soon after key-up

    def test_render_mix(self):
        notes = parse_notes("0 0.2 C4 80\n0.1 0.2 E4 80\n")
        y = self.synth.render(notes, normalize=0.9)
        self.assertAlmostEqual(float(np.abs(y).max()), 0.9, places=4)
        self.assertGreater(len(y), int(0.3 * 22050))

    def test_gain_curve_inverse(self):
        v = np.array([1.0, 40.0, 127.0])
        np.testing.assert_allclose(gain_to_velocity(velocity_gain(v)), v)


class FitTest(unittest.TestCase):
    def test_fit_renders_what_it_fits(self):
        from speechpiano.piano.fit import SAMPLE_RATE, MultiResLoss, PianoFitter
        target = PianoSynth(SAMPLE_RATE).render(parse_notes("0.05 0.1 A4 90\n0.15 0.1 C5 70\n"),
                                                normalize=0.5)[:4800]
        self.assertEqual(MultiResLoss(target).evaluate(target)["total"], 0.0)
        f = PianoFitter(notes_per_second=100, keys=(64, 76), iters=40, prune_every=20, refit_rounds=1,
                        refit_iters=20, loss_views=("envelope", "env_delta"))
        r = f.fit(target)
        self.assertTrue(r.notes)
        y = f.synth.render(r.notes, normalize=None)[:len(target)]
        self.assertGreater(np.corrcoef(y[:len(r.audio)], r.audio[:len(y)])[0, 1], 0.99)


if __name__ == "__main__":
    unittest.main()
