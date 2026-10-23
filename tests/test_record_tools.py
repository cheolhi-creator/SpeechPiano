"""Tests for the recording studio's text comparison (tools/record/server.py)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "record"))
from server import compare, quality  # noqa: E402


class CompareTest(unittest.TestCase):
    def test_exact_match_ignores_case_punctuation_and_numbers(self):
        d = compare("He paid twenty dollars, didn't he?", "he paid 20 dollars didnt he")
        self.assertTrue(d["match"])
        self.assertEqual(d["errors"], 0)

    def test_marks_substituted_missing_and_extra_words(self):
        d = compare("The old river ran quietly past the village.", "The cold river ran past the big village")
        bad_script = [w for w, bad in d["script"] if bad]
        bad_heard = [w for w, bad in d["heard"] if bad]
        self.assertEqual(bad_script, ["old", "quietly"])
        self.assertEqual(bad_heard, ["cold", "big"])
        self.assertEqual(d["errors"], 3)
        self.assertFalse(d["match"])

    def test_empty_recognition_marks_every_word(self):
        d = compare("Can you hear me?", "")
        self.assertTrue(all(bad for _, bad in d["script"]))


class QualityTest(unittest.TestCase):
    def test_flags_clipping_and_missing_lead_in(self):
        import numpy as np
        sr = 16000
        x = np.concatenate([np.zeros(sr // 2), 0.99 * np.sign(np.sin(np.arange(sr) / 5)), np.zeros(sr // 2)]).astype(np.float32)
        q = quality(x, sr)
        self.assertTrue(any("clipping" in w for w in q["warnings"]))
        q2 = quality(x[sr // 2:], sr)
        self.assertTrue(any("starts at once" in w for w in q2["warnings"]))


if __name__ == "__main__":
    unittest.main()
