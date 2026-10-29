import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import nwc_export  # noqa: E402


class LyricTextTest(unittest.TestCase):
    def test_loose_text_becomes_syllables(self):
        text = "* Verse:\n   가나 다 (a note)\nhel-lo Oo - _ 라!"
        self.assertEqual(nwc_export.syllables_from_text(text),
                         ["Verse", "가", "나", "다", "hel", "lo", "Oo", "_", "_", "라"])

    def test_english_syllables(self):
        split = lambda w: "-".join(nwc_export.english_syllables(w))
        self.assertEqual([split(w) for w in ("weary", "troubles", "burdened", "awhile", "mountains", "raise")],
                         ["wea-ry", "trou-bles", "bur-dened", "a-while", "moun-tains", "raise"])


if __name__ == "__main__":
    unittest.main()
