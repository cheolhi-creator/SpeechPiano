import struct
import unittest

import numpy as np

from speechpiano import TTS, normalize
from speechpiano.g2p import G2P, letters_to_sounds
from speechpiano.lexicon import format_pron
from speechpiano.normalize import number_to_words
from speechpiano.wav import to_wav_bytes


class NormalizeTest(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(number_to_words(0), ["zero"])
        self.assertEqual(" ".join(number_to_words(1234567)),
                         "one million two hundred thirty four thousand five hundred sixty seven")

    def test_text(self):
        words = [w for p in normalize("Dr. Smith paid $3.05 in 1984.") for w in p.words]
        self.assertEqual(" ".join(words),
                         "doctor smith paid three dollars and five cents in nineteen eighty four")

    def test_number_followed_by_comma(self):
        phrases = normalize("In 1984, we paid 1,250 dollars.")
        self.assertEqual(phrases[0].words, ["in", "nineteen", "eighty", "four"])
        self.assertEqual(phrases[0].punct, ",")
        self.assertEqual(" ".join(phrases[1].words),
                         "we paid one thousand two hundred fifty dollars")

    def test_phrases_and_acronyms(self):
        phrases = normalize("Hi, is the USA big?")
        self.assertEqual([p.punct for p in phrases], [",", "?"])
        self.assertEqual(phrases[1].words, ["is", "the", "#u", "#s", "#a", "big"])


class G2PTest(unittest.TestCase):
    def test_rules(self):
        cases = {"make": "M EY K", "night": "N AY T", "jumped": "JH AH M P T",
                 "station": "S T EY SH AH N", "phone": "F OW N", "think": "TH IH NG K"}
        for word, expected in cases.items():
            self.assertEqual(" ".join(letters_to_sounds(word)), expected, word)

    def test_lexicon_and_stress(self):
        g2p = G2P(neural=False)  # rules only
        self.assertEqual(format_pron(g2p("hello")), "HH AH0 L OW1")
        self.assertEqual(format_pron(g2p("robot")), "R AA1 B AH0 T")

    def test_neural_g2p_when_available(self):
        g2p = G2P()  # built-in lexicon only (no CMUdict), so these words reach the model
        if g2p.neural is None:
            self.skipTest("G2P weights not trained")
        cmudict = {"behind": "B IH0 HH AY1 N D", "heavy": "HH EH1 V IY0", "silent": "S AY1 L AH0 N T",
                   "across": "AH0 K R AO1 S", "kitchen": "K IH1 CH AH0 N"}
        hits = sum(format_pron(g2p(w)) == p for w, p in cmudict.items())
        self.assertGreaterEqual(hits, 4, "neural G2P should match CMUdict on common words")

    def test_spelling_patterns(self):
        cases = {"dead": "D EH D", "leaving": "L IY V IH NG", "breath": "B R EH TH",
                 "kidney": "K IH D N IY", "limit": "L IH M IH T", "lamb": "L AE M",
                 "tied": "T AY D", "kindly": "K AY N D L IY", "windy": "W IH N D IY"}
        for word, expected in cases.items():
            self.assertEqual(" ".join(letters_to_sounds(word)), expected, word)

    def test_stress_syllable(self):
        from speechpiano.g2p import stress_syllable
        cases = {("within", 2): 1, ("person", 2): 0, ("however", 3): 1, ("themselves", 2): 1,
                 ("employment", 3): 1, ("various", 4): 1, ("particular", 4): 1,
                 ("possible", 3): 0, ("interview", 3): 0, ("battle", 2): 0}
        for (word, n), expected in cases.items():
            self.assertEqual(stress_syllable(word, n), expected, word)

    def test_inflections(self):
        g2p = G2P()
        self.assertEqual(format_pron(g2p("climbing")), "K L AY1 M IH0 NG")  # lexicon stem
        self.assertEqual(format_pron(g2p("copies")), "K AA1 P IY0 Z")  # copy + -ies
        self.assertEqual(format_pron(g2p("hoped")), "HH OW1 P T")  # voicing from the stem
        self.assertEqual(format_pron(g2p("thing")), "TH IH1 NG")  # not "the" + -ing

    def test_the_before_vowel(self):
        self.assertEqual(TTS().phonemize("the apple, the dog"), "DH IY0 / AE1 P AH0 L , | DH AH0 / D AO1 G")


class SynthesisTest(unittest.TestCase):
    def setUp(self):
        self.tts = TTS()

    def test_audio_is_sane(self):
        audio = self.tts.synthesize("Hello world. How are you?")
        self.assertEqual(audio.dtype, np.float32)
        self.assertGreater(len(audio), self.tts.sample_rate)  # more than a second
        self.assertFalse(np.isnan(audio).any())
        self.assertLessEqual(np.abs(audio).max(), 1.0)
        self.assertGreater(audio.std(), 0.05)

    def test_rate_changes_length(self):
        slow = len(TTS(rate=0.8).synthesize("Testing one two three."))
        fast = len(TTS(rate=1.5).synthesize("Testing one two three."))
        self.assertGreater(slow, fast)

    def test_question_rises(self):
        from speechpiano import prosody
        g2p = G2P()
        words = [(w, g2p(w)) for w in ["you", "are", "here"]]
        q = prosody.plan([(words, "?")])
        s = prosody.plan([(words, ".")])
        end = q.phrases[0].end
        idx = sum(seg.frames for seg in q.segments[:end]) - 1
        self.assertGreater(q.f0[idx], s.f0[idx])

    def test_phoneme_input_and_empty(self):
        self.assertGreater(len(self.tts.synthesize_phonemes("HH AH0 L OW1 / W ER1 L D .")), 0)
        self.assertEqual(len(self.tts.synthesize("")), 0)

    def test_burst_reaches_its_spectrum(self):
        # A 10-15 ms burst must get its own noise center, not one smeared from neighbours.
        from speechpiano import prosody, synth
        from speechpiano.lexicon import parse_pron
        for word, place in (("K AA1", "velar"), ("T AA1", "alveolar")):
            utt = prosody.plan([([("", parse_pron(word))], ".")])
            t = synth.build_tracks(utt)
            burst = int(np.argmax(t["AF"]))
            target = 0.72 * 1220 + 750 if place == "velar" else 4200.0  # velar: follows the vowel
            self.assertLess(abs(t["FC"][burst] - target), 0.1 * target)

    def test_vowel_longer_before_voiced_consonant(self):
        from speechpiano import prosody
        from speechpiano.lexicon import parse_pron
        def vowel_ms(pron):
            utt = prosody.plan([([("", parse_pron(pron))], ".")])
            return next(s.dur_ms for s in utt.segments if s.phone == "AY")
        self.assertGreater(vowel_ms("W AY1 D"), 1.4 * vowel_ms("W AY1 T"))  # wide / white

    def test_wav_header(self):
        data = to_wav_bytes(np.zeros(100, dtype=np.float32), 16000)
        self.assertEqual(data[:4], b"RIFF")
        self.assertEqual(struct.unpack("<I", data[24:28])[0], 16000)
        self.assertEqual(len(data), 44 + 200)


if __name__ == "__main__":
    unittest.main()
