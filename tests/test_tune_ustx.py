import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import tune_ustx  # noqa: E402

# 120 BPM, 480 ticks per quarter: 1 tick = 1/960 s.
SEC = 1 / 960


def note(pos, dur, tone, lyric="아"):
    return {"position": pos, "duration": dur, "tone": tone, "lyric": lyric,
            "vibrato": {"length": 0, "period": 175, "depth": 25, "in": 10, "out": 10, "shift": 0, "drift": 0}}


def project(notes, pitd):
    xs = list(range(0, 4000, 5))
    return {"tempos": [{"position": 0, "bpm": 120}],
            "voice_parts": [{"name": "S", "notes": notes,
                             "curves": [{"abbr": "pitd", "xs": xs, "ys": [int(pitd(x)) for x in xs]}]}]}


def curve(p):
    c = p["voice_parts"][0]["curves"][0]
    return np.array(c["xs"]), np.array(c["ys"])


class TuneUstxTest(unittest.TestCase):
    def test_tame_recentres_an_off_note_and_keeps_vibrato(self):
        # Second note sung 180 cents flat with a ±20 cent wobble.
        p = project([note(0, 960, 60), note(960, 960, 62)],
                    lambda x: -180 + 20 * np.sin(x / 30) if x >= 960 else 0)
        tune_ustx.tame(p, p["voice_parts"][0], cents=60, in_ms=80, out_ms=50)
        xs, ys = curve(p)
        mid = (xs >= 960 + 0.3 * 960) & (xs < 960 + 0.8 * 960)
        assert abs(np.median(ys[mid])) <= 20   # held to ~15, plus a little of the slow wobble
        assert np.std(ys[mid]) > 8          # the wobble survives
        assert np.abs(ys[mid]).max() <= 60

    def test_tame_keeps_an_on_pitch_half_when_the_model_dives_early(self):
        # On pitch for the first half of the note, then 300 cents low (the model leaving early).
        p = project([note(0, 960, 60), note(960, 960, 62)],
                    lambda x: -300 if 1440 <= x < 1920 else 0)
        tune_ustx.tame(p, p["voice_parts"][0], cents=60, in_ms=80, out_ms=50)
        xs, ys = curve(p)
        first_half = (xs >= 960 + 0.1 * 960) & (xs < 960 + 0.4 * 960)
        assert np.abs(ys[first_half]).max() <= 5
        dive = (xs >= 1440 + 200) & (xs < 1920 - 100)
        assert np.abs(ys[dive]).max() <= 60

    def test_tame_leaves_room_for_the_glide_at_a_leap(self):
        # The model still sits on the previous note (7 semitones below) at the note start.
        p = project([note(0, 960, 55), note(960, 960, 62)], lambda x: -700 if 960 <= x < 975 else 0)
        tune_ustx.tame(p, p["voice_parts"][0], cents=60, in_ms=80, out_ms=50)
        xs, ys = curve(p)
        assert ys[xs == 960][0] < -400

    def test_scoop_dips_only_phrase_starts(self):
        p = project([note(0, 960, 60), note(960, 960, 62), note(2400, 960, 64)], lambda x: 0)
        starts = tune_ustx.add_scoops(p, p["voice_parts"][0], cents=50, ms=100)
        xs, ys = curve(p)
        assert len(starts) == 2
        assert ys[xs == 0][0] == -50 and ys[xs == 2400][0] == -50
        assert ys[xs == 960][0] == 0
        assert ys[xs == 2400 + 100][0] == 0      # back on the note after 100 ms (96 ticks, rounded to 100)

    def test_breath_fills_the_end_of_a_rest(self):
        p = project([note(0, 960, 60), note(2400, 960, 64)], lambda x: 0)
        added = tune_ustx.add_breaths(p, p["voice_parts"][0], breath_sec=0.35, min_rest_sec=0.25)
        notes = p["voice_parts"][0]["notes"]
        assert len(added) == 1
        ap = [n for n in notes if n["lyric"] == "AP"][0]
        assert ap["position"] + ap["duration"] == 2400 and ap["duration"] == round(0.35 / SEC)
        assert [n["position"] for n in notes] == sorted(n["position"] for n in notes)

    def test_vibrato_only_where_the_model_has_none(self):
        p = project([note(0, 960, 60), note(960, 960, 62)],
                    lambda x: 30 * np.sin(2 * np.pi * 6 * x * SEC) if x < 960 else 0)
        done = tune_ustx.add_vibrato(p, p["voice_parts"][0], min_sec=0.8, if_below=15, depth=30,
                                     rate_hz=5.8, length_pct=55, fade_in_pct=35, fade_out_pct=15)
        notes = p["voice_parts"][0]["notes"]
        assert len(done) == 1
        assert notes[0]["vibrato"]["length"] == 0 and notes[1]["vibrato"]["length"] == 55

    def test_consonant_squeezed_out_of_a_short_slurred_note(self):
        # 자 (960 ticks), a slurred 220-tick note, then 가 whose ㄱ was placed 160 ticks early.
        p = project([note(0, 960, 59, "자"), note(960, 220, 57, "+"), note(1180, 960, 57, "가"),
                     note(2140, 960, 57, "나")], lambda x: 0)
        phonemes = [{"note": 1180, "index": 0, "position": 1020, "phoneme": "ko/g"},
                    {"note": 1180, "index": 1, "position": 1180, "phoneme": "ko/a"},
                    {"note": 2140, "index": 0, "position": 2100, "phoneme": "ko/n"}]
        done = tune_ustx.limit_consonants(p, p["voice_parts"][0], phonemes, frac=0.5, min_ms=60, slur_frac=0.3)
        notes = p["voice_parts"][0]["notes"]
        self.assertEqual(len(done), 1)                          # 나's ㄴ (40 ticks) is left alone
        self.assertEqual(notes[2]["phoneme_overrides"], [{"index": 0, "offset": 94}])   # starts 66 ticks early
        self.assertNotIn("phoneme_overrides", notes[3])

    def test_tick_seconds_follows_the_tempo_map(self):
        p = {"tempos": [{"position": 0, "bpm": 120}, {"position": 1920, "bpm": 60}]}
        self.assertAlmostEqual(tune_ustx.tick_seconds(p, 0), 1 / 960)
        self.assertAlmostEqual(tune_ustx.tick_seconds(p, 1919), 1 / 960)
        self.assertAlmostEqual(tune_ustx.tick_seconds(p, 1920), 1 / 480)


if __name__ == "__main__":
    unittest.main()
