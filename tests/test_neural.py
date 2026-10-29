"""Tests for the neural backend's building blocks (no trained checkpoint needed)."""
import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "PyTorch not installed")
class NeuralPartsTest(unittest.TestCase):
    def test_monotonic_alignment(self):
        from speechpiano.neural.aligner import monotonic_alignment
        # 3 tokens over 7 frames; frames clearly prefer token 0,0,1,1,1,2,2
        best = [0, 0, 1, 1, 1, 2, 2]
        lp = np.full((7, 3), -10.0)
        lp[np.arange(7), best] = 0.0
        self.assertEqual(monotonic_alignment(lp).tolist(), [2, 3, 2])
        # Every token gets at least one frame even when unattractive.
        lp = np.zeros((4, 3))
        lp[:, 1] = -50
        d = monotonic_alignment(lp)
        self.assertEqual(d.sum(), 4)
        self.assertTrue((d >= 1).all())

    def test_beta_binomial_prior_is_a_distribution(self):
        from speechpiano.neural.aligner import beta_binomial_log_prior
        lp = beta_binomial_log_prior(torch.tensor([5]), torch.tensor([20]), 5, 20)
        self.assertTrue(torch.allclose(lp.exp().sum(-1), torch.ones(1, 20), atol=1e-4))

    def test_forward_sum_loss_prefers_monotonic(self):
        from speechpiano.neural.aligner import forward_sum_loss
        diag = torch.full((1, 6, 3), -9.0)
        for i, j in enumerate([0, 0, 1, 1, 2, 2]):
            diag[0, i, j] = 0.0
        rev = diag.flip(-1)
        tl, ml = torch.tensor([3]), torch.tensor([6])
        self.assertLess(forward_sum_loss(diag, tl, ml), forward_sum_loss(rev, tl, ml))

    def test_mel_filterbank_and_shape(self):
        from speechpiano.neural.audio import N_MELS, mel_filterbank, mel_spectrogram
        fb = mel_filterbank()
        self.assertEqual(fb.shape, (513, N_MELS))
        self.assertTrue((fb.max(axis=0) > 0).all())  # no empty band
        mel = mel_spectrogram(torch.zeros(22050))
        self.assertEqual(tuple(mel.shape), (N_MELS, 22050 // 256 + 1))

    def test_yin_tracks_a_tone(self):
        from speechpiano.neural.audio import yin_f0
        t = np.arange(22050) / 22050
        tone = 0.5 * np.sign(np.sin(2 * np.pi * 180 * t))  # harmonic-rich, like voice
        f0 = yin_f0(tone)
        mid = f0[10:-10]
        self.assertTrue((mid > 0).all())
        self.assertAlmostEqual(float(np.median(mid)), 180.0, delta=2.0)
        self.assertTrue((yin_f0(np.zeros(22050)) == 0).all())

    def test_weight_norm_folding(self):
        from speechpiano.neural.vocoder import _fold_weight_norm
        conv = torch.nn.utils.weight_norm(torch.nn.ConvTranspose1d(8, 4, 5))
        state = {k: v.detach() for k, v in conv.state_dict().items()}
        folded = _fold_weight_norm(state)
        x = torch.randn(1, 8, 10)
        plain = torch.nn.ConvTranspose1d(8, 4, 5)
        plain.load_state_dict(folded)
        self.assertTrue(torch.allclose(conv(x), plain(x), atol=1e-5))

    def test_voice_settings(self):
        import math
        import tempfile
        from pathlib import Path
        from speechpiano.neural import DEFAULT_PITCH_CEILING, DURATION_CAPS, VOICES, NeuralTTS
        from speechpiano.neural.model import AcousticConfig, AcousticModel
        from speechpiano.neural.nsf_vocoder import NSFHiFiGAN
        from speechpiano.neural.symbols import SYMBOLS
        self.assertEqual(set(VOICES), {"female", "male"})
        with self.assertRaises(ValueError):
            NeuralTTS(voice="robot")
        acoustic = AcousticModel(AcousticConfig(n_symbols=len(SYMBOLS), d_model=32, ffn=64, enc_layers=1,
                                                dec_layers=1, postnet_ch=32))
        lj = {"lf0_mean": 5.34, "lf0_std": 0.26}
        other = {"lf0_mean": 4.94, "lf0_std": 0.33, "voice": "hifi9017"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nsf.pt"
            torch.save(NSFHiFiGAN().export_state(), path)
            female = NeuralTTS(acoustic=acoustic, stats=lj, vocoder=path, device="cpu", cmudict=None)
            male = NeuralTTS(acoustic=acoustic, stats=other, vocoder=path, device="cpu", cmudict=None)
        # LJSpeech keeps its settings; another speaker gets mean + 1 sd and its own caps file.
        self.assertEqual(female.pitch_ceiling, DEFAULT_PITCH_CEILING)
        self.assertIs(female.duration_caps, DURATION_CAPS)
        self.assertAlmostEqual(male.pitch_ceiling, math.exp(4.94 + 0.33))
        if Path(__file__).resolve().parents[1].joinpath("speechpiano", "neural", "duration_caps_hifi9017.json").exists():
            self.assertIsNot(male.duration_caps, DURATION_CAPS)

    def test_smooth_loudness(self):
        from speechpiano.neural import smooth_loudness
        syms = ["HH", "AH1", "L", "OW1", "W", "ER1", "L", "D", "IY1", "AA1"]
        frames = np.array([3, 6, 2, 6, 3, 6, 2, 2, 6, 6])
        level = np.zeros(frames.sum(), np.float32)
        b = np.concatenate([[0], np.cumsum(frames)])
        level[b[5]:b[6]] = 1.0  # one vowel (ER1) 8.7 dB louder than the rest
        mel = torch.from_numpy(np.tile(level, (80, 1)))[None]
        def peaks(m):
            lv = 0.5 * torch.logsumexp(2 * m[0], dim=0).numpy()
            return [lv[b[i]:b[i + 1]].max() for i in (1, 3, 5, 8, 9)]
        before, after = peaks(mel), peaks(smooth_loudness(mel, syms, frames, 0.5))
        self.assertLess(after[2] - after[0], before[2] - before[0])  # the loud vowel moved toward its neighbours
        self.assertTrue(torch.equal(smooth_loudness(mel, syms, frames, 0.0), mel))  # 0 = off

    def test_lengthen_post_pause_stops(self):
        from speechpiano.neural import lengthen_post_pause_stops
        # "big, ugly duckling. at": ugly's g (after a comma, inside the word) is lengthened;
        # big's g (word-final) and at's t (word-final, after a pause) are not.
        syms = ["B", "IH1", "G", ",", "AH1", "G", "L", "IY0", "sp", "D", "AH1", "K", ".", "AE1", "T", "$"]
        frames = np.array([5, 10, 8, 13, 7, 10, 7, 10, 5, 5, 6, 6, 4, 6, 6, 2])
        out = lengthen_post_pause_stops(syms, frames)
        self.assertEqual(out[5], 16)                      # 10 x 1.6
        self.assertEqual(list(out[:5]), [5, 10, 8, 13, 7])
        self.assertEqual(out[14], 6)
        self.assertEqual(lengthen_post_pause_stops(["sp", "AH1", "G", "L"], np.array([2, 7, 14, 6]))[2], 16)  # capped

    def test_join_stops(self):
        from speechpiano.neural import join_stops
        syms = ["OW1", "L", "D", "sp", "D", "AH1", "K", "sp", "S", "IH1", "T", "sp", "K"]
        out = join_stops(syms, np.array([8, 3, 8, 7, 8, 3, 9, 6, 5, 4, 8, 5, 6]))
        self.assertEqual(list(out[2:5]), [3, 3, 8])  # "old duck": first d and pause shortened
        self.assertEqual(list(out[6:8]), [9, 6])     # K sp S: not a stop pair
        self.assertEqual(list(out[10:13]), [8, 5, 6])  # T sp K: different places

    def test_pitch_guard(self):
        from speechpiano.neural import soft_limit_pitch
        f0 = np.array([100.0, 140.0, 200.0, 320.0, 400.0, 800.0])
        out = soft_limit_pitch(f0, 140.0, 320.0)
        self.assertTrue(np.allclose(out[1:4], f0[1:4]))  # inside the range: untouched
        self.assertTrue(np.all(np.diff(out) > 0))  # still monotonic
        self.assertLess(out[-1], 320.0 * 2 ** (2 / 12) + 1e-6)  # at most 2 semitones over
        self.assertGreater(out[0], 140.0 * 2 ** (-2 / 12) - 1e-6)

    def test_plan_frame_editing(self):
        from speechpiano.neural import Plan
        plan = Plan(["^", "AA1", "$"], np.array([2, 4, 2]), np.arange(8, dtype=float) + 100)
        plan.set_frames(1, 8)
        self.assertEqual(plan.frames.tolist(), [2, 8, 2])
        self.assertEqual(len(plan.f0_hz), 12)
        self.assertAlmostEqual(plan.f0_hz[2], 102.0)
        self.assertAlmostEqual(plan.f0_hz[9], 105.0)


@unittest.skipIf(torch is None, "PyTorch not installed")
class NSFVocoderTest(unittest.TestCase):
    """NSF-HiFi-GAN generator, discriminators and losses (untrained weights)."""

    def test_fill_unvoiced(self):
        from speechpiano.neural.nsf_vocoder import fill_unvoiced
        f0 = torch.tensor([[0.0, 0, 100, 0, 0, 120, 0], [0.0] * 7])
        out = fill_unvoiced(f0)
        self.assertEqual(out[0].tolist(), [100, 100, 100, 100, 100, 120, 120])
        self.assertEqual(out[1].tolist(), [0.0] * 7)

    def _source_peak(self, f0_hz: float, harmonic: int):
        """Source output with the merge layer passing just one harmonic: (peak Hz, rms)."""
        from speechpiano.neural.audio import SAMPLE_RATE
        from speechpiano.neural.nsf_vocoder import HarmonicSource
        src = HarmonicSource(hop=256).eval()
        with torch.no_grad():
            src.merge.weight.zero_()
            src.merge.weight[0, harmonic - 1] = 1.0
            src.merge.bias.zero_()
            out = src(torch.full((1, 40), f0_hz))[0, 0].numpy()
        self.assertEqual(out.shape, (40 * 256,))
        spec = np.abs(np.fft.rfft(out * np.hanning(len(out))))
        return np.argmax(spec) * SAMPLE_RATE / len(out), np.sqrt(np.mean(out ** 2))

    def test_harmonic_source(self):
        peak, rms = self._source_peak(300.0, 1)
        self.assertAlmostEqual(peak, 300.0, delta=5.0)
        peak, _ = self._source_peak(300.0, 3)
        self.assertAlmostEqual(peak, 900.0, delta=5.0)
        # 4 x 3 kHz is above Nyquist: muted (only the small voiced noise floor remains).
        _, rms_muted = self._source_peak(3000.0, 4)
        self.assertLess(rms_muted, 0.1 * rms)

    def test_unvoiced_source_is_noise(self):
        from speechpiano.neural.nsf_vocoder import HarmonicSource
        src = HarmonicSource(hop=256).eval()
        with torch.no_grad():
            out = src(torch.zeros(1, 20))
        self.assertGreater(out.std().item(), 0.0)
        self.assertTrue(torch.isfinite(out).all())

    def test_generator_shapes_and_checkpoint_roundtrip(self):
        import tempfile
        from pathlib import Path
        from speechpiano.neural.nsf_vocoder import NSFHiFiGAN, apply_weight_norm, is_nsf_checkpoint
        torch.manual_seed(0)
        gen = NSFHiFiGAN().eval()
        mel, f0 = torch.randn(2, 80, 12) - 5, torch.full((2, 12), 220.0)
        f0[:, :3] = 0
        torch.manual_seed(1)
        ref = gen(mel, f0)
        self.assertEqual(tuple(ref.shape), (2, 12 * 256))
        self.assertEqual(tuple(gen(mel, f0, padding=0).shape), (2, 12 * 256))
        gen = apply_weight_norm(gen)  # training form: same function
        torch.manual_seed(1)
        self.assertTrue(torch.allclose(gen(mel, f0), ref, atol=1e-5))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nsf.pt"
            torch.save(gen.export_state(), path)
            self.assertTrue(is_nsf_checkpoint(path))
            loaded = NSFHiFiGAN.from_checkpoint(path)
        torch.manual_seed(1)
        self.assertTrue(torch.allclose(loaded(mel, f0), ref, atol=1e-5))

    def test_envelope_smoothing_removes_pitch(self):
        from speechpiano.neural.audio import mel_spectrogram
        from speechpiano.neural.nsf_vocoder import smooth_mel_envelope
        t = np.arange(22050) / 22050

        def env(f):  # three formants
            return sum(a * np.exp(-0.5 * ((f - c) / w) ** 2)
                       for a, c, w in [(1, 500, 120), (0.6, 1500, 180), (0.3, 2600, 250)]) + 0.02

        def mels(f0):
            x = sum(env(k * f0) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, int(8000 / f0)))
            mel = mel_spectrogram(torch.tensor(x, dtype=torch.float32))[None]
            return mel, smooth_mel_envelope(mel, torch.full((1, mel.shape[-1]), float(f0)))

        def dist(a, b):  # 0-4 kHz, level-independent
            a, b = a[0, :50, 10:-10], b[0, :50, 10:-10]
            return ((a - a.mean()) - (b - b.mean())).abs().mean().item()

        (raw_lo, env_lo), (raw_hi, env_hi) = mels(150.0), mels(300.0)
        self.assertLess(dist(env_lo, env_hi), 0.3 * dist(raw_lo, raw_hi))
        # A flat spectrum keeps its level.
        flat = torch.full((1, 80, 5), -3.0)
        self.assertTrue(torch.allclose(smooth_mel_envelope(flat, torch.full((1, 5), 200.0)), flat, atol=0.05))

    def test_envelope_generator_roundtrip(self):
        import tempfile
        from pathlib import Path
        from speechpiano.neural.nsf_vocoder import NSFHiFiGAN
        gen = NSFHiFiGAN(envelope=True).eval()
        mel, f0 = torch.randn(1, 80, 6) - 5, torch.full((1, 6), 400.0)
        torch.manual_seed(2)
        ref = gen(mel, f0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "env.pt"
            torch.save(gen.export_state(), path)
            loaded = NSFHiFiGAN.from_checkpoint(path)
        self.assertTrue(loaded.envelope)
        torch.manual_seed(2)
        self.assertTrue(torch.allclose(loaded(mel, f0), ref, atol=1e-5))

    def test_discriminators_and_losses(self):
        from speechpiano.neural.gan import (MultiPeriodDiscriminator, MultiScaleDiscriminator,
                                            discriminator_loss, feature_matching_loss, generator_adv_loss,
                                            mel_l1_loss)
        torch.manual_seed(0)
        y, y_hat = 0.1 * torch.randn(2, 1, 4096), 0.1 * torch.randn(2, 1, 4096)
        mpd, msd = MultiPeriodDiscriminator(), MultiScaleDiscriminator()
        real, fake = mpd(y) + msd(y), mpd(y_hat) + msd(y_hat)
        self.assertEqual(len(real), 5 + 3)
        for i, (score, feats) in enumerate(real):
            self.assertEqual(score.shape[0], 2)
            self.assertEqual(len(feats), 6 if i < 5 else 8)  # period: 5 convs + post; scale: 7 + post
        for loss in (discriminator_loss(real, fake), generator_adv_loss(fake), feature_matching_loss(real, fake)):
            self.assertTrue(torch.isfinite(loss) and loss > 0)
        self.assertEqual(feature_matching_loss(real, real).item(), 0.0)
        # LSGAN targets: perfect scores give zero loss.
        ones, zeros = [(torch.ones(2, 3), [])], [(torch.zeros(2, 3), [])]
        self.assertEqual(discriminator_loss(ones, zeros).item(), 0.0)
        self.assertEqual(generator_adv_loss(ones).item(), 0.0)
        self.assertEqual(mel_l1_loss(y[:, 0], y[:, 0]).item(), 0.0)
        # One generator-loss backward reaches the generated audio.
        y_hat.requires_grad_(True)
        fake = mpd(y_hat) + msd(y_hat)
        (generator_adv_loss(fake) + feature_matching_loss(real, fake)).backward()
        self.assertGreater(y_hat.grad.abs().sum().item(), 0.0)

    def test_pitch_shift_augmentation(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "neural"))
        from speechpiano.neural.audio import yin_f0
        from train_vocoder import shift_pitch
        t = np.arange(22050) / 22050
        tone = (0.5 * np.sign(np.sin(2 * np.pi * 200 * t))).astype(np.float32)
        f0 = yin_f0(tone)
        f0[:5] = 0  # an unvoiced stretch must stay unvoiced
        out, f0_new = shift_pitch(tone, f0, 12.0)
        self.assertAlmostEqual(len(out) / len(tone), 0.5, delta=0.01)
        self.assertEqual(len(f0_new), len(out) // 256 + 1)
        self.assertTrue((f0_new[:2] == 0).all())
        measured = yin_f0(out, fmax=1000.0)
        self.assertAlmostEqual(float(np.median(f0_new[f0_new > 0])), 400.0, delta=5.0)
        self.assertAlmostEqual(float(np.median(measured[measured > 0])), 400.0, delta=8.0)

    def test_neural_tts_vocoder_option(self):
        import tempfile
        from pathlib import Path
        from speechpiano.neural import DEFAULT_PITCH_GUARD, DEFAULT_VOCODER, NeuralTTS
        from speechpiano.neural.model import AcousticConfig, AcousticModel
        from speechpiano.neural.nsf_vocoder import NSFHiFiGAN
        from speechpiano.neural.symbols import SYMBOLS
        torch.manual_seed(0)
        acoustic = AcousticModel(AcousticConfig(n_symbols=len(SYMBOLS), d_model=32, ffn=64, enc_layers=1,
                                                dec_layers=1, postnet_ch=32))
        stats = {"lf0_mean": 5.34, "lf0_std": 0.26, "f0_median_hz": 205.0}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nsf.pt"
            torch.save(NSFHiFiGAN().export_state(), path)
            tts = NeuralTTS(acoustic=acoustic, stats=stats, vocoder=path, device="cpu", cmudict=None)
        self.assertTrue(tts.nsf)
        self.assertIsNone(tts.pitch_guard)
        plan = tts.plan("Hi.", pitch_shift=12)
        audio = tts.render(plan)
        self.assertEqual(len(audio), plan.frames.sum() * 256)
        self.assertTrue(np.isfinite(audio).all())
        # The planned contour is capped near DEFAULT_PITCH_CEILING; an explicit shift is kept.
        from speechpiano.neural import DEFAULT_PITCH_CEILING
        high = {**stats, "lf0_mean": float(np.log(400.0))}  # a voice whose contour sits ~400 Hz
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nsf.pt"
            torch.save(NSFHiFiGAN().export_state(), path)
            tts = NeuralTTS(acoustic=acoustic, stats=high, vocoder=path, device="cpu", cmudict=None)
            free = NeuralTTS(acoustic=acoustic, stats=high, vocoder=path, device="cpu", cmudict=None,
                             pitch_ceiling=None)
        self.assertLess(tts.plan("Hi.").f0_hz.max(), DEFAULT_PITCH_CEILING * 2 ** (2 / 12) + 1e-6)
        self.assertGreater(free.plan("Hi.").f0_hz.max(), 350.0)
        self.assertGreater(tts.plan("Hi.", pitch_shift=12).f0_hz.max(), 1.9 * DEFAULT_PITCH_CEILING)
        if DEFAULT_VOCODER.exists():  # HiFi-GAN, asked for by name, keeps its pitch guard
            tts = NeuralTTS(acoustic=acoustic, stats=stats, vocoder="hifigan", device="cpu", cmudict=None)
            self.assertFalse(tts.nsf)
            self.assertEqual(tts.pitch_guard, DEFAULT_PITCH_GUARD)
        from speechpiano.neural import VOCODERS
        if VOCODERS["nsf_env"].exists():  # the default is then the envelope NSF, unguarded
            tts = NeuralTTS(acoustic=acoustic, stats=stats, device="cpu", cmudict=None)
            self.assertTrue(tts.nsf and tts.vocoder.envelope)
            self.assertIsNone(tts.pitch_guard)


if __name__ == "__main__":
    unittest.main()
