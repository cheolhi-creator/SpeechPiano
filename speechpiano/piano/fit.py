"""Time-aware speech -> piano fit (docs/piano_method.md, Stages 1-3).

Unlike the baseline (voice.py), which matches one slot's average spectrum at a time, this
fits **whole note waveforms**: every candidate note is the synthesizer's actual output for
that key and hold time (attack, ringing, damper release, undamped treble included), and
the piano signal is their exact sum

    y = sum_k sum_t a_k[t] * template_k(n - t*HOP)

with non-negative amplitudes a on a 10 ms onset grid.

Loss: mean L1 distance between log spectrograms at three resolutions, so that matching the
recognizer's view alone is not enough:
  - Whisper's own front end: 25 ms window, 80 mel bands (what the recognizer sees)
  - fine frequency: 64 ms window, linear 15.6 Hz bins up to 8 kHz (harmonics, pitch)
  - fine time: 8 ms window, 40 mel bands (onsets, bursts)
Each is log10 power with a floor 80 dB below the speech's peak, as Whisper does.

Stage 1  continuous fit on the onset grid (frequency-domain convolution; Adam on
         log-amplitudes) with iterative hard pruning toward a note budget, under a
         per-key minimum re-strike interval and a per-frame strike cap.
Stage 2  the surviving (key, onset, hold) become notes.
Stage 3  exact refit: each note is re-rendered with the timbre of its own velocity (the
         synthesizer's velocity layers differ in brightness), amplitudes are refit, and
         this repeats so the fitted signal *is* the rendered piano, up to overall gain.
"""
from __future__ import annotations

import bisect
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .score import HIGHEST_KEY, LOWEST_KEY, Note
from .synth import PianoSynth, gain_to_velocity, velocity_gain

SAMPLE_RATE = 16000   # Whisper's rate
HOP = 160             # 10 ms onset grid = Whisper's frame hop


def _whisper_mel_filters() -> np.ndarray:
    from faster_whisper.feature_extractor import FeatureExtractor
    return FeatureExtractor().mel_filters.astype(np.float32)  # [80, 201]


def _mel_filters(n_fft: int, n_mels: int, sr: int = SAMPLE_RATE, fmin: float = 0.0,
                 fmax: float = 8000.0) -> np.ndarray:
    """Slaney-style triangular mel filterbank [n_mels, n_fft//2+1]."""
    from speechpiano.neural.audio import _hz_to_mel, _mel_to_hz
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    lo, mid, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    fb = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return (fb * (2.0 / (hi - lo))).astype(np.float32)


class MultiResLoss:
    """Log-spectral L1 distances to a fixed target signal, over several "views".

    Reconstruction-oriented views (the whole spectrogram, 80 dB range):
      whisper    Whisper's front end: 25 ms window, 10 ms hop, 80 mel bands
      fine_freq  64 ms window, linear 15.6 Hz bins to 8 kHz (harmonics, pitch)
      fine_time  8 ms window, 40 mel bands (onsets, bursts)
    Recognition-oriented views (only the cues known to carry speech, cf. noise-vocoded
    speech: coarse band envelopes and their changes; quiet detail ignored):
      envelope   24 mel bands (100-7500 Hz) at 10 ms, 45 dB range, bands in the formant
                 region 300-3500 Hz weighted 2x. Bands this wide smooth over the voice's
                 harmonics, so the piano isn't asked to reproduce the voice's pitch.
      env_delta  frame-to-frame change of the same envelopes (onsets, transitions)
    Pitch view (what the envelope views deliberately ignore):
      harmonics  64 ms window, linear 15.6 Hz bins from 60 to 1000 Hz, 60 dB range: the
                 resolved low harmonics that carry F0 and intonation
      whisper50  Whisper's view with a 50 dB range instead of 80: the same detail, minus
                 the faint high-frequency hiss that otherwise draws undamped treble strikes
    Consonant views (Stage 4: what the level-referenced views underweight):
      shape      24 bands (100-7500 Hz), 10 ms: each frame's spectral SHAPE (log band
                 energies minus the frame mean), each band floored 60 dB below its own
                 peak, on frames where the speech is within 50 dB of its peak. A quiet /s/
                 or /f/ counts as much as a vowel; no formant weighting.
      closure    frames where the speech is 30+ dB below its peak (stop closures, pauses):
                 penalizes piano level above the speech's level + 3 dB. Ringing that fills
                 a closure costs; matching or undershooting it doesn't.
      onset      16 bands at 5 ms hop (8 ms window): the positive frame-to-frame rise of
                 log band energy, i.e. bursts and consonant onsets.
    """

    VIEWS = {
        # name: (n_fft, hop, filterbank builder, floor in dB below peak, formant weighting, kind)
        "whisper": (400, 160, lambda: _whisper_mel_filters(), 80, False, "log"),
        "fine_freq": (1024, 160, lambda: np.eye(513, dtype=np.float32)[: int(8000 / (SAMPLE_RATE / 1024)) + 1], 80, False, "log"),
        "fine_time": (128, 64, lambda: _mel_filters(128, 40), 80, False, "log"),
        "envelope": (400, 160, lambda: _mel_filters(400, 24, fmin=100.0, fmax=7500.0), 45, True, "log"),
        "env_delta": (400, 160, lambda: _mel_filters(400, 24, fmin=100.0, fmax=7500.0), 45, True, "delta"),
        "harmonics": (1024, 160, lambda: np.eye(513, dtype=np.float32)[4:65], 60, False, "log"),
        "whisper50": (400, 160, lambda: _whisper_mel_filters(), 50, False, "log"),
        "shape": (400, 160, lambda: _mel_filters(400, 24, fmin=100.0, fmax=7500.0), 60, False, "shape"),
        "closure": (400, 160, lambda: _mel_filters(400, 24, fmin=100.0, fmax=7500.0), 80, False, "closure"),
        "onset": (128, 80, lambda: _mel_filters(128, 16, fmin=100.0, fmax=7500.0), 50, False, "flux"),
    }

    def __init__(self, target: np.ndarray, active: tuple[str, ...] = ("whisper", "fine_freq", "fine_time")):
        x = torch.from_numpy(np.asarray(target, dtype=np.float32))
        self.n = len(x)
        self.active = active
        self.views = {}
        for name, (n_fft, hop, make_fb, floor_db, formant, kind) in self.VIEWS.items():
            fb = make_fb()
            w = None
            if formant:
                centers = _mel_centers(fb, n_fft)
                w = torch.from_numpy(np.where((centers >= 300) & (centers <= 3500), 2.0, 1.0).astype(np.float32))[:, None]
                w = w / w.mean()
            self.views[name] = (n_fft, hop, torch.from_numpy(fb), w, kind)
        self.windows = {v[0]: torch.hann_window(v[0]) for v in self.views.values()}
        self.targets, self.floors, self.masks = {}, {}, {}
        for name, (n_fft, hop, make_fb, floor_db, *_ ) in self.VIEWS.items():
            p = self._power(x, *self.views[name][:3])
            kind = self.views[name][4]
            if kind == "shape":
                self.floors[name] = p.max(1, keepdim=True).values * 10 ** (-floor_db / 10) + 1e-12  # per band
                level = p.sum(0)
                self.masks[name] = (level > level.max() * 1e-5).float()            # within 50 dB of peak
            elif kind == "closure":
                level = p.sum(0)
                self.floors[name] = float(level.max()) * 10 ** (-floor_db / 10)
                self.masks[name] = (level < level.max() * 1e-3).float()        # 30 dB below peak
            else:
                self.floors[name] = float(p.max()) * 10 ** (-floor_db / 10)
            self.targets[name] = self._features(name, p)

    def _power(self, y, n_fft, hop, fb):
        spec = torch.stft(y, n_fft, hop, window=self.windows[n_fft], return_complex=True)
        return fb @ (spec.real ** 2 + spec.imag ** 2)

    def _features(self, name, power):
        kind = self.views[name][4]
        if kind == "closure":
            return torch.log10(power.sum(0) + self.floors[name])
        f = torch.log10(power + self.floors[name])
        if kind == "delta":
            f = f[:, 1:] - f[:, :-1]
        elif kind == "flux":
            f = torch.relu(f[:, 1:] - f[:, :-1])
        elif kind == "shape":
            f = f - f.mean(0, keepdim=True)
        return f

    def _distance(self, name, feats):
        n_fft, hop, fb, w, kind = self.views[name]
        t = self.targets[name]
        if kind == "closure":
            m = self.masks[name]
            return (torch.relu(feats - t - 0.3) * m).sum() / m.sum().clamp(min=1.0)
        d = (feats - t).abs()
        if kind == "shape":
            m = self.masks[name]
            return (d * m).sum() / (m.sum().clamp(min=1.0) * d.shape[0])
        return (d * w).mean() if w is not None else d.mean()

    def __call__(self, y: torch.Tensor, names: tuple[str, ...] | None = None) -> dict[str, torch.Tensor]:
        """Per-view losses plus "total", the mean over the active views (or `names`)."""
        names = names or self.active
        out = {}
        for name in names:
            n_fft, hop, fb, _, _ = self.views[name]
            out[name] = self._distance(name, self._features(name, self._power(y, n_fft, hop, fb)))
        out["total"] = sum(out.values()) / len(out)
        return out

    def power_loss(self, powers: dict, names: tuple[str, ...] | None = None) -> dict[str, torch.Tensor]:
        """Same losses from power spectrograms given directly, keyed by view name (e.g. an
        expected power from the incoherent model); frames beyond the target's are cut."""
        names = names or self.active
        out = {}
        for name in names:
            frames = self.targets[name].shape[-1] + (1 if self.views[name][4] in ("delta", "flux") else 0)
            out[name] = self._distance(name, self._features(name, powers[name][..., :frames]))
        out["total"] = sum(out.values()) / len(out)
        return out

    def evaluate(self, y: np.ndarray) -> dict[str, float]:
        """All views, plus "total" over the active ones."""
        y = np.asarray(y, dtype=np.float32)
        y = torch.from_numpy(np.pad(y, (0, max(0, self.n - len(y))))[: self.n])
        with torch.no_grad():
            out = {k: float(v) for k, v in self(y, tuple(self.views)).items()}
            out["total"] = float(self(y)["total"])
            return out


def _mel_centers(fb: np.ndarray, n_fft: int) -> np.ndarray:
    freqs = np.linspace(0, SAMPLE_RATE / 2, n_fft // 2 + 1)
    return (fb * freqs).sum(1) / np.maximum(fb.sum(1), 1e-12)


@dataclass
class FitResult:
    notes: list[Note]
    audio: np.ndarray            # the fitted piano signal (= rendered notes, up to gain), 16 kHz
    losses: dict[str, float]     # final multi-resolution losses of `audio`
    history: list[tuple[str, float]] = field(default_factory=list)
    seconds: float = 0.0


class PianoFitter:
    def __init__(self, notes_per_second: float = 300.0, min_interval: float = 0.05,
                 max_strikes_per_frame: int = 8, holds: tuple[float, ...] = (0.03, 0.1, 0.3),
                 ref_velocity: float = 90.0, iters: int = 400, prune_every: int = 50,
                 refit_rounds: int = 3, refit_iters: int = 120, lr: float = 0.08,
                 loss_views: tuple[str, ...] = ("whisper", "fine_freq", "fine_time"),
                 refractory_weight: float = 0.0,
                 harmonic_sieve: bool = False, sieve_cents: float = 35.0, sieve_max_hz: float = 2000.0,
                 release_gap: float | None = None, min_velocity: float = 1.0,
                 phase_seeds: tuple[int, ...] = (), incoherent: bool = False,
                 keys: tuple[int, int] = (LOWEST_KEY, HIGHEST_KEY), threads: int | None = None,
                 synth: PianoSynth | None = None, verbose: bool = False):
        """
        notes_per_second: note budget (the fit prunes down to it).
        min_interval: minimum time between two strikes of the same key (s).
        max_strikes_per_frame: most keys struck in the same 10 ms frame.
        holds: key-hold times (s) the fit can choose from per strike.
        loss_views: which spectrogram views the fit matches (see MultiResLoss).
        refractory_weight: during the continuous fit, penalize pairs of strikes of the same
            key closer than min_interval (sum of sqrt(a_t * a_t+j)), so the fit learns to
            spread a band's energy over neighbouring keys before pruning enforces the limit.
        harmonic_sieve: on frames where the speech is voiced (YIN), only keys within
            sieve_cents of a whole multiple of the voice's F0 may strike, for keys below
            sieve_max_hz; their partials then lie on the voice's harmonic series, so the
            piano fuses into one voice at its pitch. Unvoiced frames and higher keys are free.
        release_gap: real-action repetition. When set, a key can only be struck again after
            its previous note has been released and the key has had release_gap seconds to
            rise (next strike >= start + hold + release_gap), besides min_interval. None
            allows re-striking a held key (the synthesizer then just adds the two notes).
        min_velocity: velocity floor (real actions miss very soft strikes): the refit raises
            every note to at least this velocity. Soft notes are not pruned for it: early in
            the fit most candidates are faint, and dropping them there starved the fit.
        phase_seeds: fit against several instruments that differ in partial phases,
            detuning and hammer noise (PianoSynth seeds), cycling through them during the fit
            and the refit, so the result does not hinge on one instrument's exact phases.
            Notes are still rendered with this fitter's synth (seed 1 by default); include
            its seed in the list.
        incoherent: fit the EXPECTED power spectrogram of the notes, the sum of each note's
            own power spectrogram, instead of the power of their summed waveform. On a real
            piano different keys' strings have unrelated phases, so their sounds add in power;
            a fit in this domain cannot rely on waveform interference between notes, which is
            what made exact-waveform fits collapse on an instrument with different phases.
            Uses the per-note templates at ref_velocity and skips the waveform refit.
        refit_rounds: 0 skips the exact per-note refit and returns the grid model's signal,
            in which every note has the ref_velocity timbre (only its loudness varies).
            Use for very dense fits, where the per-note refit is too large.
        """
        self.synth = synth or PianoSynth(SAMPLE_RATE)
        if self.synth.sample_rate != SAMPLE_RATE:
            raise ValueError(f"PianoFitter needs a {SAMPLE_RATE} Hz synth")
        self.notes_per_second = notes_per_second
        self.min_interval = min_interval
        self.max_strikes_per_frame = max_strikes_per_frame
        self.holds = holds
        self.ref_velocity = ref_velocity
        self.iters, self.prune_every = iters, prune_every
        self.refit_rounds, self.refit_iters, self.lr = refit_rounds, refit_iters, lr
        self.key_range = np.arange(keys[0], keys[1] + 1)
        self.verbose = verbose
        self.loss_views = loss_views
        self.refractory_weight = refractory_weight
        self.harmonic_sieve, self.sieve_cents, self.sieve_max_hz = harmonic_sieve, sieve_cents, sieve_max_hz
        self.release_gap, self.min_velocity = release_gap, min_velocity
        self.phase_seeds = tuple(phase_seeds)
        self.incoherent = incoherent
        self._synths = {}
        if threads:
            torch.set_num_threads(threads)
        self._templates = None

    def synth_for(self, seed: int | None) -> PianoSynth:
        """This fitter's synth, or one differing only in its random phases (seed)."""
        if seed is None or seed == self.synth.seed:
            return self.synth
        if seed not in self._synths:
            self._synths[seed] = PianoSynth(SAMPLE_RATE, self.synth.max_partial_hz, seed=seed)
        return self._synths[seed]

    def templates(self, seed: int | None = None) -> list[np.ndarray]:
        """One waveform per (hold, key) channel, at ref_velocity."""
        if seed is not None and seed != self.synth.seed:
            synth = self.synth_for(seed)
            return [synth.tone(int(k), self.ref_velocity, h) for h in self.holds for k in self.key_range]
        if self._templates is None:
            self._templates = [self.synth.tone(int(k), self.ref_velocity, h)
                               for h in self.holds for k in self.key_range]
        return self._templates

    def channel(self, c: int) -> tuple[int, float]:
        n = len(self.key_range)
        return int(self.key_range[c % n]), self.holds[c // n]

    # -- Stage 1: grid fit with pruning --------------------------------------------------
    def fit(self, speech: np.ndarray) -> FitResult:
        """speech: mono float at 16 kHz."""
        if self.incoherent:
            return self._fit_incoherent(speech)
        t0 = time.time()
        loss = MultiResLoss(speech, self.loss_views)
        seeds = self.phase_seeds or (None,)
        temp_sets = [self.templates(sd) for sd in seeds]
        temps = temp_sets[0]
        n_in = len(speech)
        T_on = -(-n_in // HOP)
        L = max(len(t) for ts in temp_sets for t in ts)
        T = -(-(n_in + L) // HOP)
        N = T * HOP
        C = len(temps)
        banks = []
        for ts in temp_sets:
            bank = np.zeros((C, N), dtype=np.float32)
            for c, t in enumerate(ts):
                bank[c, :len(t)] = t
            banks.append(torch.fft.rfft(torch.from_numpy(bank)))
            del bank
        Tk = banks[0]
        tile = torch.arange(N // 2 + 1) % T

        def render(a, bank=None):
            A = torch.fft.fft(a.to(torch.complex64), dim=1)[:, tile]
            return torch.fft.irfft((A * (Tk if bank is None else bank)).sum(0), n=N)[:n_in]

        rms_t = float(np.sqrt(np.mean(np.square(speech)))) + 1e-9
        rms_k = float(np.sqrt(np.mean([np.mean(t[: HOP * 10] ** 2) for t in temps])))
        scale = rms_t / rms_k
        g = torch.Generator().manual_seed(0)
        theta = (np.log(scale * 0.02) + 0.1 * torch.randn(C, T, generator=g)).requires_grad_(True)
        mask = torch.zeros(C, T)
        mask[:, :T_on] = 1.0
        if self.harmonic_sieve:
            mask[:, :T_on] *= torch.from_numpy(self._sieve(speech, T_on))
        opt = torch.optim.Adam([theta], lr=self.lr)

        budget_final = max(1, int(self.notes_per_second * n_in / SAMPLE_RATE))
        n_prunes = max(1, self.iters // self.prune_every - 1)
        start_budget = float(mask.sum())
        history = []
        gap = int(round(self.min_interval * SAMPLE_RATE / HOP))
        n_keys = len(self.key_range)

        def refractory(a):
            per_key = a.reshape(len(self.holds), n_keys, -1).sum(0) / scale
            pen = sum(torch.sqrt(per_key[:, j:] * per_key[:, :-j] + 1e-20).sum() for j in range(1, gap))
            return pen / T_on

        for it in range(1, self.iters + 1):
            a = torch.exp(theta) * mask
            total = loss(render(a, banks[it % len(banks)]))["total"]
            if self.refractory_weight and gap > 1:
                total = total + self.refractory_weight * refractory(a)
            opt.zero_grad()
            total.backward()
            opt.step()
            if it % self.prune_every == 0 and it < self.iters:
                k = it // self.prune_every
                budget = int(start_budget * (budget_final / start_budget) ** (k / n_prunes))
                with torch.no_grad():
                    amp = (torch.exp(theta) * mask).numpy()
                mask = torch.from_numpy(self._select(amp, max(budget, budget_final)).astype(np.float32))
                history.append((f"prune{k}", float(total.detach())))
                if self.verbose:
                    print(f"  it {it} loss {float(total):.3f} notes {int(mask.sum())}", flush=True)

        with torch.no_grad():
            amp = (torch.exp(theta) * mask).numpy()
        support = self._select(amp, budget_final)
        history.append(("grid", float(loss(render(torch.from_numpy(amp * support)))["total"])))

        if self.refit_rounds == 0:
            amp = amp * support
            with torch.no_grad():
                y = render(torch.from_numpy(amp)).numpy()
            vel = gain_to_velocity(amp / amp.max())
            notes = [Note(t * HOP / SAMPLE_RATE, self.channel(int(c))[1], self.channel(int(c))[0], float(vel[c, t]))
                     for c, t in zip(*np.nonzero(vel >= 1.0))]
            notes.sort(key=lambda n: (n.start, n.key))
            return FitResult(notes, y, loss.evaluate(y), history, time.time() - t0)

        # Stage 2 -> 3: notes, then exact per-note refit.
        cs, ts = np.nonzero(support)
        notes = [(self.channel(int(c)), int(t), float(amp[c, t])) for c, t in zip(cs, ts)]
        notes, y = self._refit(notes, loss, n_in, history)
        return FitResult(notes, y, loss.evaluate(y), history, time.time() - t0)

    def _fit_incoherent(self, speech: np.ndarray) -> FitResult:
        """Stage 1 in the expected-power domain: Y_view[b, j] = sum_c sum_t a_c[t]^2 P_c[b, j - r t]
        (P_c: channel c's template power spectrogram in that view, r = HOP / view hop),
        as one FFT convolution per view."""
        t0 = time.time()
        loss = MultiResLoss(speech, self.loss_views)
        temps = self.templates()
        n_in = len(speech)
        T_on = -(-n_in // HOP)
        C = len(temps)
        # template power spectrograms per distinct STFT setting (zero-padded before the onset)
        groups, view_group = {}, {}
        for name in self.loss_views:
            n_fft, hop, fb, _, _ = loss.views[name]
            gk = (n_fft, hop, tuple(fb.shape), round(float(fb.sum()), 4))
            view_group[name] = gk
            if gk in groups:
                continue
            win = torch.hann_window(n_fft)
            pw = []
            for t in temps:
                spec = torch.stft(torch.from_numpy(np.asarray(t, dtype=np.float32)), n_fft, hop, window=win,
                                  center=True, pad_mode="constant", return_complex=True)
                pw.append(fb @ (spec.real ** 2 + spec.imag ** 2))
            L = max(q.shape[1] for q in pw)
            r = HOP // hop
            n_frames = n_in // hop + 1
            Nf = T_on * r + L
            P = torch.zeros(C, fb.shape[0], Nf)
            for c, q in enumerate(pw):
                P[c, :, :q.shape[1]] = q
            groups[gk] = (torch.fft.rfft(P, dim=-1), r, Nf, n_frames)

        def expected_powers(a):
            a2 = a[:, :T_on] ** 2
            out = {}
            for gk, (Pf, r, Nf, n_frames) in groups.items():
                up = torch.zeros(C, Nf)
                up[:, : T_on * r: r] = a2
                Y = torch.fft.irfft(torch.einsum("cf,cbf->bf", torch.fft.rfft(up, dim=-1), Pf), n=Nf, dim=-1)
                out[gk] = torch.clamp(Y[:, :n_frames], min=0.0)
            return {name: out[view_group[name]] for name in self.loss_views}

        rms_t = float(np.sqrt(np.mean(np.square(speech)))) + 1e-9
        rms_k = float(np.sqrt(np.mean([np.mean(t[: HOP * 10] ** 2) for t in temps])))
        scale = rms_t / rms_k
        g = torch.Generator().manual_seed(0)
        theta = (np.log(scale * 0.02) + 0.1 * torch.randn(C, T_on, generator=g)).requires_grad_(True)
        mask = torch.ones(C, T_on)
        if self.harmonic_sieve:
            mask *= torch.from_numpy(self._sieve(speech, T_on))
        opt = torch.optim.Adam([theta], lr=self.lr)
        budget_final = max(1, int(self.notes_per_second * n_in / SAMPLE_RATE))
        n_prunes = max(1, self.iters // self.prune_every - 1)
        start_budget = float(mask.sum())
        history = []
        for it in range(1, self.iters + 1):
            a = torch.exp(theta) * mask
            total = loss.power_loss(expected_powers(a))["total"]
            opt.zero_grad()
            total.backward()
            opt.step()
            if it % self.prune_every == 0 and it < self.iters:
                k = it // self.prune_every
                budget = int(start_budget * (budget_final / start_budget) ** (k / n_prunes))
                with torch.no_grad():
                    amp = (torch.exp(theta) * mask).numpy()
                mask = torch.from_numpy(self._select(amp, max(budget, budget_final)).astype(np.float32))
                history.append((f"prune{k}", float(total.detach())))
                if self.verbose:
                    print(f"  it {it} loss {float(total):.3f} notes {int(mask.sum())}", flush=True)
        # final refinement of the kept amplitudes, with the velocity floor
        with torch.no_grad():
            amp = (torch.exp(theta) * mask).numpy()
        support = self._select(amp, budget_final)
        mask = torch.from_numpy(support.astype(np.float32))
        # amplitudes are linear gains, so the floor is velocity_gain(min_velocity) of the loudest
        floor = float(amp[support].max() * velocity_gain(self.min_velocity)) if self.min_velocity > 1 else 0.0
        theta2 = torch.log(torch.from_numpy(np.maximum(amp, 1e-12).astype(np.float32))).requires_grad_(True)
        opt = torch.optim.Adam([theta2], lr=self.lr)
        for _ in range(self.refit_iters):
            a = torch.clamp(torch.exp(theta2), min=floor) * mask
            total = loss.power_loss(expected_powers(a))["total"]
            opt.zero_grad()
            total.backward()
            opt.step()
        with torch.no_grad():
            amp = (torch.clamp(torch.exp(theta2), min=floor) * mask).numpy()
        history.append(("incoherent", float(total.detach())))
        # amplitude -> velocity (the template is at ref_velocity; loudness gain = amp * vg(ref))
        gain = amp * velocity_gain(self.ref_velocity)
        vel = gain_to_velocity(gain / gain.max())
        notes = [Note(t * HOP / SAMPLE_RATE, self.channel(int(c))[1], self.channel(int(c))[0], float(vel[c, t]))
                 for c, t in zip(*np.nonzero(support & (vel >= max(1.0, self.min_velocity - 1e-3))))]
        notes.sort(key=lambda n: (n.start, n.key))
        y = self.synth.render(notes, normalize=None)[:n_in] if notes else np.zeros(n_in, np.float32)
        return FitResult(notes, y, loss.evaluate(y), history, time.time() - t0)

    def _sieve(self, speech: np.ndarray, T_on: int) -> np.ndarray:
        """[C, T_on] allowed strikes under the harmonic sieve."""
        from speechpiano.neural.audio import yin_f0
        from .score import key_frequency
        f0 = yin_f0(np.asarray(speech, dtype=np.float64), sr=SAMPLE_RATE, hop=HOP, fmin=65.0, fmax=500.0)
        f0 = np.pad(f0, (0, max(0, T_on - len(f0))))[:T_on]
        # a strike's sound lasts into the next frames: use the F0 two frames (20 ms) later
        # where the onset frame itself is unvoiced
        later = np.concatenate([f0[2:], np.zeros(2)])
        f0 = np.where(f0 > 0, f0, later)
        fk = np.array([key_frequency(int(k)) for k in self.key_range])
        ratio = fk[:, None] / np.maximum(f0[None, :], 1e-9)
        n = np.round(ratio)
        cents = np.abs(1200 * np.log2(np.maximum(ratio, 1e-9) / np.maximum(n, 1)))
        ok = (f0[None, :] <= 0) | (fk[:, None] > self.sieve_max_hz) | ((n >= 1) & (cents <= self.sieve_cents))
        return np.tile(ok, (len(self.holds), 1)).astype(np.float32)

    def _select(self, amp: np.ndarray, budget: int) -> np.ndarray:
        """Support [C, T]: per key, strikes at least min_interval apart (strongest first,
        best hold per strike); at most max_strikes_per_frame per frame; then the
        `budget` strongest overall."""
        n_keys, n_holds = len(self.key_range), len(self.holds)
        A = amp.reshape(n_holds, n_keys, -1)
        per_key, best_hold = A.max(0), A.argmax(0)                   # [K, T]
        gap = max(1, int(round(self.min_interval * SAMPLE_RATE / HOP)))
        keep = np.zeros_like(per_key, dtype=bool)
        if self.release_gap is not None:
            # a strike with hold h occupies its key until start + max(gap, h + release_gap)
            span = [max(gap, int(np.ceil((h + self.release_gap) * SAMPLE_RATE / HOP))) for h in self.holds]
            for k in range(n_keys):
                row = per_key[k]
                nz = np.nonzero(row > 0)[0]
                starts, ends = [], []     # chosen strikes of this key, sorted by start
                for t in nz[np.argsort(-row[nz])]:
                    e = t + span[best_hold[k, t]]
                    i = bisect.bisect_left(starts, t)
                    if i > 0 and ends[i - 1] > t:          # an earlier strike still occupies the key
                        continue
                    if i < len(starts) and starts[i] < e:  # it would still occupy the key at the next one
                        continue
                    starts.insert(i, t)
                    ends.insert(i, e)
                    keep[k, t] = True
        else:
            for k in range(n_keys):
                row = per_key[k]
                nz = np.nonzero(row > 0)[0]
                blocked = np.zeros(len(row), dtype=bool)
                for t in nz[np.argsort(-row[nz])]:
                    if not blocked[t]:
                        keep[k, t] = True
                        blocked[max(0, t - gap + 1): t + gap] = True
        vals = np.where(keep, per_key, 0.0)
        if self.max_strikes_per_frame:
            order = np.argsort(-vals, axis=0)
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, np.arange(n_keys)[:, None].repeat(vals.shape[1], 1), 0)
            vals = np.where(rank < self.max_strikes_per_frame, vals, 0.0)
        flat = vals.ravel()
        if np.count_nonzero(flat) > budget:
            thresh = np.partition(flat, len(flat) - budget)[len(flat) - budget]
            vals = np.where(vals >= thresh, vals, 0.0)
        support = np.zeros_like(amp, dtype=bool).reshape(n_holds, n_keys, -1)
        kk, tt = np.nonzero(vals > 0)
        support[best_hold[kk, tt], kk, tt] = True
        return support.reshape(amp.shape)

    # -- Stage 3: exact refit --------------------------------------------------------------
    def _refit(self, notes, loss: MultiResLoss, n_in: int, history: list):
        """notes: [((key, hold), onset_frame, amplitude at ref timbre)]. Returns Note list and
        the signal they render to (normalized gain)."""
        ref_gain = velocity_gain(self.ref_velocity)
        amps = np.array([a for _, _, a in notes]) * ref_gain   # linear gain relative to v=127
        y = np.zeros(n_in, dtype=np.float32)
        for rnd in range(self.refit_rounds + 1):
            top = amps.max()
            vel = np.clip(gain_to_velocity(amps / top), 1.0, 127.0)
            # unit-gain waveforms with each note's own velocity timbre
            idx, vals, owner = [], [], []
            seeds = self.phase_seeds or (None,)
            synth = self.synth_for(None if rnd == self.refit_rounds else seeds[rnd % len(seeds)])
            for i, (((key, hold), t, _), v) in enumerate(zip(notes, vel)):
                w = synth.tone(key, float(v), hold) / velocity_gain(float(v))
                start = t * HOP
                w = w[: max(0, n_in - start)]
                idx.append(np.arange(start, start + len(w), dtype=np.int32))
                vals.append(w.astype(np.float32))
                owner.append(np.full(len(w), i, dtype=np.int32))
            idx = torch.from_numpy(np.concatenate(idx))
            vals = torch.from_numpy(np.concatenate(vals).astype(np.float32))
            owner = torch.from_numpy(np.concatenate(owner))

            def render(a):
                return torch.zeros(n_in).index_add(0, idx, vals * a[owner])

            if rnd == self.refit_rounds:
                with torch.no_grad():
                    y = render(torch.from_numpy(amps.astype(np.float32))).numpy()
                break
            theta = torch.log(torch.from_numpy(np.maximum(amps, 1e-12).astype(np.float32))).requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=self.lr)
            floor = float(amps.max() * velocity_gain(self.min_velocity)) if self.min_velocity > 1 else 0.0
            for _ in range(self.refit_iters):
                total = loss(render(torch.clamp(torch.exp(theta), min=floor)))["total"]
                opt.zero_grad()
                total.backward()
                opt.step()
            amps = torch.clamp(torch.exp(theta), min=floor).detach().numpy().astype(np.float64)
            history.append((f"refit{rnd + 1}", float(total)))
            if self.verbose:
                print(f"  refit {rnd + 1} loss {float(total):.3f}", flush=True)

        top = amps.max()
        vel = gain_to_velocity(amps / top)
        out = []
        for ((key, hold), t, _), v in zip(notes, vel):
            if v >= max(1.0, self.min_velocity - 1e-6):
                out.append(Note(t * HOP / SAMPLE_RATE, hold, key, float(min(v, 127.0))))
        out.sort(key=lambda n: (n.start, n.key))
        return out, y
