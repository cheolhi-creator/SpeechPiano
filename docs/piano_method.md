# Choosing piano keys to reproduce a voice: method outline

Status: **Stages 1-3 implemented** in `speechpiano/piano/fit.py`, with a simplified Stage 0
(no VAD or liftering; the envelope loss plays that role). Stage 4 (speech-specific layers),
the differentiable-recognizer loss of §4 and the learned model of §5 are not built. The
frame-wise baseline (`speechpiano/piano/voice.py`) stays as a reference. Measured numbers
are in `docs/piano_eval.md`: 3.4% WER with the envelope loss at ~1,000 notes/s, but only
without realistic re-strike limits.

As built, compared with the outline below:
- Stage 1 fits waveforms, not mel templates: the sum of note waveforms is exact, computed as
  one frequency-domain convolution on a 10 ms onset grid, with three hold times per strike.
  Sparsity comes from iterative hard pruning toward a note budget, not an L1 term (L1 on
  exp-parameterized amplitudes did not remove notes).
- The loss: band envelopes and their frame-to-frame changes (recognition cues) plus a
  resolved-low-harmonics view (pitch) works best. Envelopes alone are as intelligible but
  monotone; Whisper's log-mel view keeps some pitch but is less intelligible and adds treble
  tinkling. Multi-resolution reconstruction views exist in the code but did worse at a
  fixed note budget.
- Playability limits (re-strike interval, keys per 10 ms) are enforced during pruning; a
  refractory penalty for the continuous fit exists (`refractory_weight`) but is untested.
- Stage 3 is an exact refit in which every note is re-rendered at its own velocity's timbre,
  so the fitted signal is exactly what the synthesizer plays.

## 1. Problem

Given speech `x(t)` and the piano synthesizer `S` (88 keys, velocity 1–127, key-down/key-up
times), find a note list `N = {(onset, duration, key, velocity)}` such that `S(N)` is
recognized as the same words as `x`:

```
N* = argmin_N  L_spec(S(N), x) + α·L_env(S(N), x) + β·L_asr(S(N), x) + λ·C(N)
```

- `L_spec`: spectral-shape loss on the vocoder's mel analysis (β-divergence or log-mel
  distance, band-equalized).
- `L_env`: per-band temporal envelope / modulation loss (2–16 Hz), which carries syllable
  rhythm and consonant onsets.
- `L_asr`: distance between recognizer representations of `S(N)` and `x` (see §4).
- `C(N)`: cost and constraints — note count, polyphony, re-strike interval, playability.

The fit must happen **on the true synthesizer output**, not on a frame-independent
approximation, because a piano note is not a frame: it has an attack, it rings into the
following frames, and only the damper (key-up) can make it silent.

## 2. What must survive (and what the baseline evaluation says)

Intelligibility lives mostly in:

1. the **spectral envelope** — formants F1–F3 and their transitions;
2. the **temporal envelope** — syllable rhythm, stop closures (silence), bursts;
3. **high-frequency noise** for fricatives (/s/, /sh/, /f/);
4. voicing and pitch, a distant fourth for English.

The baseline evaluation (`docs/piano_eval.md`, Whisper, share of words recovered)
shows where the loss happens:

| Stage | 21.5 strikes/s | 43 strikes/s |
|---|---|---|
| Original | 99.5% | 99.5% |
| Speech mel averaged per strike slot, vocoded (time grid only) | 98% | 99.5% |
| 88-key spectral fit, vocoded (key choice) | 33–53% | 79% |
| Same notes played by the piano (piano acoustics) | 0–1% | 7% |

- A strike grid of ≤ 46 ms costs nothing on its own; 93 ms loses half the words.
- Key choice by per-slot spectral fit costs a lot at 21.5/s, much less at 43/s, and the
  fitting loss matters (KL best).
- **Most of the loss is in the last row**: the fit assumes each note is a one-slot
  spectrum, but a real note has an attack, rings across slots, and re-strikes at the
  grid rate (an audible buzz).

So the method should spend its effort on (1) modeling what the piano actually does over
time — the fit must be done against the notes' real time evolution — and (2) fitting the
envelope with a ratio-sensitive loss plus recognizer feedback, since spectral distance
alone didn't track intelligibility.

## 3. Pipeline

### Stage 0 — analysis
- Resample to 22.05 kHz; mel magnitude identical to the vocoder (`neural/audio.py`).
- Loudness normalization; voice activity detection (silences become key-ups).
- **Envelope target**: cepstrally lifter or mel-smooth each frame so the target is the
  formant envelope, not the voice's own harmonics (the piano can't follow F0 harmonics
  anyway; trying to match them wastes keys on a pitch the listener barely needs).
- Optional F0 track (the YIN in `neural/audio.py`) for a separate pitch voice (Stage 4).
- Optional slowdown (time stretch ×1.2–1.5) as an explicit, reported trade-off.

### Stage 1 — convolutive dictionary fit (continuous)
Model the piano mel spectrogram as a sum of time-shifted note spectrograms:

```
Ŝ[f, t] = Σ_k Σ_τ  a_k[t-τ] · W_k,v[f, τ]
```

`W_k,v[f, τ]` is the mel spectrogram of key `k` at velocity layer `v`, from strike
(τ = 0) through ~0.5 s of ringing — rendered once from `PianoSynth`, so the dictionary
*is* the synthesizer. `a_k[t]` are non-negative onset activations on a fine grid
(one mel hop, 11.6 ms). Fit with β-divergence convolutive NMF (NMFD) with the
dictionary fixed, plus:

- L1 sparsity on activations (few strikes);
- a per-key refractory penalty (a key can't usefully re-strike every 12 ms);
- a polyphony cap per time window.

Damping is the one effect this linear model misses: add a second dictionary of "damped"
templates (key held for d ∈ {1, 2, 4, 8} slots) and let the fit choose between them,
which covers stops and pauses.

### Stage 2 — discretize into notes
- Peak-pick activations into strikes (onset, key, gain); map gain to velocity via the
  synthesizer's curve (`gain_to_velocity`).
- Choose each note's duration from the damped/undamped choice; force key-up at detected
  silences and stop closures.
- Enforce hard constraints: key range, minimum re-strike interval, max polyphony
  (e.g. ≤ 30 for a player-piano mechanism, ≤ 10 for a human-playable version).
- Velocity-dependent timbre: refit each note's velocity with the template of its own
  velocity layer, not a reference layer.

### Stage 3 — analysis-by-synthesis refinement (discrete)
Render `S(N)`, compute the full loss, and improve the note list with local moves:
add / delete a note, shift onset ±1 hop, change velocity, change duration, swap a key for
its neighbor. Greedy coordinate descent first, then simulated annealing or beam search
over moves. This is where the real synthesizer (not the linear model) is the judge, and
where the ASR term enters, because it's too costly per iteration in Stage 1.

Alternative to local search: a **differentiable piano** (torch port of `PianoSynth`:
continuous velocity, soft onset relaxation), optimizing velocities and soft onsets by
gradient through `L_spec + L_env + L_asr`, then re-discretizing.

### Stage 4 — speech-specific layers on top
- **Fricatives**: dense short clusters in the top octave (C7–C8, whose partials reach the
  4–8 kHz band); the hammer noise helps here.
- **Bursts**: one short loud broadband cluster at the release instant.
- **Closures**: all dampers down — silence is the cue.
- **Intonation (optional)**: one low-polyphony "melody" voice following the quantized F0
  contour on voiced segments, weighted low in the loss so it never displaces formants.

## 4. The recognizer in the loop

`L_asr` options, from cheapest to most direct:

1. **Encoder-feature distance**: L2/cosine distance between Whisper encoder outputs of
   `S(N)` and `x`. Needs Whisper's torch weights (openai-whisper or `transformers`);
   the `faster-whisper` CTranslate2 model used for scoring is not differentiable.
2. **Phone posteriors**: CTC phone recognizer (e.g. a wav2vec2 phoneme model), KL between
   the posteriors of `S(N)` and `x` — or of `S(N)` and the forced-aligned phones of the
   transcript, using the aligner already trained in this repo.
3. **Decoded-text check**: run full recognition only to accept/reject Stage 3 moves on
   a schedule, never per move.

Guard against overfitting to one recognizer: optimize with one (e.g. Whisper small or a
phone model) and evaluate with a different one (Whisper medium.en), as the harness does.

## 5. Learned alternative (later)

Amortize the optimization: train a network `speech mel → piano roll (onset, velocity,
duration per key)` on LJSpeech (13k clips here), with the differentiable piano and the
losses above as the training objective (DDSP-style). Use Stage 1–3 outputs as targets
for warm-starting. Inference is then one forward pass.

## 6. How to measure progress

`tools/eval_piano.py` already gives, per condition: WER and CER against the transcript,
WER against the recognizer's transcript of the original, mel distance, notes per second,
and two vocoder controls that separate "lost in the representation" from "lost in the
piano acoustics". Each stage above should be an ablation row. Add when the method lands:

- a phone error rate (more graded than WER when few words survive);
- a second recognizer for evaluation;
- a held-out speaker set (the dictionary must not be tuned to the LJ voice);
- listening tests — a human with the transcript in hand hears much more than Whisper.
