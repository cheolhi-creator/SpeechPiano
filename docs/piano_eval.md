# Speaking piano: evaluation

## Headline: time-aware fit

The time-aware fit (`speechpiano/piano/fit.py`, method Stages 1-3) makes the piano
intelligible to Whisper, where the baseline was not. Same 12 held-out clips and recognizer
as below; the piano audio is the synthesizer's actual rendering of the note list
(`samples/piano_eval/fit-*/`).

| Condition | Notes/s | WER | CER | Words recovered | PER (wav2vec2) |
|---|---|---|---|---|---|
| original recording | – | 0.5% | 0.1% | 99.5% | 4.3% |
| baseline, best (piano-r40) | 535 | 102.4% | 85.2% | 6.7% | 90.4% |
| **fit-w1000**: fit to Whisper's log-mel view | 956 | **10.1%** | 5.7% | **90.4%** | **14.7%** |
| **fit-env1000**: fit to band envelopes + their changes | 971 | **3.4%** | 1.9% | **97.1%** | **12.6%** |
| **fit-harm1000**: envelopes + resolved low harmonics (pitch) | 961 | **4.8%** | 2.5% | **95.7%** | **10.6%** |
| fit-harm2000-i50-c16: same, >= 50 ms re-strike, <= 16 keys per 10 ms | 880 | 14.9% | 7.4% | 86.5% | 42.9% |
| fit-harm1000-k48: harmonics loss, keys C3 (130.8 Hz) and up only | 970 | 2.4% | 0.7% | 97.6% | 9.2% |
| **fit-cons2000-k48 (final)**: + consonant views, 2,000 notes/s | 1,960 | **0.5%** | **0.1%** | **99.5%** | **4.9%** |

**Final setting: fit-cons2000-k48** (the default of `tools/voice_to_piano.py`). On the 12
evaluation sentences Whisper's transcripts of the piano are word for word the same as its
transcripts of the original recordings (WER against them 0.0%; 0.5% against the reference
text, the same one error as on the recordings). wav2vec2 phoneme errors are 4.9% (recordings
4.3%), by class: stops 1% (0%), fricatives 4% (2%), nasals 1% (0%), liquids/glides 7% (6%),
vowels 6% (7%). Pitch: within a semitone of the voice on 54.6% of voiced frames, contour
correlation 0.73. A human listener, unprompted, heard 64% of the words on fresh sentences
(listening session 3, below). Fitting takes about 15 minutes of CPU per clip here (11,059 s
for 12 clips, sharing the machine).

**Update, after listening:** a human listener heard fit-harm1000 as mostly murmur, catching
occasional words, while both recognizers scored it near 95% of words. The fit had put 40% of
its notes (29% of strike energy) below C3, where this female voice has almost no energy:
bass strings used for their dense inharmonic partials, accepted by recognizers as filler in
the right bands. Restricting the keyboard to C3 and up (fit-harm1000-k48) moved that energy
into C3-C5 and made the machine scores better too (2.4% WER, 9.2% PER), with pitch within a
semitone on 54.4% of voiced frames (contour correlation 0.70). A listening test with fresh
sentences (`tools/render_listening_set.py`, page built from `tools/listening_test_files.py`)
measures what people hear.

**Previously recommended: fit-harm1000.** It is the best on phonemes, within noise of the best on
words (3 more word errors in 208 than fit-env1000), and the only one that keeps the
speaker's intonation: F0 within a semitone of the voice on 59.6% of voiced frames, contour
correlation 0.73 (fit-w1000: 32.1%, 0.63; fit-env1000: 1.3%, 0.23; see "Pitch" below). With
realistic playability limits (last row) words mostly survive but phonemes do not; pitch
partly does (43.6%, 0.67).

**Second judge** (`tools/phoneme_piano.py`, wrapping the shared `tools/phoneme_eval.py`):
wav2vec2 phoneme recognizer (facebook/wav2vec2-lv-60-espeak-cv-ft), raw-waveform front end,
no language model, so it can neither fill in words from context nor benefit from matching
Whisper's mel view. It agrees with Whisper: fit-env1000 12.6% phoneme error rate (PER)
against 4.3% for the recordings and 86-92% for every baseline piano. For scale, the
repo's from-scratch formant voice scores 15-26% PER on the same 12 sentences. The fit's
most frequent errors are dropped consonants: L (5), S (4), N (3), F (3), K (2) - weak
fricatives, nasals and liquids, against vowel-quality slips for the recordings.
The vocoder controls are much worse on this judge than on Whisper (voc-fit-r40: 62% PER
vs 79% of words recovered), i.e. Whisper's language model was filling in a lot there.

Remaining errors of fit-env1000 (7 words in 208): "who" -> "You", "with" -> "of",
"at Bristol" -> "at first thought", "indispensably" -> "indispensable",
"Convicted" -> "Condicted". fit-w1000 additionally gets "Newgate" -> "your date",
"far worse" -> "followers", "come forward when the chance was" -> "confirm the chances".

What made the difference, measured on 2 clips while building it:

1. **Fitting whole notes, not slots.** Each candidate note is the synthesizer's real
   waveform (attack, ringing, damper), summed exactly. At ~1,000 notes/s this alone takes
   Whisper from 0 words to 8/10 and 20/20.
2. **A coherent synthesizer.** The tone generator originally drew different random
   partial phases and detuning for each velocity layer of a key, so a note between two
   layers crossfaded two incoherent strings. Fits of thousands of overlapping notes rely on
   exact waveform relations, and this broke them (Whisper-view error 0.62 -> 0.97). Layers
   now share phases and detuning (`synth.py`); the error after rendering is 0.69.
3. **Matching recognition cues instead of everything** (`envelope` + `env_delta` views:
   24 bands, 10 ms, 45 dB range, formant region weighted 2x, plus frame-to-frame changes).
   This does not copy Whisper's view, yet it is the better of the two (3.4% vs 10.1% WER).
   Bands this wide don't ask the piano to reproduce the voice's harmonics, which it can't.

Note density (2 clips, Whisper-view loss, single-timbre model): 1,000 notes/s -> 7/10 and
20/20 words; 3,000 -> 9/10, 20/20; ~8,600 (the maximum: every key every 10 ms) -> 10/10,
20/20.

### Listening test: what a person hears

Page: https://claude.ai/artifact/8qPR5hbSEm5z28ZT2sQWGs (`tools/render_listening_set.py`,
`tools/listening_test_files.py`, scored by `tools/score_listening.py`; data in
`samples/piano_listen/results.json`). 12 fresh held-out sentences (validation clips 12-23,
never heard as piano by the listener), 4 per method, methods unnamed and in random order.
The listener types what they hear (unlimited replays), then sees the sentence and rates how
much they can follow on re-listening. One listener (the project's author), one session.

| method | your words recovered | your WER | Whisper, same clips | Whisper, all 12 | PER, all 12 | rating after reveal |
|---|---|---|---|---|---|---|
| fit-harm1000-k48 (C3 and up) | 28/69 (41%) | 62% | 99% | 97% | 14.0% | most, few, most, most |
| fit-harm1000 | 34/77 (44%) | 62% | 97% | 95% | 14.5% | most, few, most, few |
| fit-w1000 | 9/60 (15%) | 87% | 87% | 86% | 18.5% | few, few, few, few |

- **The human-machine gap is large:** ~40% of words for a person, ~97% for Whisper on the
  same audio. The recognizer numbers above overstate intelligibility to people by more than
  2x.
- **The harmonics loss is clearly better for people than the Whisper-view loss** (41-44% vs
  15%), even though fit-w1000 sounded more voice-like on first impression.
- **C3-and-up vs all keys: no difference measurable here** (41% vs 44% with 4 sentences each;
  a single sentence moves either number by 10 points).
- **Errors keep the rhythm and vowels and lose consonant identity:** "Suspicion grew almost
  to certainty" -> "The fashion grew almost to servitude"; "Rain fell heavily at intervals,
  but did not thin the concourse" -> "The brains have the interval, but deduct then the
  concourse"; "a telegraphic message, then newly adapted to ... criminal detection" ->
  "A telegraphic message, then you would advance ... criminal detention". Once the text is
  known, "most of it" can be followed on the harmonics versions.

### Korean (`tools/eval_piano_ko.py`)

The same fit, unchanged, on 12 held-out KSS recordings (female voice actor; silences
trimmed to 0.15 s, 33 s in all). Judges: Whisper large-v3 (`language="ko"`, VAD filter)
scored as Hangul-syllable CER, and the fine-tuned Korean wav2vec2 phone model (PER).

| Condition | Notes/s | CER | PER | Exact sentences |
|---|---|---|---|---|
| original recording | – | 0.7% | 11.0% | 11/12 |
| fit-cons2000-k48 | 1,962 | 2.6% | 23.5% | 10/12 |
| fit-cons1000-k48 | 970 | 3.3% | 33.3% | 9/12 |
| fit-cons700-k48 | 673 | 149.7% | 39.0% | 7/12 |

The CER is dominated by one 0.5 s, two-syllable clip ("세 분"), which every piano version
loses (at 700 notes/s Whisper loops on it); without it CER is 0.0 / 0.7 / 2.0 / 4.6%.
Whisper's language model fills in a lot here: PER doubles even at 2,000 notes/s, against
4.3% -> 4.9% in English.

A native listener did far better than the phone model. In a blind test (12 fresh
sentences, 4 per method), they typed 140 of 153 syllables (92%) correctly: 700 notes/s 37/37
(including "세 분"), 1,000 notes/s 46/59, 2,000 notes/s 57/57. The 1,000 group happened to
hold the hardest sentence, so these three numbers don't rank the methods. The result does
mean everyday Korean survives even the ~700 notes/s a DIN-MIDI piano can take.

### Consonant layers (Stage 4)

The listening test showed rhythm and vowels surviving and consonants lost. Three loss views
target what the level-referenced views underweight (`fit.MultiResLoss`): **shape** (each
frame's spectral shape, loudness removed, per-band 60 dB floors, so a quiet /s/ counts like a
vowel), **closure** (penalizes piano energy above the speech in frames 30+ dB below its
peak: ringing that fills stop closures and pauses), **onset** (positive rise of 16-band
log energy at 5 ms: bursts). 4 clips (72 words, 270 phonemes), keys C3 and up, 1,000 notes/s:

| loss | words | PER | stops | fricatives | nasals | liquids/glides | vowels | F0 within 1 st |
|---|---|---|---|---|---|---|---|---|
| envelope + harmonics | 71/72 | 10.7% | 7% | 11% | 0% | 20% | 10% | 55.8% |
| + shape | 71/72 | 5.6% | 0% | 7% | 0% | 8% | 6% | 53.2% |
| **+ shape + closure + onset** (`fit-cons`) | **72/72** | **4.4%** | 2% | **5%** | 0% | **4%** | 6% | 55.1% |

(Phoneme classes by `tools/phoneme_classes.py`; for reference, the original recordings on the
12-clip set: stops 0%, fricatives 2%, nasals 0%, liquids 6%, vowels 7%, PER 4.3%.) On the
machine judge the consonant fit is at the recordings' level.

**Listening session 2** (same page, 12 new held-out sentences, validation clips 24-35, data in
`samples/piano_listen2/results.json`):

| method | your words recovered | your WER | rating after reveal | Whisper, all 12 | PER, all 12 |
|---|---|---|---|---|---|
| fit-harm1000-k48 (session 1's best) | 13/66 (20%) | 82% | most, few, few, few | 94% | 8.6% |
| **fit-cons1000-k48** (+ consonant views) | **26/65 (40%)** | **62%** | **most x4** | 93% | 5.8% |
| fit-cons1000-k48 at 44.1 kHz | 0/79 | 100% | nothing x4 | 6% | 66% |

The consonant views **doubled what the listener heard** on the same session's sentences
(session 2's sentences were harder than session 1's: the same baseline method got 41% there
and 20% here, so compare within a session). The 44.1 kHz row is a rendering bug, not a
bandwidth result: the synthesizer drew each key's random partial phases from a sequence
whose length depended on how many partials fit below the sample rate's limit, so at 44.1 kHz
the same notes had different phases than in the 16 kHz render they were fitted to, and the
phase-sensitive fit fell apart (Whisper 6%). Fixed in `synth.py`: phases and hammer noise
are drawn for the 16 kHz reference band at any rate (16 kHz output is bit-identical to
before; a 44.1 kHz note now correlates >= 0.999 with its 16 kHz version). 

**Listening session 3** (12 new sentences, validation clips 36-47, data in
`samples/piano_listen3/results.json`; all conditions machine-checked before publishing):

| method | your words recovered | your WER | rating after reveal | Whisper, all 12 | PER, all 12 |
|---|---|---|---|---|---|
| fit-cons1000-k48, 16 kHz | 23/47 (49%) | 55% | most, all, most, all | 96% | 8.1% |
| same notes at 44.1 kHz (fixed renderer) | 25/52 (48%) | 52% | most, most, most, all | 96% | 8.0% |
| **fit-cons2000-k48** (2,000 notes/s) | **43/67 (64%)** | **36%** | most x4 | 98% | 5.1% |

- **Bandwidth doesn't matter:** rendering the same notes up to 12 kHz instead of 7.2 kHz
  changed nothing for the listener (49% vs 48%).
- **Density does:** twice the notes, 64% of words heard unprompted, the best of all
  sessions, at ~1.6x the fit time (793 vs 494 s per clip here).
- Across sessions the listener is also learning the sound: the same consonant fit scored 40%
  in session 2 and 49% in session 3. Compare methods within a session only.

### Harmonic sieve: rejected

On voiced frames, only keys below 2 kHz within 35 cents of a whole multiple of the speaker's
F0 may strike (`PianoFitter(harmonic_sieve=True)`), so all partials lie on the voice's
harmonic series. On the semitone grid that leaves about 8 of 48 low keys per voiced frame,
and it costs the voiced consonants (4 clips, consonant fit, keys C3 and up):

| | words | PER | stops | fricatives | nasals | liquids | vowels | F0 within 1 st |
|---|---|---|---|---|---|---|---|---|
| consonant fit | 72/72 | 4.4% | 2% | 5% | 0% | 4% | 6% | 55.1% |
| + harmonic sieve | 68/72 | 12.6% | 7% | 11% | 11% | 28% | 11% | 56.6% |

A soft version (a penalty instead of a ban) is untested.

### Could a computer-actuated piano play it?

Two separate requirements: (1) the note list must respect a real action, (2) the result
must not depend on details of this synthesizer that a real instrument won't share.
`tools/playable_test.py` fits 4 clips (72 words, 270 phonemes) and renders every note list
twice: on the instrument the fit used (PianoSynth seed 1) and on one it never saw (seed 99:
same model, different partial phases, unison detuning and hammer noise). Seed 99 is a mild
stand-in for a real piano, which differs far more (timbre, inharmonicity, soundboard, room).
`action_report()` (in `speechpiano.piano`) measures re-strike gaps, re-strikes of a held key,
simultaneous strikes and velocities.

| fit (consonant views, keys C3+) | notes/s | fitted instrument: words / PER | unseen instrument: words / PER |
|---|---|---|---|
| final fit-cons2000-k48 (no limits) | ~1,900 | 72/72 / 5% | **5/72 / 73%** |
| phase-robust: fit across 3 instruments (seeds 1-3) | ~1,850 | 58/72 / 36% | **36/72 / 66%** |
| phase-robust: fit across 6 instruments (seeds 1-6) | ~1,860 | 52/72 / 52% | **42/72 / 64%** |
| incoherent: fit the expected power (sum of note powers) | ~1,870 | 30/72 / 53% | 2/72 / 84% |
| grand action: >= 65 ms re-strike, velocity >= 15 | ~780 (220 on one clip) | 25/72 / 76% | 0/72 / 86% |
| grand action + phase-robust | ~780 (110 on one clip) | 0/72 / 84% | 0/72 / 86% |
| full key release before re-strike (+30 ms), +/- velocity floor | 300-470 | 0-3/72 / 71-81% | 0/72 / 83-86% |

The final fit's action report: median same-key re-strike 10 ms, 92% of re-strikes under
65 ms, 95% while the key is still down, up to ~40 keys per 10 ms, velocities down to 1.

- **The final fit does not survive a change of instrument.** Same notes, different phases:
  from all 72 words to 5. Its intelligibility lives in waveform interference between
  thousands of overlapping notes, which only this synthesizer reproduces.
- **Fitting across several instruments helps most**, and more instruments help more: the
  unseen instrument gets 36/72 words with 3 training instruments and 42/72 with 6, while the
  gap to the fitted instrument shrinks from 22 to 10 words (at a cost on the fitted one). Fitting the phase-free expected power, the principled version of the same
  idea, did not transfer: each note's own power pattern (unison beating, hammer noise) still
  differs between instruments, and the fit was coarser.
- **Real-action limits remove what is left.** With a grand's repetition (>= 65 ms between
  strikes of a key; re-striking a ringing string is allowed, as double escapement does) and a
  velocity floor of 15, at most ~780 notes/s fit and recognition falls to 25/72 on the fitted
  instrument and 0/72 on the unseen one, with or without phase robustness. Requiring a full
  key release before every re-strike (an upright-like action) is worse still.
- Two implementation notes: the velocity floor first deleted soft candidates during pruning,
  which left ~100 notes/s (fixed: it now raises notes to the floor in the refit); the
  incoherent mode's floor had a square-root error that raised all notes to velocity ~35
  (fixed; the incoherent+action row is not reported for that reason).

**Verdict:** with this approach, a computer-actuated acoustic piano would not speak these
sentences intelligibly. The speaking-piano effect measured above is a property of exact
synthesis. A playable version would have to be fitted to recordings of the actual instrument
(each key at several velocities, in its room), under its real action limits, and still be
robust to what varies from strike to strike (string phase, timing jitter, velocity error);
the tools here (`release_gap`, `min_velocity`, `phase_seeds`, `incoherent`,
`schedule_for_action` for per-velocity actuator latency) are the starting point for that.

### The catch: this is a computer piano

Every note is a genuine piano tone, but the striking pattern is not humanly or mechanically
playable:

| | fit-w1000 | fit-env1000 | baseline r40 |
|---|---|---|---|
| same-key re-strike gap, median | 20 ms | 20 ms | 23 ms (grid) |
| re-strikes <= 20 ms apart | 56% | 56% | 0% |
| keys struck per 10 ms frame, median / max | 10 / 45 | 10 / 48 | 12 / 24 |

### Where it breaks: playability limits

`tools/sweep_piano_limits.py`: envelope loss, 2,000 notes/s budget (so the limits bind),
two clips (LJ002-0019, LJ006-0215; 30 words, 96 phonemes). Two limits: the minimum time
between two strikes of the same key, and the most keys struck in one 10 ms frame. Audio and
note lists: `samples/piano_fit/limits/`. Words = Whisper, PER = wav2vec2.

| re-strike interval \ frame cap | none | 16 | 12 | 10 | 8 |
|---|---|---|---|---|---|
| none (10 ms grid) | 29/30 words, PER 11% | 27/30, 48% | | | 0/30, 71% |
| 20 ms | 30/30, 12% | 29/30, 46% | | | 4/30, 79% |
| 30 ms | 29/30, 17% | 27/30, 41% | | | 6/30, 73% |
| 50 ms | 27/30, 31% | 28/30, 29% | 20/30, 62% | 9/30, 65% | 5/30, 79% |

- **The frame cap is what breaks Whisper**, gradually from 16 to 8 keys per 10 ms (28 -> 20
  -> 9 -> 5 of 30 words at 50 ms). Speech onsets are broadband and need a dozen or more keys
  at once.
- **The re-strike interval looked free to Whisper but not to the phoneme judge:** PER goes
  11% -> 12% -> 17% -> 31% from no limit to 50 ms. Whisper's language model filled in what
  the phonemes lost.
- Best playable-ish setting: 50 ms re-strike, <= 16 keys per 10 ms, ~910 notes/s, 28/30
  words but 29% PER. Beyond ten fingers, within reach of a computer-actuated piano.

### Pitch: the second thing the envelope loss drops

By ear, fit-w1000 sounds closer to a human speaker and fit-env1000 more robotic, as if on a
single pitch. `tools/pitch_piano.py` measures it with YIN on voiced frames of the original:

| 12 clips | rendering periodic | F0 within 1 semitone | contour correlation |
|---|---|---|---|
| original | 100% | 100% | 1.00 |
| fit-w1000 | 38% | 32% | 0.63 |
| fit-env1000 | 12% | 1.3% | 0.23 |
| baseline r40 | 19% | 6% | 0.26 |

The envelope views use bands too wide to resolve harmonics, so the fit has no reason to
reproduce the voice's pitch. Adding a `harmonics` view (64 ms window, 60-1000 Hz linear
bins, 60 dB range) fixes it without hurting recognition (2 clips, 1,000 notes/s, no limits):

| loss | words | PER | F0 within 1 st | contour corr |
|---|---|---|---|---|
| envelope | 29/30 | 11.3% | 0.2% | – |
| **envelope + harmonics** | **29/30** | **9.4%** | **58.6%** | **0.77** |
| envelope + Whisper view | 27/30 | 12.3% | 13.7% | 0.52 |
| Whisper view, 50 dB range | 26/30 | 13.2% | 40.0% | 0.52 |

### Treble softening (by ear: mixed)

fit-w1000 has audible high-note tinkling. `soften_treble(notes, db, start_key)` lowers strike
strength from start_key (0 dB) to C8 (-db); `tools/treble_piano.py` scores it on 12 clips:

| cut | from C6: WER / PER | from C4: WER / PER |
|---|---|---|
| 0 dB | 9.6% / 15.2% | |
| 6 dB | 10.6% / 17.2% | 11.1% / 18.4% |
| 12 dB | 11.5% / 19.6% | 11.5% / 24.2% |
| 20 dB | 12.5% / 28.8% | 15.9% / 35.8% |

Words barely suffer, phonemes do (the treble carries fricatives). The piano has far *less*
energy above 4 kHz than the voice (1.8% vs 10%), so the annoyance is from distinct pitched
treble pings, not excess energy. Listening results were mixed from clip to clip, so it stays
an option, off by default.

### Caveats

- Two recognizers now agree (Whisper words, wav2vec2 phonemes); there is still no
  listening test.
- The fit costs ~50-60 s of CPU per second of speech.
- The baseline rows below were rendered before the synthesizer coherence fix (2.); that
  fix changes phases only, and the baseline was unintelligible either way.

## Baseline

Run on 2026-10-15 with `python tools/eval_piano.py` (raw data:
`samples/piano_eval/results.json`, audio, note lists and MIDI per condition in
`samples/piano_eval/<condition>/`).

- **Speech**: the 12 held-out LJSpeech clips used by `eval_wer.py` (208 words, one US-English
  female speaker, never used for training anything here).
- **Recognizer**: Whisper medium.en (`faster-whisper`, CPU int8, beam 5, greedy temperature).
- **Piano**: `speechpiano.piano.PianoSynth` at 22.05 kHz.
- **Converter**: the baseline `VoiceToPiano` (`speechpiano/piano/voice.py`). It takes one
  slot per 1/rate s (rounded to whole 11.6 ms mel hops, so "r20" is 46.4 ms = 21.5 strikes/s and
  "r40" is 23.2 ms), fits each slot's mel spectrum with the 88 key spectra, strikes ≤ 24 keys.

### Results

`recovered` = share of transcript words found in order in the recognized text (longest
common subsequence). WER above 100% means Whisper invented text: on piano audio it often
outputs YouTube-style outros ("I'll see you next time.", "Thanks for watching!"), which
WER counts as insertions. `recovered` and CER are the more informative columns here.

| Condition | What it is | Notes/s | WER | CER | Recovered | Mel dist. |
|---|---|---|---|---|---|---|
| original | the recording | – | 0.5% | 0.1% | **99.5%** | 0.0 dB |
| **piano-r10** | piano, 10.8 strikes/s | 178 | 99.5% | 89.2% | **1.0%** | 10.0 dB |
| **piano-r20** | piano, 21.5 strikes/s | 330 | 100.0% | 89.3% | **0.0%** | 10.3 dB |
| **piano-r40** | piano, 43 strikes/s | 535 | 102.4% | 85.2% | **6.7%** | 10.3 dB |
| piano-r20-flat | r20, no band weighting | 278 | 99.5% | 93.8% | 1.0% | 8.4 dB |
| piano-r20-kl | r20, KL-divergence fit | 302 | 99.5% | 89.6% | 0.5% | 8.7 dB |
| piano-r20-is | r20, Itakura-Saito fit | 329 | 100.0% | 90.5% | 0.0% | 8.9 dB |
| voc-slot-r10 | control: speech mel averaged per 93 ms slot → HiFi-GAN | – | 104.3% | 78.5% | 48.6% | 4.2 dB |
| voc-slot-r20 | control: same, 46 ms slots | – | 1.9% | 0.9% | 98.1% | 2.5 dB |
| voc-slot-r40 | control: same, 23 ms slots | – | 0.5% | 0.1% | 99.5% | 1.6 dB |
| voc-fit-r10 | control: fitted key-spectrum mix → HiFi-GAN | – | 100.0% | 97.8% | 0.0% | 9.5 dB |
| voc-fit-r20 | control: same, r20 | – | 76.0% | 50.4% | 32.7% | 9.3 dB |
| voc-fit-r40 | control: same, r40 | – | 22.6% | 11.8% | **78.8%** | 9.5 dB |
| voc-fit-r20-flat | control: fit without band weighting | – | 64.4% | 42.3% | 43.8% | 6.9 dB |
| voc-fit-r20-kl | control: KL fit | – | 53.8% | 32.8% | 52.9% | 7.0 dB |
| voc-fit-r20-is | control: IS fit | – | 99.0% | 52.1% | 43.8% | 7.9 dB |

WER against Whisper's transcript of the original (`WER-asr` in `results.json`) is within
0.5 points of WER against the reference text for every condition, because Whisper
transcribes the originals almost perfectly.

### What the numbers say

**1. The baseline piano is not intelligible to Whisper.** Every rendered piano condition
recovers 0–7% of the words. The best is 43 strikes/s, where real fragments come through
(LJ002-0019 "seldom … let a session go by" → "You seldom have attention…", LJ003-0295
"1815" → "18.15", "specimen", "controlling"). At 10–21 strikes/s Whisper treats the input
as music and outputs nothing or an outro.

**2. The losses can be separated, and the vocoder controls do that:**

| Stage | Words recovered (r20 / r40) | Lost here |
|---|---|---|
| Original | 99.5% | – |
| Time grid only (voc-slot) | 98.1% / 99.5% | ~nothing at ≤ 46 ms; **half the words at 93 ms** |
| + 88-key spectral fit (voc-fit) | 33–53% / 79% | the fixed-pitch, fixed-timbre spectral approximation |
| + piano acoustics (piano) | 0–1% / 7% | **attacks, ringing, dampers, the "sound of a piano"** |

- The strike rate sets a hard floor: at 10 strikes/s even a perfect spectrum loses half
  the words. Somewhere around 20+ strikes/s the grid stops mattering.
- A faster grid also makes the 88-key fit much better (33% → 79% recovered from r20 to r40):
  with shorter slots each fit tracks formant movement more closely.
- The choice of fitting loss matters at r20: KL (53%) > flat least squares (44%) ≈
  IS (44%, plus heavy hallucination on two clips) > band-weighted least squares (33%).
  The 2-clip pre-test suggested IS was best; that didn't hold up on 12 clips.
- **The largest loss is the last step.** The same notes that, as an idealized spectrum,
  let Whisper recover 79% of the words recover 7% once a piano actually plays them. The
  baseline fit assumes every note sounds for exactly one slot with its slot-average
  spectrum. In reality the note has a sharp attack, rings into the next slots (the top
  20 keys have no dampers and ring for up to 1.5 s), and every key re-strikes at the slot
  rate, which adds a strong periodic buzz at 21 or 43 Hz.

**3. Spectral distance doesn't predict intelligibility.** The mel distance is ~8–10 dB for
every piano and fit condition, and the lowest piano distance (flat, 8.4 dB) is not the
most intelligible. A spectral loss alone is the wrong objective to optimize; an
envelope / recognizer term is needed (see method §1, §4).

### Caveats (baseline)

- 12 clips, one speaker, one recognizer. Differences of a few words between conditions
  (e.g. 0% vs 1%) are noise.
- Whisper is trained to ignore music and to be fluent, so it is a harsh judge of a piano.
  A human listener who knows the sentence (the classic "speaking piano" setting) will hear
  much more than these numbers suggest; a listening test would be a separate measurement.
- The synthesizer is a physically motivated additive model, not a sampled concert grand.
  The `.mid` files in `samples/piano_eval/` can be played on a sampled piano for a check.

### Implications for the method (docs/piano_method.md)

1. Model note time evolution (convolutive templates with ringing and damping), because
   that is where most of the intelligibility is lost — not in key choice per se.
2. Strike at ≥ 20/s, but control re-strike periodicity (staggered onsets, per-key
   refractory periods) instead of a fixed grid so the grid itself isn't heard as a buzz.
3. Use a ratio-sensitive spectral loss (KL) plus envelope and recognizer terms; plain
   spectral distance is not a proxy for intelligibility.
4. Be careful with the undamped top keys: they're the only source of 4–8 kHz energy but
   accumulate ringing.
