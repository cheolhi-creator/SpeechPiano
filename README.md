# SpeechPiano

A text-to-speech library with two backends that share one front end (text
normalization, pronunciation, rule-based prosody):

- **Formant backend** (`speechpiano.TTS`): written entirely from scratch. A Klatt-style
  formant synthesizer makes the waveform from a glottal pulse train and digital
  resonators. Needs only numpy and no data. It is intelligible but robotic, like
  DECtalk-era synthesizers.
- **Neural backend** (`speechpiano.neural.NeuralTTS`): a FastSpeech2-style acoustic
  model trained here on LJSpeech, plus a pretrained HiFi-GAN vocoder. It sounds far
  more natural, and durations and pitch are still explicit, editable inputs.

## Formant backend

```python
from speechpiano import TTS

tts = TTS(pitch=110, rate=1.0)          # sample_rate=16000 by default
tts.save("Hello world. How are you?", "hello.wav")
audio = tts.synthesize("It costs $12.50.")   # float32 numpy array
tts.say("Testing, one two three.")           # play (winsound on Windows)
print(tts.phonemize("Speech synthesis"))     # S P IY1 CH / S IH1 N TH AH0 S IH0 S
tts.synthesize_phonemes("HH AH0 L OW1 / W ER1 L D .")  # raw ARPAbet
tts.lexicon.add("gif", "JH IH1 F")          # custom pronunciations
TTS(cmudict=None)                            # dictionary-free (default loads data/cmudict/cmudict.dict if present)
```

```
python -m speechpiano "Hello world." -o hello.wav --pitch 120 --rate 1.1 --phonemes
python -m speechpiano "Hello world." --play
```

| Stage | Module | What it does |
|---|---|---|
| Normalization | `normalize.py` | numbers, years, currency, %, ordinals, abbreviations, acronyms, phrase splitting |
| G2P | `lexicon.py`, `g2p.py` | ~250-word exception lexicon + ~355 context-sensitive letter-to-sound rules (NRL style), -s/-ed/-ing/-ies forms of lexicon words, table-driven stress (stress-neutral suffixes stripped, penult/antepenult/final suffix classes, unstressed prefixes; right for ~85% of CMUdict polysyllables given correct phones) with unstressed-vowel reduction; "the" becomes DH IY before a vowel. Order: built-in lexicon → CMUdict (loaded by default when present) → `g2p_neural.py` → rules. `g2p_neural.py`: a 5.6M-parameter transformer trained on CMUdict (`tools/g2p/train_g2p.py`), run in batched numpy; on 2,429 unseen CMUdict words it gets 66.9% fully right (71.0% ignoring stress, 7.85% PER) vs 31.3% / 38.5% / 18.0% for the rules (36k training steps; 95% on its training words). It's used only when `data/g2p/g2p_transformer.npz` exists |
| Prosody | `prosody.py` | Klatt-style durations (stress, clusters, phrase-final lengthening, vowel lengthening before voiced consonants, aspiration), F0 baseline declination, pitch accents, terminal fall/rise |
| Synthesis | `synth.py` | Rosenberg glottal source, jitter/vibrato, aspiration, cascade F1–F5 + nasal pole/zero, parallel frication branch, place-dependent stop bursts and loci (velar locus follows the vowel), unreleased stops in clusters, smoothed parameter tracks for coarticulation |
| Output | `wav.py` | 16-bit PCM WAV writer, playback |

Dependencies: `numpy`. `scipy` is optional; it only speeds up filtering and the
output is identical without it.

## Neural backend

```python
from speechpiano.neural import NeuralTTS

tts = NeuralTTS()                                   # 22.05 kHz, GPU if available
tts.save("Hello world.", "hello.wav")               # learned durations and pitch
tts.save("La la la.", "high.wav", pitch_shift=12)  # clean far above her range (default vocoder)
NeuralTTS(vocoder="hifigan")                        # the original vocoder; pitch capped near 360 Hz
NeuralTTS(checkpoint="bert")                        # BERT intonation with the older duration predictor
NeuralTTS(checkpoint="base")                        # the acoustic model before pitch fine-tuning
tts.plan("Hi.", cap_durations=False)                # learned lengths are capped at the speaker's
                                                    # 95th percentile by default (stops stretched next to
                                                    # pauses came out as hiss), and same-place stops
                                                    # across words ("old duck") share one closure;
                                                    # this turns both off
NeuralTTS(pitch_ceiling=None)                       # the planned contour is softly capped at 270 Hz
                                                    # by default (vowels near the top of her range picked
                                                    # up hiss); pitch_shift / pitch_range still apply on top
tts.save("Hello world.", "rules.wav", durations="rules", pitch="rules")  # SpeechPiano's rules
tts.save("Hello world.", "high.wav", pitch_shift=4, pitch_range=1.5, speed=0.9)

plan = tts.plan("Hello world.")       # editable: tokens, frames per token, Hz per frame
i = plan.index("OW1")
plan.set_frames(i, plan.frames[i] + 15)   # hold "o" ~170 ms longer
plan.f0_hz[-40:] *= 1.3                    # raise the ending
audio = tts.render(plan)
```

```
python -m speechpiano "Hello world." --neural -o hello.wav --durations rules --intonation learned --pitch-shift 2
```

| Part | Module | Notes |
|---|---|---|
| Tokens | `neural/symbols.py` | Same normalizer and G2P as the formant backend (built-in lexicon → CMUdict → rules); ARPAbet with stress, punctuation tokens for phrase pauses, an optional `sp` token between words for unmarked pauses |
| Features | `neural/audio.py` | Mel spectrogram matching the vocoder exactly; YIN pitch tracker written from scratch |
| Aligner | `neural/aligner.py` | Unsupervised alignment (RAD-TTS style: soft attention, forward-sum/CTC loss, beta-binomial prior, monotonic alignment search). No external forced aligner needed |
| Acoustic model | `neural/model.py` | FastSpeech2-style, 28M parameters: 4+4 FFT blocks, duration and pitch predictors, frame-level pitch conditioning, postnet. Default `"bertdur"`: `"pitchft"` plus duration and pitch predictors that read DistilBERT word features (Apache-2.0; `tools/neural/train_prosody_bert.py`). Held-out correlation with real token pitch 0.467 vs 0.396 and with real durations 0.645 vs 0.602; the pitch movement is stretched ×1.8 and the learned lengths ×1.07, so the tempo matches the speaker's on held-out clips (both stored in the checkpoint). `"pitchft"`: fine-tuned 25k steps on formant-preserving pitch-shifted copies (`tools/neural/make_shifted.py`, WORLD via pyworld, +3/+6/+9/+12 semitones), which teach only the decoder. At +12 semitones phoneme error drops from 8–10% to 5–8%; normal pitch is unchanged within noise. `"base"` is the original 100k-step model |
| Vocoder | `neural/vocoder.py`, `neural/nsf_vocoder.py` | Default `"nsf_env"`: NSF-HiFi-GAN trained here that rebuilds harmonics from the plan's F0 and reads only the mel's spectral envelope, so it stays clean at any pitch (on real recordings WER 0.5%, PER 4.0%). `"hifigan"`: HiFi-GAN V1 written here, loading the pretrained speechbrain LJSpeech weights (Apache-2.0); pitch is softly capped near 360 Hz, above which it hisses |

### Training it yourself

Data is not included. `data/` holds LJSpeech-1.1 (public domain), CMUdict (BSD), and
the HiFi-GAN weights (speechbrain/tts-hifigan-ljspeech on Hugging Face, Apache-2.0).

```
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python tools/neural/preprocess.py          # ~4 min: mel, F0, tokens
python tools/neural/train_aligner.py --steps 30000   # ~10 min + extraction
python tools/neural/check_alignment.py     # duration sanity stats
python tools/neural/train_acoustic.py --steps 100000 # ~16 h on a GTX 1080; resumable
```

Training writes checkpoints to `data/checkpoints/`, and every 5,000 steps it renders a
sample sentence to `samples/neural/`. Keep `cudnn.benchmark` off: batch shapes vary,
and re-tuning for every shape made training 9× slower.

## Piano

A from-scratch piano tone generator (`speechpiano.piano`) and a speaking-piano
experiment: convert a voice recording into piano notes and check what a speech
recognizer still understands.

Input format: a note list, one note per line, times in seconds:

```
# start  duration  note  velocity(1-127)
0.00     0.45      C4    80
0.00     0.95      C3    60        # chords: just overlap notes
0.50     0.45      64    75        # MIDI numbers work too
```

```
python -m speechpiano.piano samples/piano/demo.notes -o demo.wav --midi demo.mid
python tools/voice_to_piano.py speech.wav -o speech_piano.wav     # ~1 min CPU per s of speech
python tools/eval_piano.py --variants fit-env1000,piano-r40   # convert, transcribe, score
```

```python
from speechpiano.piano import PianoSynth, Note, read_notes
audio = PianoSynth(44100).render(read_notes("song.notes"))   # float32, peak 0.9
```

| Part | Module | Notes |
|---|---|---|
| Note lists | `piano/score.py` | parse/write note lists, note names, Standard MIDI File export |
| Synthesizer | `piano/synth.py` | additive stiff-string model: inharmonic partials, 1-3 detuned strings per key, hammer position comb, velocity-dependent brightness, two-stage decay, hammer noise, dampers (none above E6); per-key velocity layers cached |
| Time-aware fit | `piano/fit.py` | fits whole note waveforms (attack, ringing, damper) summed exactly, to band envelopes or Whisper's log-mel view; prunes to a note budget; exact refit at each note's own velocity timbre |
| Baseline converter | `piano/voice.py` | per 46 ms slot, fits the speech's mel spectrum (the vocoder's analysis) with 88 key spectra by least squares or β-divergence, strikes the strongest 24 keys |
| Evaluation | `tools/eval_piano.py` | Whisper WER/CER vs transcript and vs Whisper-on-original, words recovered, mel distance, HiFi-GAN controls |

Results (12 held-out LJSpeech clips; Whisper medium.en words, wav2vec2 phonemes): the
time-aware fit with the envelope + harmonics loss at ~960 notes/s gets **4.8% WER and 10.6%
phoneme error, and keeps the speaker's intonation** (pitch within a semitone on 60% of voiced
frames), against 102% WER / 90% PER for the best frame-wise baseline and 0.5% / 4.3% for the
original recordings. It is a computer piano: keys re-strike within 20 ms and dozens strike at
once. Under a 50 ms re-strike limit and at most 16 keys per 10 ms it keeps 15% WER but phoneme
error rises to 43%. A blind listening test (one listener, fresh sentences) puts human
intelligibility far lower: about 40% of words heard unprompted for the harmonics fits (15%
for the Whisper-view fit), against ~97% for Whisper on the same audio; once the sentence is
known, most of it can be followed. Consonant layers in the fit (spectral shape, closures, onsets; the
default in `tools/voice_to_piano.py`) doubled what the listener heard in a second session
(20% -> 40% of words on the same set of new sentences). In a third session, 2,000 notes/s raised it to 64% (1,000:
49%), while rendering at 44.1 kHz instead of 16 kHz made no difference. With that final setting (consonant fit, keys C3
and up, 2,000 notes/s) the 12 evaluation sentences reach 0.5% WER, the same as the original
recordings, and 4.9% phoneme error (recordings 4.3%). It is not playable as is by a computer-actuated acoustic
piano: it needs same-key re-strikes every ~10 ms, and its intelligibility depends on this
synthesizer's exact phases (the same notes on an instrument with different phases keep 5 of
72 words). Fitting across several synthetic instruments (`PianoFitter(phase_seeds=...)`)
recovers 42/72 on an unseen one; realistic action limits (`min_interval`, `release_gap`,
`min_velocity`) remove most of what is left. See "Could a computer-actuated piano play it?"
in docs/piano_eval.md.

Method: [docs/piano_method.md](docs/piano_method.md); results:
[docs/piano_eval.md](docs/piano_eval.md).

## Testing

```
python -m unittest discover -s tests
python tools/eval_wer.py --backend real --sets lj        # human ceiling
python tools/eval_wer.py --backend formant
python tools/eval_wer.py --backend neural [--durations rules --pitch rules] [--checkpoint PATH]
```

`eval_wer.py` synthesizes three sentence sets, transcribes them with Whisper
(`faster-whisper`, medium.en, CPU int8; the model goes in `data/whisper/`), and
reports word error rate:

- **normal**: everyday sentences
- **sus**: semantically unpredictable sentences (grammatical nonsense like "The green
  table sang under the happy rain"). Whisper can't guess these from context, so this
  set best exposes unclear sounds.
- **lj**: 12 held-out LJSpeech sentences the neural model never trained on. With
  `--backend real`, these are the original recordings: the human ceiling.

Word error rate (Whisper):

| Backend | normal | sus | lj |
|---|---|---|---|
| Real recordings (ceiling) | — | — | 0.5% |
| Real recordings through HiFi-GAN (`tools/eval_ceiling.py`) | — | — | 0.5% |
| Neural (final, step 100k; learned prosody) | 3.2% | 0.0% | 1.9% |
| Formant (CMUdict + neural G2P, default) | 0.0% | 5.5% | 3.4% |
| Formant, rules only (no dictionary or G2P model) | 0.0% | 6.6% | 2.9% |
| Formant, before the letter-to-sound work | 1.6% | 13.2% | 2.9% |
| Formant, before the consonant/transition work | 4.8% | 22.0% | 5.3% |

Each set has 12 sentences, so one wrong word moves a set's WER by roughly 1.5-3 points.
Every checkpoint from step 10k to 100k scored within that noise
(`data/checkpoints/wer_by_step.tsv`, `per_by_step.tsv`): intelligibility peaks early, and
the rest of training goes into sound quality. Learned prosody on held-out sentences: pitch
correlates 0.40 with the real speaker's (covering ~80% of her pitch range) and durations
0.60. That's partial, typical for FastSpeech2-style predictors, and flat across checkpoints.

Phoneme error rate (`tools/phoneme_eval.py`: wav2vec2 phoneme recognizer,
facebook/wav2vec2-lv-60-espeak-cv-ft, Apache-2.0; no language model, raw-waveform input).
It catches mispronunciations that Whisper repairs from context. Flaps count as T/D,
and unstressed vowels heard as a schwa don't count as errors:

| Backend | normal | sus | lj |
|---|---|---|---|
| Real recordings (ceiling) | — | — | 4.3% |
| Real recordings through HiFi-GAN | — | — | 4.3% |
| Neural (final, step 100k) | 5.1% | 3.9% | 5.3% |
| Formant (CMUdict + neural G2P, default) | 23.9% | 17.7% | 7.1% |
| Formant, rules only | 25.9% | 19.2% | 12.1% |

```
python tools/phoneme_eval.py samples/wer/<folder> [...]   # rescore eval_wer.py output
```
Set `PYTHONIOENCODING=utf-8` on consoles that can't print IPA. The model goes in
`data/wav2vec2/lv60-espeak/` and runs on the CPU.

The vocoded row shows the vocoder alone costs no measurable intelligibility, so neural
backend errors above 0.5% come from the acoustic model.

During acoustic training, `python tools/neural/watch_checkpoints.py` scores every saved
checkpoint on the CPU (so training isn't slowed) and appends to
`data/checkpoints/wer_by_step.tsv` (word error rate) and `per_by_step.tsv` (phoneme error rate).

(`tools/asr_check.ps1` is the older check using the Windows recognizer. It's much
weaker: it garbles even real recordings.)

## Known limitations

- Formant backend: English only, one male voice. With the built-in rules its sus WER
  (6.6%) is now as good as with CMUdict loaded (about 8%), but on new nonsense sentences
  about 18% of words are still misheard, many from rule errors (vowels in words like
  "study", "onion", "sugar", and stress in about 15% of longer words). Weakest sounds: nasals (NG), /v/, and the back vowels
  UH and AO.
- Neural backend: one voice (the LJSpeech speaker, US-English female). Rule-based
  prosody targets that speaker's pitch range automatically.
- The pretrained HiFi-GAN turns hissy at pitches far above the speaker's range
  (400+ Hz), because it learned pitch only from examples. `NeuralTTS` softly compresses
  pitch into 140–320 Hz when it is used (`pitch_guard=None` turns that off). The default
  NSF vocoder takes pitch explicitly and has no such limit.
- The acoustic model itself smears frication into vowels near the top of the speaker's
  range (~320 Hz, her 95th percentile), heard as haze on the "o" of "The old river". The
  planned contour is softly capped at 270 Hz (`pitch_ceiling`), which clears it and keeps
  about 85% of the pitch movement. Fine-tuning the vocoder on the acoustic model's own
  spectrograms did not help.
- Letter-to-sound rules are approximate. Load CMUdict for much better pronunciation.
