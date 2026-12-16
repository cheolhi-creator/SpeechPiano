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

Both backends also speak Korean (see [Korean](#korean)).

> **Note:** datasets and trained weights are not included in this repository. The formant
> backend (`TTS`) works on a fresh clone; `NeuralTTS()` needs acoustic and vocoder weights
> under `data/` and raises `FileNotFoundError` without them.

This repository is shared for review only: see [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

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
male = NeuralTTS(voice="male")                      # the male voice (see "Male voice" below)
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
                                                    # commas, semicolons and colons are rendered as a plain
                                                    # pause (the plan still uses them for timing and pitch):
                                                    # after a comma the decoder swallowed the g of "ugly"
                                                    # ("small, ugly") and blurred "upper"/"odd"; and the
                                                    # first stop inside a vowel-initial word after a pause
                                                    # gets x1.6 its length, up to 16 frames (chosen by ear)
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

### Male voice

`NeuralTTS(voice="male")` (CLI: `--neural --voice male`) speaks with the voice of John Van
Stan, reader 9017 of NVIDIA's Hi-Fi TTS dataset (OpenSLR 109, CC BY 4.0: Bakhturina et al.,
"Hi-Fi Multi-Speaker English TTS Dataset", 2021; LibriVox recordings). It uses 53 h of his
clean subset, built with the same recipe and tools as the female voice (`SP_VOICE=hifi9017`):

- **Data:** `tools/neural/hifitts_to_lj.py` converts his FLACs into the LJSpeech layout at
  22.05 kHz. `tools/neural/refine_f0.py` re-estimates pitch, since YIN slipped an octave on
  2–4% of his frames: it keeps YIN's voicing and takes the values from WORLD Harvest.
- **Acoustic model:** 60k steps, started from the LJSpeech model with his own pitch statistics
  (`train_acoustic.py --voice-stats`).
- **Intonation:** BERT-fed, stretched ×2.08. Tempo correction ×1.10, his own duration caps,
  and a 230 Hz pitch ceiling. Loudness smoothing 0.3 (`NeuralTTS(loudness_smoothing=...)`) pulls
  each syllable's level part of the way toward its neighbours'. Without it, his biggest
  syllable-to-syllable jumps were 3 dB larger than in his own recordings (90th percentile 14.8
  vs 12.1 dB); with it they're 11.3 dB.
- **Decoder:** fine-tuned 15k more steps with an adversarial loss (`train_acoustic.py --decoder-only
  --adversarial 0.1`). A mel-patch discriminator pushes the decoder toward real spectrogram texture:
  L1 training had averaged fricative noise and fine detail into a blur, which sounded buzzy and
  hoarse (frame-to-frame flicker 0.73 → 0.86 of his recordings; preferred by ear).
- **Vocoder:** the envelope NSF vocoder, fine-tuned 30k steps on his audio.
- **Tried and dropped:** a pitch fine-tune, which was worse at +12 semitones (he reaches 270 Hz
  there, inside his own range), and a BERT-fed duration predictor (correlation 0.54 vs 0.57).

| Male voice | Normal | SUS | LJ held-out |
|---|---|---|---|
| WER | 0.0% | 0.0% | 2.9% |
| PER | 1.5% | 3.3% | 4.4% |

At +12 semitones: WER 1.6/2.2%, PER 7.1/4.5%. His real held-out recordings score PER 3.5%.

### Your own voice

`tools/record/` is a local recording studio for building a voice from your own speech:

```
python tools/record/prompts.py --voice myvoice   # 1,100 sentences (~88 min), chosen for sound coverage
python tools/record/server.py --voice myvoice    # http://127.0.0.1:8765 in Chrome/Edge
python tools/record/export.py --voice myvoice    # confirmed / matching takes -> training layout
```

- **Record tab:** shows each sentence. Space starts and stops a take, the page moves on by
  itself, and each take gets level and quality checks.
- **Review tab:** lists every take. Whisper (CPU, in the background) transcribes it, and words
  that differ from the script show in red. Each row has play/pause/stop and re-record, and
  "confirmed" / "re-record" marks that you can change at any time.
- **Batch mode:** records all the sentences marked for re-recording.

The exported voice then trains with the male-voice recipe (`SP_VOICE=myvoice`).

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

## Korean

Both backends also speak Korean (Seoul standard), with a front end written here and a
neural voice trained on KSS. Korean speech recognition is used only for evaluation.

```python
from speechpiano import TTS
from speechpiano.neural import NeuralTTS

TTS(lang="ko").save("같이 밥 먹을 사람 있어요?", "ko_formant.wav")   # male formant voice, 16 kHz
tts = NeuralTTS(checkpoint="ko")      # female (KSS), 22.05 kHz; durations from step 5k (below)
tts.save("국물이 끓으면 불을 줄이세요.", "ko_neural.wav")
print(TTS(lang="ko").phonemize("국물이 맛있어요"))   # k u ng m u r i / m a s i ss eo j o
```

`NeuralTTS` reads the language from the checkpoint. Rule-based durations and pitch are
English-only. The command line (`python -m speechpiano`) has no Korean option yet.

| Part | Module | What it does |
|---|---|---|
| Normalization | `ko/normalize.py` | Sino-Korean numbers by default, native numbers before counters (세 개, 스무 살, 첫 번째), 6월/10월 as 유월/시월, phone numbers digit by digit, Latin letters by their Korean names (TV → 티브이) |
| G2P | `ko/hangul.py`, `ko/g2p.py` | Hangul decomposed by Unicode arithmetic; the standard pronunciation rules (표준 발음법) without a morphological analyzer: liaison (값이 → 갑씨), ㅎ deletion and aspiration (좋고 → 조코), palatalization (같이 → 가치), cluster simplification, final neutralization, post-obstruent tensing (학교 → 학꾜), nasalization (국물 → 궁물, 종로 → 종노), lateralization (신라 → 실라), ㅢ/ㅖ reductions and the particle 의 → 에. Connected-speech changes across words within a phrase (밥 먹어 → 밤 머거, 할 수 → 할 쑤). Cases that need morphology use heuristics (Sino-Korean ㄹ+ㄷ/ㅅ/ㅈ tensing) and a small exception lexicon (문법 → 문뻡, 맛있다 → 마싣따) |
| Phones | `ko/phones.py`, `ko/symbols.py` | 33 pronounced phones: lax/tense/aspirated stops and affricates (k kk kh ...), unreleased finals (k_ t_ p_), flap r vs lateral l, glides j w ɰ, vowels i e a ʌ o u ɯ (ㅐ/ㅔ merged). No stress |
| Formant voice | `ko/formant.py` | Korean vowel targets (male, after Yang 1996); three-way stops by aspiration length (lax ~45 ms, aspirated ~85 ms, tense none), lax stops voiced inside words, short Korean affricate frication, clear ㄹ and a tapped ㄹ, final ㅇ with a vowel-dependent velar pinch; accentual-phrase intonation (L H ... L H, or H H ... L H after a tense/aspirated consonant, ㅅ or ㅎ), statement fall and question rise |
| Neural voice | `neural/` (unchanged) | The English architecture, aligner and recipe with the Korean symbol table; the vocoder is still the LJSpeech-trained NSF one |

### Training the Korean voice

Data is not included. KSS (Korean Single Speaker, Kyubyong Park, CC BY-NC-SA 4.0:
non-commercial; a model trained on it inherits that) came from the Hugging Face mirror
`Bingsu/KSS_Dataset` (Parquet). The mirror has no file names, so clips are numbered in
transcript order. Zeroth-Korean (OpenSLR 40, CC BY 4.0) trains the phone recognizer.

```
python tools/neural/kss_from_parquet.py data/kss/parquet --out data/kss   # -> wavs + transcript.v.1.4.txt
python tools/neural/preprocess_ko.py                       # mel, F0, tokens -> data/ko/features
SP_LANG=ko python tools/neural/train_aligner.py --steps 30000   # ~10 min + extraction
SP_LANG=ko python tools/neural/duration_caps.py
SP_LANG=ko python tools/neural/train_acoustic.py --steps 100000 # ~14.5 h on a GTX 1080
python tools/neural/combine_duration_model.py data/ko/checkpoints/acoustic_latest.pt     data/ko/checkpoints/acoustic_005000.pt data/ko/checkpoints/acoustic_default.pt   # the "ko" default
```

`SP_LANG=ko` points the training scripts at the Korean symbols, `data/ko/features` and
`data/ko/checkpoints` (`tools/neural/lang.py`). KSS clips carry ~0.6 s of silence before
and ~0.5 s after the speech; `preprocess_ko.py` trims it to ~46 ms. Untrimmed, the
aligner squeezed 12% of tokens to one frame (path attention 0.36); trimmed, it matches
the English aligner (0.65, 1.2% one-frame tokens).

### Korean evaluation

```
python tools/eval_ko.py --backend real --sets kss          # human ceiling
python tools/eval_ko.py --backend formant
python tools/eval_ko.py --backend neural --checkpoint ko
python tools/ko_phoneme_eval.py samples/ko/<folder> [...]  # phone error rate
python tools/asr_ko/train_phone_ctc.py --steps 15000       # once: the Korean phone recognizer, ~10 h
```

`eval_ko.py` transcribes with Whisper large-v3 (`faster-whisper`, CPU int8, `language="ko"`,
VAD filter on: without it Whisper filled trailing silence with a stock subtitle line).
Scores are character error rates over Hangul syllables with spaces ignored, since Korean
word spacing is inconsistent; reference and transcript go through the same normalizer.
Sets have 24 sentences each (`tools/ko_sentences.py`): **normal**, **sus** (grammatical
nonsense), **rules** (dense in liaison, nasalization, tensing, palatalization...), and
**kss** (24 held-out KSS clips).

Character error rate (Whisper large-v3):

| Backend | normal | sus | rules | kss |
|---|---|---|---|---|
| Real recordings (ceiling) | — | — | — | 2.3% |
| Neural (`"ko"`: step 100k, durations from step 5k) | 1.8% | 4.3% | 3.3% | 3.8% |
| Neural (step 100k, its own durations) | 1.0% | 3.1% | 2.2% | 4.1% |
| Formant | 1.0% | 10.5% | 2.6% | — |

The real recordings' errors are near-homophones (짚고 → 짓고, 수줍음 → 소질붐). Neural
checkpoints improved through training (`data/ko/checkpoints/cer_by_step.tsv`: sus 6.8% at
10k, 2.8–4.3% from 40k on).

Phone error rate. The recognizer is wav2vec2 XLS-R 300M (Apache-2.0) fine-tuned here
with CTC on Zeroth-Korean (51.7 h, held-out speakers: 9.5% PER), with targets from this
G2P, so it scores the tense series that the English espeak model lacks (that model gives
41% PER even on real KSS):

| Backend | normal | sus | rules | kss |
|---|---|---|---|---|
| Real recordings (ceiling) | — | — | — | 11.8% |
| Neural (`"ko"`: step 100k, durations from step 5k) | 18.8% | 10.8% | 16.1% | 16.1% |
| Neural (step 100k, its own durations) | 18.1% | 10.9% | 14.1% | 13.5% |
| Formant | 18.6% | 20.7% | 24.4% | — |

Part of every row is the reference being stricter than natural speech: the G2P keeps
ㅎ between sonorants and the w of 와/워, which Seoul speakers often drop (real KSS misses
`h` 50% of the time, and the neural voice drops `w` 68%). The formant voice's
weakest sounds are the unreleased finals: `k_ t_ p_` are missed 75–100% of the time
(vowel-to-closure transitions were tried and didn't help), and tense ㅉ (80%).

Prosody: on the 64 held-out KSS clips, predicted pitch correlates 0.84 with the real
speaker's (range ratio 0.98) and durations 0.62. Korean intonation is mostly predictable
from the phones (the English voice reaches 0.40). Accordingly, KLUE-BERT word features
(`tools/neural/bert_preprocess_ko.py`, `train_prosody_bert.py`) add nothing measurable:
0.844 / 0.619 against 0.843 / 0.622 for the same training with the features zeroed. The
plain model stays the default.

Durations: the duration predictor overfits long before the decoder stops improving.
Held-out duration loss is lowest near step 2k (0.135) and rises to 0.155 by step 100k
(training loss 0.017), while held-out mel loss keeps improving to ~20k. The 100k model's
durations slide frames between neighbouring tokens on new text, and a native listener
heard dropped and doubled consonants: 어제부터 as "어에부터" (ㅈ 14 frames in the
recording, 1 predicted, the next vowel 5 → 12), 애쓰는 것 as "애쓰느는 것". The `"ko"`
checkpoint therefore keeps the 100k model for sound and pitch and takes durations from
the 5k checkpoint, which the listener judged right, although the recognizers score it
slightly worse (CER and PER tables above; they don't penalize the dropped and doubled
consonants a listener hears). A checkpoint can carry a
`duration_model`, which `NeuralTTS` uses for durations only. Tried and not adopted: a
3-frame consonant minimum (still too short), retraining only the predictor on the frozen
encoder (`tools/neural/train_duration.py`; it overfits the encoder's outputs), and a
standalone duration model trained from scratch (`train_duration.py --full`; best
held-out loss 0.127 and no squeezed consonants, plus `--closure-to-next` /
`--closure-to-stop` target clean-ups for closures the aligner splits inconsistently; with
those, 같았다 lost its ㅌ). The step-5k durations still sound slightly hurried in places
(어제, 것 같).

Speaking piano (`tools/eval_piano_ko.py`, 12 held-out KSS clips): Whisper still
understands the time-aware fit at ~2,000 notes/s almost perfectly (CER 2.6%, 0.7% without
one 0.5 s clip every version loses), but phone error doubles (11.0% → 23.5%), and at ~1,000
and ~700 notes/s it is 33% and 39%. A native listener does much better than the phone
recognizer suggests: in a blind test (4 clips per method, `samples/piano_ko/listening_ko1_*.json`)
they heard 140 of 153 syllables (92%): all of them at ~2,000 and ~700 notes/s, 78% at
~1,000. One listener and 4 clips per method is a small sample.

## Singing

Singing uses DiffSinger voicebanks through OpenUtau, not the speech voices: the KSS voice
sang in tune but sounded unrealistic (no sung phonation in a speech corpus; see
`docs/vowel_stretch.md`). `tools/nwc_to_ustx.py` writes one staff of a NoteWorthy score as
an OpenUtau project and, with `--wav`, sings it through OpenUtau's own engine on the CPU
(`tools/openutau_export`, a small .NET 10 program that loads `OpenUtau.Core.dll`):

```bash
python tools/nwc_to_ustx.py song.nwc --staff B --bars 1-87 --singer HwangMok_DS --relyric "오케 스트 라=오 케 라[s tt r a]" -o samples/diffsinger/bass.ustx --wav samples/diffsinger/bass.wav --piano RH,LH
```

The pitch is tuned (조교) by default, in two steps:

1. The voicebank's own pitch model draws the curve (OpenUtau's "Load rendered pitch"):
   scoops, overshoot and vibrato learned from singing. Flat notes sound mechanical.
2. `tools/tune_ustx.py` corrects and adds to it:
   - **tame**: the model can sit a semitone or more off on short notes and dive early
     toward the next one. Each note's slow pitch is held to ±15 cents, and its vibrato
     to ±60 (less on notes too short for vibrato). Glides between notes are kept.
   - **consonants**: the duration model can make an onset consonant very long (a
     160 ms ㄱ took most of a 0.23 s slurred note, which then went missing). Consonants
     are shifted later to at most 30% of a slurred note before them (50% of others).
   - **vibrato**: ±15 cents at 5.8 Hz, starting late and fading in, on long notes
     where the model has none.
   - **scoop**: phrase starts rise from 50 cents below over 100 ms.
   - **breaths**: the voicebank's breath (AP) in the 0.35 s before each phrase.

The rules and their settings were chosen by ear: the untamed pitch model strayed
audibly (worst on HwangMok), and vibrato at ±30 cents was too much. The tuned project is
saved as `<name>.tuned.ustx` next to the .wav, to open and edit in OpenUtau. `--flat`
sings the untuned notes; `--rules` picks the rules. The pitch model is random, so each run
differs slightly; melisma notes and short closed syllables (악) can still come out 30-60
cents off where the curve is right.

Whole songs: the score's tempo changes carry into the project, so a part stays in time
with `--piano RH,LH` (writes `<name>_piano.wav`, the voice over those staves on the
project's piano synth). `tools/mix_choir.py song.nwc --part S=s.wav --part A=a.wav ...`
mixes the parts (equal loudness, spread left to right) with or without the piano.

Score problems are fixed at render time, not in the file: `--lyric-edit "old=new #N"`
fixes the lyric text before it is placed (a missing `_` hold shifts every later
syllable; `#N` picks occurrences), `--note-fix BAR:SYLLABLE=NOTE` a wrong pitch, and
`--divisi top|bottom` picks the line where a staff splits into chords. 찬양의 심포니
(`samples/score/`) needs: soprano `--divisi top --lyric-edit "Ah (ah) 주=Ah (ah) _ _ _ 주"`;
alto `--bars 1-88 --divisi top --lyric-edit "Ah (ah) 주=Ah (ah) _ _ _ _ 주" --lyric-edit
"높 여 심=높 _ 여 심 #2"`; bass `--note-fix "31:찬=Bb3" --note-fix "80:두=Bb3"`.

Scores: `speechpiano.nwc` reads NoteWorthy 2.7x files and, through
`speechpiano/nwc_binary.py`, the older binary formats (1.30-2.05); both 기드온의 300 용사
files (1.75 and 2.05) decode to the same notes. `tools/nwc_export.py song.nwc -o
song.nwctxt` writes the text form (NoteWorthy 2.7x opens it); `--lyrics S,A=words.txt`
places lyrics from a loosely written text file (Hangul characters, English words split
into syllables, `_` or a lone dash for a hold) and `--check` reports how they fit. `tools/nwc_to_ly.py song.nwc
-o score.ly --pdf` engraves the score as the reader sees it (LilyPond 2.26 in
`G:\Hobby\lilypond`), with a bar number on every bar; `--spoken 허이 --spoken-bars
60-63,153-156` prints spoken or shouted notes with x noteheads.

Setup (outside the repo): portable OpenUtau in `G:\Hobby\OpenUtau` with Korean voicebanks in
`Singers\` — `HwangMok_DS` (male, low; GYUTAENG), `Leejieum_DS_008` (female; 마따따비),
`POTG DS 4.0` (Team Coda) — and their vocoders in `Dependencies\`; the .NET 10 SDK in
`G:\Hobby\dotnet10` (`--openutau`, `--dotnet` to change). The voicebanks are free for
non-commercial use with the voice named; commercial use needs the creator's permission
(Lee Jieum: allowed with credit).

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

- Formant backend: one male voice per language (English and Korean). With the built-in rules its sus WER
  (6.6%) is now as good as with CMUdict loaded (about 8%), but on new nonsense sentences
  about 18% of words are still misheard, many from rule errors (vowels in words like
  "study", "onion", "sugar", and stress in about 15% of longer words). Weakest sounds: nasals (NG), /v/, and the back vowels
  UH and AO.
- Neural backend: one voice per language (the LJSpeech speaker, US-English female; the
  KSS speaker, Korean female). Rule-based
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
- Korean G2P works without a morphological analyzer, so tensing that depends on word
  structure (unwritten 사이시옷, -ㄹ before dependent nouns) relies on heuristics and a
  small exception list, and 분 is always read as minutes (3분 → 삼 분, never 세 분). It
  also keeps ㅎ and the w glide that natural Seoul speech often drops.
- The Korean neural voice uses the LJSpeech-trained vocoder; whether a KSS-trained one
  would help hasn't been measured.
