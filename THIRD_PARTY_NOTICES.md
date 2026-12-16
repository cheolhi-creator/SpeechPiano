# Third-party notices

This repository does not include datasets, pretrained models, trained weights,
voicebanks or the external programs listed below. The terms in [LICENSE](LICENSE)
do not cover them, or voices and models trained from them. Check each upstream
source for its current terms.

## Code provenance

- `speechpiano/nwc_binary.py` was written with reference to the parser in
  [nwc-viewer](https://github.com/zz85/nwc-viewer) (Joshua Koo, GPL-2.0). It is
  excluded from the review-only notice; see [LICENSE](LICENSE). It is loaded by
  `speechpiano/nwc.py` when reading binary NoteWorthy files.

## Datasets

| Dataset | Used for | License |
|---|---|---|
| [LJSpeech](https://keithito.com/LJ-Speech-Dataset/) | English female voice, evaluation, recording prompts | Public domain |
| [NVIDIA Hi-Fi TTS](https://www.openslr.org/109/), reader 9017 | English male voice | CC BY 4.0 |
| [KSS](https://www.kaggle.com/datasets/bryanpark/korean-single-speaker-speech-dataset) (Kyubyong Park) | Korean voice and evaluation | CC BY-NC-SA 4.0 (non-commercial) |
| [Zeroth-Korean](https://www.openslr.org/40/) | Korean phone recognizer | CC BY 4.0 |
| [CMUdict](https://github.com/cmusphinx/cmudict) | Pronunciations, G2P training | BSD 2-Clause |

The committed `speechpiano/neural/duration_caps*.json` files hold duration
statistics computed from alignments of the speech datasets above.

## Pretrained models

| Model | Used for | License |
|---|---|---|
| [speechbrain/tts-hifigan-ljspeech](https://huggingface.co/speechbrain/tts-hifigan-ljspeech) | Vocoder weights and fine-tuning starting point | Apache-2.0 |
| [distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | English duration and pitch features | Apache-2.0 |
| [klue/bert-base](https://huggingface.co/klue/bert-base) | Korean BERT experiments | CC BY-SA 4.0 |
| [Whisper](https://github.com/openai/whisper), run through [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Evaluation, recording checks, caption timing | MIT (both) |
| [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Phoneme evaluation | Apache-2.0 |
| [facebook/wav2vec2-xls-r-300m](https://huggingface.co/facebook/wav2vec2-xls-r-300m) | Base for the Korean phone recognizer | Apache-2.0 |

## External programs

- [OpenUtau](https://github.com/stakira/OpenUtau) (MIT): singing renderer;
  `tools/openutau_export` references its assemblies from a local install.
- DiffSinger voicebanks and their vocoders (HwangMok by GYUTAENG, Lee Jieum by
  마따따비, POTG by Team Coda): each has its creator's own terms, generally
  non-commercial with credit. Check them before using or sharing rendered audio.
- [LilyPond](https://lilypond.org/) (GPL-3.0-or-later): run as a separate program
  for score engraving.

## Python packages

Installed separately and not vendored, each under its own license. Depending on
the feature used, the code imports NumPy, SciPy, PyTorch, Transformers,
faster-whisper, PyAV, SoundFile, sounddevice, pyworld, PyArrow, Pillow,
Matplotlib and PyYAML.
