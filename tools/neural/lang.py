"""Which voice the training tools work on: SP_LANG=en (default, LJSpeech) or ko (KSS).

The language picks the symbol table and the feature / checkpoint folders, so the
Korean voice trains with the same scripts without touching the English data:

    SP_LANG=ko python tools/neural/train_aligner.py --steps 30000

For English, SP_VOICE picks the speaker: "lj" (default, LJSpeech, paths as always) or another
voice whose recordings were converted into the same layout (CORPUS/wavs/*.wav at 22.05 kHz +
CORPUS/metadata.csv), e.g. the Hi-Fi TTS reader 9017 (tools/neural/hifitts_to_lj.py):

    SP_VOICE=hifi9017 python tools/neural/preprocess.py
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANG = os.environ.get("SP_LANG", "en")
if LANG not in ("en", "ko"):
    raise SystemExit(f"SP_LANG must be en or ko, not {LANG!r}")

if LANG == "ko":
    from speechpiano.ko.symbols import SYMBOLS  # noqa: F401
    FEATURES = ROOT / "data" / "ko" / "features"
    CHECKPOINTS = ROOT / "data" / "ko" / "checkpoints"
    SAMPLE_TEXT = "안녕하세요. 오늘은 날씨가 정말 좋네요. 같이 산책하러 갈까요?"
    DURATION_CAPS = ROOT / "speechpiano" / "neural" / "duration_caps_ko.json"
    VOICE = "ko"
    CORPUS = None  # preprocess_ko.py reads KSS itself
    DATA = ROOT / "data" / "ko"
    SAMPLES = ROOT / "samples"
else:
    from speechpiano.neural.symbols import SYMBOLS  # noqa: F401
    SAMPLE_TEXT = "The quick brown fox jumps over the lazy dog. Can you hear me?"
    VOICE = os.environ.get("SP_VOICE", "lj")
    if VOICE == "lj":
        FEATURES = ROOT / "data" / "features"
        CHECKPOINTS = ROOT / "data" / "checkpoints"
        DURATION_CAPS = ROOT / "speechpiano" / "neural" / "duration_caps.json"
        CORPUS = ROOT / "data" / "ljspeech" / "LJSpeech-1.1"
        DATA = ROOT / "data"
        SAMPLES = ROOT / "samples"
    else:
        if not VOICE.isidentifier():
            raise SystemExit(f"SP_VOICE must be a plain name, not {VOICE!r}")
        FEATURES = ROOT / "data" / "voices" / VOICE / "features"
        CHECKPOINTS = ROOT / "data" / "voices" / VOICE / "checkpoints"
        DURATION_CAPS = ROOT / "speechpiano" / "neural" / f"duration_caps_{VOICE}.json"
        CORPUS = ROOT / "data" / "voices" / VOICE / "corpus"
        DATA = ROOT / "data" / "voices" / VOICE
        SAMPLES = ROOT / "samples" / "voices" / VOICE
# DATA holds derived feature folders (features_bert, features_shifted, features_gta);
# SAMPLES is where training scripts write their listening samples.
