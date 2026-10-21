"""Which voice the training tools work on: SP_LANG=en (default, LJSpeech) or ko (KSS).

The language picks the symbol table and the feature / checkpoint folders, so the
Korean voice trains with the same scripts without touching the English data:

    SP_LANG=ko python tools/neural/train_aligner.py --steps 30000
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
else:
    from speechpiano.neural.symbols import SYMBOLS  # noqa: F401
    FEATURES = ROOT / "data" / "features"
    CHECKPOINTS = ROOT / "data" / "checkpoints"
    SAMPLE_TEXT = "The quick brown fox jumps over the lazy dog. Can you hear me?"
    DURATION_CAPS = ROOT / "speechpiano" / "neural" / "duration_caps.json"
