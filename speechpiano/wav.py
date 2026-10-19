"""Minimal 16-bit PCM WAV writer and player."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np


def to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE",
        b"fmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16,
        b"data", len(pcm),
    )
    return header + pcm


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    Path(path).write_bytes(to_wav_bytes(audio, sample_rate))


def play(audio: np.ndarray, sample_rate: int) -> None:
    """Play audio (blocking). Uses winsound on Windows, otherwise sounddevice if installed."""
    if sys.platform == "win32":
        import winsound
        winsound.PlaySound(to_wav_bytes(audio, sample_rate), winsound.SND_MEMORY)
        return
    try:
        import sounddevice
    except ImportError:
        raise RuntimeError("playback needs the 'sounddevice' package on this platform") from None
    sounddevice.play(audio, sample_rate, blocking=True)


