"""SpeechPiano: a from-scratch rule-based text-to-speech library.

Pipeline: text normalization -> grapheme-to-phoneme (lexicon + letter-to-sound rules)
-> prosody (durations, pitch) -> Klatt-style formant synthesis -> PCM audio.

    >>> from speechpiano import TTS
    >>> tts = TTS()
    >>> tts.save("Hello world.", "hello.wav")
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import prosody, synth
from .g2p import G2P
from .lexicon import Lexicon, Pron, format_pron, parse_pron
from .normalize import normalize
from .phonemes import PHONES
from .wav import play, write_wav

__all__ = ["TTS", "Lexicon", "G2P", "normalize"]
__version__ = "0.1.0"

DEFAULT_CMUDICT = Path(__file__).resolve().parents[1] / "data" / "cmudict" / "cmudict.dict"


class TTS:
    def __init__(self, sample_rate: int = 16000, pitch: float = 110.0, rate: float = 1.0,
                 expressiveness: float = 1.0, lexicon: Lexicon | None = None, seed: int | None = 0,
                 cmudict: str | Path | None = "auto", lang: str = "en"):
        """
        sample_rate: output rate in Hz (8000 or higher).
        pitch: baseline voice pitch in Hz (~110 male, ~200 for a higher voice).
        rate: speaking-rate multiplier (2.0 = twice as fast).
        expressiveness: scales pitch accents and question rises.
        cmudict: "auto" loads data/cmudict/cmudict.dict when present, None stays
        dictionary-free, or a path. Pronunciation order: built-in lexicon, then CMUdict,
        then the neural G2P model (if trained), then letter-to-sound rules. Ignored when
        ``lexicon`` is passed.
        lang: "en" (default) or "ko" (Korean front end and voice, speechpiano.ko).
        """
        if sample_rate < 8000:
            raise ValueError("sample_rate must be at least 8000 Hz")
        if lang not in ("en", "ko"):
            raise ValueError("lang must be 'en' or 'ko'")
        self.lang = lang
        self.sample_rate = sample_rate
        self.pitch = pitch
        self.rate = rate
        self.expressiveness = expressiveness
        if lang == "ko":
            from .ko import KoreanG2P
            self.ko_g2p = KoreanG2P()
            cmudict = None  # the English lexicon is unused; skip loading CMUdict
        if lexicon is None:
            lexicon = Lexicon()
            path = DEFAULT_CMUDICT if cmudict == "auto" else cmudict
            if path and Path(path).exists():
                lexicon.load_cmudict(path)  # keeps built-in entries; adds the rest
            elif cmudict not in ("auto", None):
                raise FileNotFoundError(f"CMUdict not found: {path}")
        self.lexicon = lexicon
        self.g2p = G2P(self.lexicon)
        self.seed = seed

    # -- front end -------------------------------------------------------------------
    def _phrases(self, text: str) -> list[tuple[list[tuple[str, Pron]], str]]:
        if self.lang == "ko":
            from .ko import text_to_phrases
            return text_to_phrases(text, self.ko_g2p)
        phrases = normalize(text, known_word=lambda w: w in self.lexicon)
        self.g2p.prefetch(w for p in phrases for w in p.words)  # batch the neural G2P
        out = []
        for p in phrases:
            words = [(w, self.g2p(w)) for w in p.words]
            for i, (w, pron) in enumerate(words[:-1]):
                nxt = words[i + 1][1]
                if w == "the" and nxt and PHONES[nxt[0][0]].is_vowel:
                    words[i] = (w, [("DH", -1), ("IY", 0)])  # "the early", not "thuh early"
            out.append((words, p.punct))
        return out

    def phonemize(self, text: str) -> str:
        """Return the ARPAbet transcription (Korean phones for lang="ko"); phones separated
        by spaces, words by ' / ', phrases by ' | '."""
        fmt = (lambda pron: " ".join(p for p, _ in pron)) if self.lang == "ko" else format_pron
        out = []
        for words, punct in self._phrases(text):
            out.append(" / ".join(fmt(p) for _, p in words) + (f" {punct}" if punct else ""))
        return " | ".join(out)

    # -- synthesis -------------------------------------------------------------------
    def _render(self, phrases) -> np.ndarray:
        if self.lang == "ko":
            from .ko.formant import plan as ko_plan
            utt = ko_plan(phrases, rate=self.rate, pitch=self.pitch,
                          expressiveness=self.expressiveness)
            return synth.render(utt, self.sample_rate, seed=self.seed)
        utt = prosody.plan(phrases, rate=self.rate, pitch=self.pitch,
                           expressiveness=self.expressiveness)
        return synth.render(utt, self.sample_rate, seed=self.seed)

    def synthesize(self, text: str) -> np.ndarray:
        """Synthesize text to mono float32 audio in [-1, 1] at ``self.sample_rate``."""
        phrases = self._phrases(text)
        if not phrases:
            return np.zeros(0, dtype=np.float32)
        return self._render(phrases)

    def synthesize_phonemes(self, phonemes: str) -> np.ndarray:
        """Synthesize ARPAbet directly, e.g. ``"HH AH0 L OW1 / W ER1 L D ."``.

        ``/`` separates words; ``. , ? ! ; :`` end a phrase.
        """
        phrases, words, current = [], [], []
        for tok in phonemes.replace("|", " ").split():
            if tok == "/" or tok in ".,?!;:":
                if current:
                    words.append(("", parse_pron(" ".join(current))))
                    current = []
                if tok != "/" and words:
                    phrases.append((words, tok))
                    words = []
            else:
                current.append(tok)
        if current:
            words.append(("", parse_pron(" ".join(current))))
        if words:
            phrases.append((words, ""))
        if not phrases:
            return np.zeros(0, dtype=np.float32)
        return self._render(phrases)

    def save(self, text: str, path: str | Path) -> Path:
        write_wav(path, self.synthesize(text), self.sample_rate)
        return Path(path)

    def say(self, text: str) -> None:
        play(self.synthesize(text), self.sample_rate)
