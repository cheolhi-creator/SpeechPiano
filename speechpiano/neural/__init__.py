"""Neural backend: SpeechPiano front end + FastSpeech2-style acoustic model + HiFi-GAN.

Vocoders: "nsf_env" (default when present: NSF-HiFi-GAN that rebuilds harmonics from the
plan's F0 and reads only the mel's spectral envelope, clean at any pitch), "nsf" (NSF on
the full mel), and "hifigan" (pretrained LJSpeech HiFi-GAN; pitch is softly kept within
the range it handles). Train the NSF ones with tools/neural/train_vocoder.py.

    >>> from speechpiano.neural import NeuralTTS
    >>> tts = NeuralTTS()
    >>> tts.save("Hello world.", "hello.wav")                    # learned prosody
    >>> tts.save("Hello world.", "rules.wav", durations="rules", pitch="rules")
    >>> plan = tts.plan("Hello world.")                          # editable prosody
    >>> plan.frames[plan.index("OW1")] += 10                     # hold the vowel longer
    >>> plan.f0_hz *= 1.2                                        # raise the pitch
    >>> audio = tts.render(plan)
    >>> tts.save("La la la.", "high.wav", pitch_shift=12)        # clean with the default vocoder
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import prosody as rule_prosody
from ..wav import play, write_wav
from .audio import FRAME_MS, SAMPLE_RATE
from .model import AcousticConfig, AcousticModel, expand_token_values, smooth_frames
from .symbols import BOS, EOS, PUNCT, SP, SYMBOL_ID, make_g2p, phrases_to_symbols, text_to_phrases
from .nsf_vocoder import NSFHiFiGAN, is_nsf_checkpoint
from .vocoder import HiFiGAN

ROOT = Path(__file__).resolve().parents[2]
# "pitchft": the base model fine-tuned on formant-preserving pitch-shifted copies of LJSpeech
# (tools/neural/make_shifted.py). At +12 semitones it cuts phoneme errors from 8-10% to
# 5-8%, with no measurable loss at normal pitch. It's the default when present.
ACOUSTIC_MODELS = {"base": ROOT / "data" / "checkpoints" / "acoustic_latest.pt",
                   "pitchft": ROOT / "data" / "checkpoints" / "acoustic_pitchft_latest.pt",
                   # pitchft with duration/pitch predictors that also read DistilBERT word
                   # features (tools/neural/train_prosody_bert.py); needs data/bert/
                   "bert": ROOT / "data" / "checkpoints" / "acoustic_bert_latest.pt",
                   # "bert" plus a fresh duration predictor fed by word features and its own
                   # phoneme embedding (train_prosody_bert.py --dur-from bert): held-out
                   # duration correlation 0.645 vs 0.602, mostly at pauses and phrase ends
                   "bertdur": ROOT / "data" / "checkpoints" / "acoustic_bertdur_latest.pt",
                   # Korean (KSS): the 100k-step model with durations from its 5k-step checkpoint
                   # (tools/neural/combine_duration_model.py)
                   "ko": ROOT / "data" / "ko" / "checkpoints" / "acoustic_default.pt"}
_BERT_FILES = ROOT / "data" / "bert" / "distilbert-base-uncased" / "model.safetensors"
# Default: "bertdur" (BERT-informed timing and intonation, pitch stretched x1.8) when it and
# DistilBERT are present, then "bert", then "pitchft", then "base".
DEFAULT_ACOUSTIC = next((name for name in ("bertdur", "bert", "pitchft")
                         if ACOUSTIC_MODELS[name].exists() and (name == "pitchft" or _BERT_FILES.exists())),
                        "base")
DEFAULT_VOCODER = ROOT / "data" / "hifigan" / "generator.ckpt"
DEFAULT_NSF_VOCODER = ROOT / "data" / "checkpoints" / "nsf_hifigan.pt"
VOCODERS = {"hifigan": DEFAULT_VOCODER, "nsf": DEFAULT_NSF_VOCODER,
            "nsf_env": ROOT / "data" / "checkpoints" / "nsf_env_hifigan.pt"}
# The envelope NSF vocoder is the default when present: it builds harmonics from the plan's
# F0, so it stays clean at any pitch, and on real recordings it matches HiFi-GAN
# (WER 0.5%, PER 4.0% vs 4.3%). HiFi-GAN is the fallback.
DEFAULT_VOCODER_NAME = "nsf_env" if VOCODERS["nsf_env"].exists() else "hifigan"
# English voices for NeuralTTS(voice=...). "female": the LJSpeech reader (the defaults above).
# "male": Hi-Fi TTS reader 9017, John Van Stan (NVIDIA Hi-Fi TTS, OpenSLR 109, CC BY 4.0;
# LibriVox recordings), trained with SP_VOICE=hifi9017 (tools/neural/lang.py).
MALE_CHECKPOINTS = ROOT / "data" / "voices" / "hifi9017" / "checkpoints"
VOICES = {"female": {"checkpoint": DEFAULT_ACOUSTIC, "vocoder": DEFAULT_VOCODER_NAME},
          "male": {"checkpoint": MALE_CHECKPOINTS / "acoustic_default.pt",
                   "vocoder": MALE_CHECKPOINTS / "nsf_env_hifigan.pt"}}
DEFAULT_CMUDICT = ROOT / "data" / "cmudict" / "cmudict.dict"

__all__ = ["NeuralTTS", "Plan", "soft_limit_pitch"]

# Per-phoneme 95th-percentile durations (frames) of the LJSpeech speaker; see plan().
DURATION_CAPS: dict[str, int] = json.loads(
    (Path(__file__).with_name("duration_caps.json")).read_text(encoding="utf-8"))["caps"]

# The pretrained vocoder learned pitch from LJSpeech (5th-95th percentile 144-320 Hz);
# well above that it can't build clean harmonics and the voice turns hissy.
DEFAULT_PITCH_GUARD = (140.0, 320.0)

# Ceiling for the planned contour (learned or rules), applied before pitch_shift /
# pitch_range. The acoustic model smears frication into vowels sung near the top of the
# speaker's range (the "o" of "The old river" at ~320 Hz, her 95th percentile), and the
# BERT pitch stretch reaches there; 270 Hz keeps ~85% of the movement and clears it.
DEFAULT_PITCH_CEILING = 270.0

# Stop pairs a speaker joins across a word boundary with one closure ("old duck",
# "big girl", "that time"). Given "D sp D", the model releases the first stop and fills
# the pause with ~150 ms of noise; plan() shortens the first stop and the pause instead.
_HOMORGANIC = {frozenset(p) for p in [("P", "B"), ("T", "D"), ("K", "G")]} | {frozenset([s]) for s in "P B T D K G".split()}
JOINED_STOP_FRAMES = 3


MID_PUNCT = {",", ";", ":"}  # rendered as a plain pause; see NeuralTTS.render


def smooth_loudness(mel: torch.Tensor, symbols: list[str], frames: np.ndarray, strength: float,
                    sigma_vowels: float = 2.0, max_gain_db: float = 6.0) -> torch.Tensor:
    """Even out syllable-to-syllable loudness in a log-mel [1, 80, T].

    Each vowel's peak level is pulled ``strength`` of the way toward a smoothed curve over
    its neighbouring vowels (Gaussian over ``sigma_vowels`` vowels), so a syllable that
    pops out or drops away moves back toward the sentence's line, while the slow rise and
    fall of the sentence stays. The gain is a per-frame level change, interpolated between
    vowel centres, so consonant-vowel contrast inside a syllable is kept. Voices trained on
    expressive audiobooks (the male voice) jump about 3 dB more between syllables than
    their own recordings; LJSpeech doesn't need it."""
    bounds = np.concatenate([[0], np.cumsum(frames)]).astype(int)
    vowels = [i for i, s in enumerate(symbols) if s[-1:].isdigit() and bounds[i + 1] > bounds[i]]
    if strength <= 0 or len(vowels) < 3:
        return mel
    level = 0.5 * torch.logsumexp(2 * mel[0], dim=0).cpu().numpy()  # log amplitude per frame
    peaks = np.array([level[bounds[i]:bounds[i + 1]].max() for i in vowels])
    centres = np.array([(bounds[i] + bounds[i + 1] - 1) / 2 for i in vowels])
    k = np.arange(len(vowels))
    w = np.exp(-0.5 * ((k[:, None] - k[None, :]) / sigma_vowels) ** 2)
    trend = (w @ peaks) / w.sum(axis=1)
    limit = max_gain_db / (20 / math.log(10))  # dB -> natural-log amplitude
    gain = np.clip(strength * (trend - peaks), -limit, limit)
    track = np.interp(np.arange(mel.shape[2]), centres, gain)
    r = 6
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / 3.0) ** 2)
    track = np.convolve(np.pad(track, r, mode="edge"), kernel / kernel.sum(), mode="valid")
    return mel + torch.from_numpy(track.astype(np.float32)).to(mel.device)[None, None, :]


STOPS = {"P", "B", "T", "D", "K", "G"}
POST_PAUSE_STOP_FRAMES = 16  # ~185 ms; chosen by ear for "a big, ugly duckling"


def lengthen_post_pause_stops(symbols: list[str], frames: np.ndarray, scale: float = 1.6,
                              limit: int = POST_PAUSE_STOP_FRAMES) -> np.ndarray:
    """Give the first stop of a vowel-initial word after a pause more time ("ugly" after a
    comma, "upper", "eager" at the start of a phrase): x``scale``, up to ``limit`` frames.

    The decoder renders this stop weakly (LJSpeech has few vowel-initial words after a
    pause); a longer hold makes it audible. Only stops inside the word are touched, not
    word-final ones ("at", "odd")."""
    frames = frames.copy()
    for i in range(1, len(symbols) - 2):
        after_pause = symbols[i - 1] in (SP, BOS) or symbols[i - 1] in PUNCT
        if (after_pause and symbols[i][-1:].isdigit() and symbols[i + 1] in STOPS
                and symbols[i + 2] not in (SP, EOS) and symbols[i + 2] not in PUNCT):
            frames[i + 1] = max(frames[i + 1], min(limit, round(frames[i + 1] * scale)))
    return frames


def join_stops(symbols: list[str], frames: np.ndarray, n: int = JOINED_STOP_FRAMES) -> np.ndarray:
    """Shorten stop + sp in "stop sp stop" when both stops share a place of articulation."""
    frames = frames.copy()
    for i in range(len(symbols) - 2):
        if symbols[i + 1] == SP and frozenset([symbols[i], symbols[i + 2]]) in _HOMORGANIC:
            frames[i] = min(frames[i], n)
            frames[i + 1] = min(frames[i + 1], n)
    return frames


def soft_limit_pitch(f0_hz: np.ndarray, lo: float, hi: float, headroom_semitones: float = 2.0) -> np.ndarray:
    """Leave pitch inside [lo, hi] untouched; compress anything outside with a tanh
    knee so it can overshoot by at most ``headroom_semitones``."""
    lf = np.log(np.maximum(f0_hz, 1.0))
    s = headroom_semitones * math.log(2) / 12
    l_lo, l_hi = math.log(lo), math.log(hi)
    lf = np.where(lf > l_hi, l_hi + s * np.tanh((lf - l_hi) / s), lf)
    lf = np.where(lf < l_lo, l_lo - s * np.tanh((l_lo - lf) / s), lf)
    return np.exp(lf)


@dataclass
class Plan:
    """Everything the decoder needs; edit ``frames`` / ``f0_hz`` before ``render``."""
    symbols: list[str]
    frames: np.ndarray  # frames per token (one frame = FRAME_MS ms)
    f0_hz: np.ndarray  # pitch per frame, len == frames.sum()

    def index(self, symbol: str, occurrence: int = 0) -> int:
        hits = [i for i, s in enumerate(self.symbols) if s == symbol]
        return hits[occurrence]

    def set_frames(self, i: int, n: int) -> None:
        """Change token i's length, stretching its pitch contour to match."""
        bounds = np.concatenate([[0], np.cumsum(self.frames)])
        a, b = bounds[i], bounds[i + 1]
        seg = self.f0_hz[a:b] if b > a else self.f0_hz[max(0, a - 1):a + 1]
        new = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, max(len(seg), 1)), seg) if n else seg[:0]
        self.f0_hz = np.concatenate([self.f0_hz[:a], new, self.f0_hz[b:]])
        self.frames = self.frames.copy()
        self.frames[i] = n

    @property
    def seconds(self) -> float:
        return float(self.frames.sum()) * FRAME_MS / 1000.0


class NeuralTTS:
    sample_rate = SAMPLE_RATE

    def __init__(self, checkpoint: str | Path = DEFAULT_ACOUSTIC, vocoder: str | Path = DEFAULT_VOCODER_NAME,
                 cmudict: str | Path | None = DEFAULT_CMUDICT, device: str | torch.device | None = None,
                 acoustic: AcousticModel | None = None, stats: dict | None = None,
                 pitch_guard: tuple[float, float] | None | str = "auto",
                 pitch_ceiling: float | None = DEFAULT_PITCH_CEILING, voice: str | None = None,
                 loudness_smoothing: float | None = None):
        """checkpoint: "bertdur" (default when present), "bert", "pitchft", "base", or a
        checkpoint path.
        vocoder: "nsf_env" (default when present: NSF on the mel's envelope only), "nsf",
        "hifigan", or a checkpoint path.
        pitch_guard: (low, high) Hz range the vocoder handles cleanly; pitch outside it
        is softly compressed at render time. None disables it; "auto" uses
        DEFAULT_PITCH_GUARD for HiFi-GAN and nothing for the NSF vocoder.
        pitch_ceiling: Hz above which plan() softly compresses the planned contour (up to
        2 semitones of overshoot), before pitch_shift / pitch_range, so deliberate shifts
        are kept. None disables it. A voice trained for a speaker other than LJSpeech uses
        its own ceiling (the checkpoint's "pitch_ceiling", else mean + 1 sd of its log F0,
        which gives LJSpeech's 270 Hz) unless one is passed.
        voice: "female" or "male" (see VOICES): that voice's checkpoint and vocoder, unless
        checkpoint / vocoder are given explicitly.
        loudness_smoothing: 0-1, how far each syllable's level is pulled toward its
        neighbours' (see smooth_loudness). None uses the value stored with the voice
        (male: tuned to his recordings; female: 0, off)."""
        if voice is not None:
            if voice not in VOICES:
                raise ValueError(f"voice must be one of {sorted(VOICES)}, not {voice!r}")
            if checkpoint == DEFAULT_ACOUSTIC:
                checkpoint = VOICES[voice]["checkpoint"]
            if vocoder == DEFAULT_VOCODER_NAME:
                vocoder = VOICES[voice]["vocoder"]
        ck_ceiling = None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if acoustic is None:
            checkpoint = ACOUSTIC_MODELS.get(str(checkpoint), checkpoint)
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            acoustic = AcousticModel(AcousticConfig(**ck["config"]))
            acoustic.load_state_dict(ck["model"])
            stats = ck["stats"]
            # Learned-pitch range correction stored with the model (see plan()); 1.0 = none.
            self.learned_pitch_scale = float(ck.get("pitch_scale", 1.0))
            # Speaking-rate correction stored the same way: learned lengths are multiplied by
            # it, so the planned speech matches the speaker's real tempo on held-out clips.
            self.learned_duration_scale = float(ck.get("duration_scale", 1.0))
            ck_ceiling = ck.get("pitch_ceiling")
            self.loudness_smoothing = float(ck.get("loudness_smoothing", 0.0))
            # Optional separate model for durations: a checkpoint can carry an earlier,
            # less overfit model whose duration predictor generalizes better than the final
            # one's (the Korean voice: held-out duration loss is lowest near step 2k-5k and
            # rises after, while sound quality keeps improving). Only its encoder and
            # duration predictor are used.
            dm = ck.get("duration_model")
            if dm is not None:
                self.duration_model = AcousticModel(AcousticConfig(**dm["config"]))
                missing, _ = self.duration_model.load_state_dict(dm["model"], strict=False)
                if any(k.startswith(("embed.", "encoder.", "duration_predictor.")) for k in missing):
                    raise ValueError(f"duration model is missing weights: {missing[:5]}")
                self.duration_model.to(self.device).eval()
        if stats is None:
            raise ValueError("stats are required when passing an acoustic model directly")
        self.acoustic = acoustic.to(self.device)
        self.stats = stats
        # The voice's language is recorded in its training stats (tools/neural/preprocess_ko.py).
        self.lang = stats.get("lang", "en")
        if self.lang == "ko":
            from ..ko import KoreanG2P
            from ..ko.symbols import SYMBOL_ID as KO_SYMBOL_ID
            self.g2p = KoreanG2P()
            self.symbol_id = KO_SYMBOL_ID
            caps = Path(__file__).with_name("duration_caps_ko.json")
            self.duration_caps = json.loads(caps.read_text(encoding="utf-8"))["caps"] if caps.exists() else {}
            if pitch_ceiling == DEFAULT_PITCH_CEILING:  # that ceiling is the LJSpeech speaker's
                pitch_ceiling = math.exp(stats["lf0_mean"] + 2.0 * stats["lf0_std"])
        else:
            self.g2p = make_g2p(cmudict if cmudict and Path(cmudict).exists() else None)
            self.symbol_id = SYMBOL_ID
            self.duration_caps = DURATION_CAPS
            speaker = stats.get("voice")  # set by preprocess.py for voices other than LJSpeech
            if speaker:
                caps = Path(__file__).with_name(f"duration_caps_{speaker}.json")
                if caps.exists():
                    self.duration_caps = json.loads(caps.read_text(encoding="utf-8"))["caps"]
                if pitch_ceiling == DEFAULT_PITCH_CEILING:  # that ceiling is the LJSpeech speaker's
                    pitch_ceiling = ck_ceiling or math.exp(stats["lf0_mean"] + stats["lf0_std"])
        path = VOCODERS.get(str(vocoder), vocoder)
        if not Path(path).exists():
            raise FileNotFoundError(f"vocoder checkpoint {path} not found"
                                    + (" (train it with tools/neural/train_vocoder.py)" if str(vocoder).startswith("nsf") else ""))
        self.nsf = is_nsf_checkpoint(path)
        self.vocoder = (NSFHiFiGAN if self.nsf else HiFiGAN).from_checkpoint(path, self.device)
        if pitch_guard == "auto":
            pitch_guard = None if self.nsf else DEFAULT_PITCH_GUARD
        self.pitch_guard = pitch_guard
        self.pitch_ceiling = pitch_ceiling
        self._bert = None  # DistilBERT, loaded on first use by a model trained with word features
        if not hasattr(self, "learned_pitch_scale"):
            self.learned_pitch_scale = 1.0
        if not hasattr(self, "learned_duration_scale"):
            self.learned_duration_scale = 1.0
        self.pause_for_commas = True  # see render(); False renders the comma token itself
        if loudness_smoothing is not None:
            self.loudness_smoothing = float(loudness_smoothing)
        elif not hasattr(self, "loudness_smoothing"):
            self.loudness_smoothing = 0.0

    # -- front end -------------------------------------------------------------------
    def _phrases(self, text: str):
        if self.lang == "ko":
            from ..ko import text_to_phrases as ko_text_to_phrases
            return ko_text_to_phrases(text, self.g2p)
        return text_to_phrases(text, self.g2p)

    def _symbols(self, phrases) -> list[str]:
        if self.lang == "ko":
            from ..ko.symbols import phrases_to_symbols as ko_phrases_to_symbols
            return ko_phrases_to_symbols(phrases)
        return phrases_to_symbols(phrases)

    def _rule_tracks(self, phrases, speed: float) -> tuple[np.ndarray, list[np.ndarray]]:
        """Per-token durations (ms) and pitch contours (Hz) from the formant backend's
        rules, laid out exactly like ``phrases_to_symbols``."""
        utt = rule_prosody.plan(phrases, rate=speed, pitch=self.stats["f0_median_hz"])
        f0 = utt.f0
        starts = np.cumsum([0] + [s.frames for s in utt.segments])
        dur_ms, contours = [], []

        def add(seg_idx: list[int]):
            frames = np.concatenate([f0[starts[i]:starts[i + 1]] for i in seg_idx]) if seg_idx else f0[:1]
            dur_ms.append(sum(utt.segments[i].frames for i in seg_idx) * utt.frame_ms)
            contours.append(frames)

        add([0])  # BOS <- leading pause
        for span, (words, punct) in zip(utt.phrases, phrases):
            groups: list[list[int]] = []
            for i in range(span.start, span.end):
                if utt.segments[i].phone == "_asp":
                    groups[-1].append(i)  # aspiration belongs to its stop
                else:
                    groups.append([i])
            k = 0
            for wi, (_, pron) in enumerate(words):
                if wi > 0:
                    add([])  # sp: the rules don't pause between words
                    dur_ms[-1] = 0.0
                for _ in pron:
                    add(groups[k])
                    k += 1
            assert k == len(groups), "rule segments out of step with tokens"
            pause = span.end  # the pause segment after the phrase
            if span is utt.phrases[-1]:
                add([])  # final punctuation: no time; EOS takes the pause
                dur_ms[-1] = 0.0
                add([pause])
            else:
                add([pause])  # the punctuation token carries the phrase pause
        return np.array(dur_ms), contours

    # -- planning and rendering -----------------------------------------------------
    @torch.no_grad()
    def plan(self, text: str, durations: str = "learned", pitch: str = "learned", speed: float = 1.0,
             pitch_shift: float = 0.0, pitch_range: float = 1.0, cap_durations: bool = True) -> Plan:
        """Build an editable plan.

        durations / pitch: "learned" (neural predictors) or "rules" (SpeechPiano rules).
        speed: speaking-rate multiplier. pitch_shift: semitones. pitch_range: scales
        pitch movement around the speaker's average.
        cap_durations: clamp learned phoneme lengths to the speaker's 95th percentile
        (duration_caps.json). The predictor sometimes stretches a consonant next to a pause
        to 2-4x its natural length, which the decoder fills with noisy hiss. Pauses and
        punctuation are never capped. It also joins same-place stops across a word
        boundary ("old duck"): the first stop and the pause get at most 3 frames each.
        """
        phrases = self._phrases(text)
        if not phrases:
            return Plan([BOS, EOS], np.zeros(2, dtype=np.int64), np.zeros(0))
        symbols = self._symbols(phrases)
        self.acoustic.eval()
        tokens = torch.tensor([[self.symbol_id[s] for s in symbols]], device=self.device)
        x, mask = self.acoustic.encode(tokens, torch.tensor([len(symbols)], device=self.device))
        bert = None
        if getattr(self.acoustic.config, "bert_dim", 0):
            if self._bert is None:
                from .bert_features import BertEmbedder
                kw = {"path": ROOT / "data" / "bert" / "klue-bert-base"} if self.lang == "ko" else {}
                self._bert = BertEmbedder(device=self.device, **kw)
            words = [w for ws, _ in phrases for w, _ in ws]
            feats = self._bert.token_features(symbols, words)
            bert = torch.from_numpy(feats)[None].to(self.device)
        pred_frames, pred_pitch = self.acoustic.predict_prosody(x, mask, bert, tokens)
        if getattr(self, "duration_model", None) is not None:
            xd, maskd = self.duration_model.encode(tokens, torch.tensor([len(symbols)], device=self.device))
            pred_frames, _ = self.duration_model.predict_prosody(xd, maskd, None, tokens)
        if self.lang != "en" and "rules" in (durations, pitch):
            raise ValueError("rule-based durations/pitch are only available for English voices")
        rules = self._rule_tracks(phrases, speed) if "rules" in (durations, pitch) else None
        if rules is not None:
            assert len(rules[0]) == len(symbols), (len(rules[0]), len(symbols))

        if durations == "rules":
            edges = np.round(np.cumsum(rules[0]) / FRAME_MS).astype(np.int64)
            frames = np.diff(np.concatenate([[0], edges]))
        elif durations == "learned":
            frames = torch.round(pred_frames[0] * self.learned_duration_scale / speed).long().cpu().numpy()
            if cap_durations:
                caps = np.array([round(self.duration_caps.get(s, 10**6) / speed) for s in symbols])
                frames = np.minimum(frames, np.maximum(caps, 1))
                if self.lang == "en":
                    frames = join_stops(symbols, frames)
                    frames = lengthen_post_pause_stops(symbols, frames)
        else:
            raise ValueError("durations must be 'learned' or 'rules'")
        frames[0] = max(frames[0], 1)
        total = int(frames.sum())

        if pitch == "rules":
            parts = [np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(c)), c)
                     for n, c in zip(frames, rules[1]) if n > 0]
            f0_hz = np.concatenate(parts)
        elif pitch == "learned":
            if self.learned_pitch_scale != 1.0:
                # Regression-trained predictors compress pitch movement toward the mean;
                # stretch it back around the sentence's average.
                center = pred_pitch.mean(dim=1, keepdim=True)
                pred_pitch = center + (pred_pitch - center) * self.learned_pitch_scale
            d = torch.from_numpy(frames)[None].to(self.device)
            norm = smooth_frames(expand_token_values(pred_pitch, d, total))[0].cpu().numpy()
            f0_hz = np.exp(norm * self.stats["lf0_std"] + self.stats["lf0_mean"])
        else:
            raise ValueError("pitch must be 'learned' or 'rules'")

        if self.pitch_ceiling:
            f0_hz = soft_limit_pitch(f0_hz, 1.0, self.pitch_ceiling)
        # Shift/range in the log domain around the speaker's average pitch.
        center = self.stats["lf0_mean"]
        lf0 = (np.log(f0_hz) - center) * pitch_range + center + pitch_shift * math.log(2) / 12
        return Plan(symbols, frames, np.exp(lf0))

    @torch.no_grad()
    def render(self, plan: Plan) -> np.ndarray:
        if plan.frames.sum() == 0:
            return np.zeros(0, dtype=np.float32)
        assert len(plan.f0_hz) == plan.frames.sum(), "f0_hz must have one value per frame"
        symbols = plan.symbols
        if self.lang == "en" and self.pause_for_commas:
            # The decoder renders the first syllable after a comma weakly: the female voice
            # drops the g of "ugly" in "small, ugly" and blurs the first vowel of "upper"
            # and "odd" (LJSpeech has few vowel-initial words after a comma). The plan
            # (pause length, pitch) still comes from the comma; only the sound is made
            # from a plain pause, which restores them.
            symbols = [SP if s in MID_PUNCT else s for s in symbols]
        if self.lang == "ko":
            # The Korean voice fades the last syllable before . ? ! the way KSS sentences
            # end, and loses its consonant: 가가 and 어디가 were heard as "가아" / "어디아"
            # (the ㄱ dipped 2-4 dB instead of the recordings' 8-12). Timing and pitch still
            # come from the punctuation; only the decoder sees a plain pause, which a native
            # listener heard as a clear ㄱ.
            symbols = [SP if s in KO_FINAL_PUNCT else s for s in symbols]
        tokens = torch.tensor([[self.symbol_id[s] for s in symbols]], device=self.device)
        x, _ = self.acoustic.encode(tokens, torch.tensor([len(symbols)], device=self.device))
        durs = torch.from_numpy(np.asarray(plan.frames, dtype=np.int64))[None].to(self.device)
        f0 = soft_limit_pitch(plan.f0_hz, *self.pitch_guard) if self.pitch_guard else plan.f0_hz
        norm = (np.log(np.maximum(f0, 1.0)) - self.stats["lf0_mean"]) / self.stats["lf0_std"]
        pitch = torch.from_numpy(norm.astype(np.float32))[None].to(self.device)
        self.acoustic.eval()
        _, mel, _ = self.acoustic.decode(x, durs, pitch)
        if self.loudness_smoothing:
            mel = smooth_loudness(mel, plan.symbols, np.asarray(plan.frames), self.loudness_smoothing)
        if self.nsf:  # the vocoder builds harmonics from the same pitch the decoder saw
            audio = self.vocoder(mel, torch.from_numpy(f0.astype(np.float32))[None].to(self.device))
        else:
            audio = self.vocoder(mel)
        audio = audio[0].cpu().numpy()
        return audio.astype(np.float32)

    def synthesize(self, text: str, **kwargs) -> np.ndarray:
        """Text -> float32 audio at 22.05 kHz. Keyword arguments as for ``plan``."""
        return self.render(self.plan(text, **kwargs))

    def save(self, text: str, path: str | Path, **kwargs) -> Path:
        write_wav(path, self.synthesize(text, **kwargs), self.sample_rate)
        return Path(path)

    def say(self, text: str, **kwargs) -> None:
        play(self.synthesize(text, **kwargs), self.sample_rate)
