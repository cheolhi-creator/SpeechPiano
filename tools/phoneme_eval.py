"""Phoneme-level intelligibility: a second recognizer with no language model.

wav2vec2 (facebook/wav2vec2-lv-60-espeak-cv-ft, Apache-2.0) recognizes phonemes straight
from the raw waveform, so unlike Whisper it can't fill in words from context and doesn't
share the mel-spectrogram front end. Scores are phoneme error rates (PER) against the
expected pronunciation (CMUdict via SpeechPiano's front end), plus the sounds each
voice gets wrong most.

Rescore folders written by tools/eval_wer.py (or tools/eval_ceiling.py):
    python tools/phoneme_eval.py samples/wer/real samples/wer/formant samples/wer/ckpt_010000

From Python (other tools can reuse it):
    from phoneme_eval import PhonemeRecognizer, expected_phonemes, align
    rec = PhonemeRecognizer()
    heard = rec(audio_16k)                       # ['HH', 'AH', 'L', 'OW', ...]
    errors, ops = align(expected_phonemes("Hello there."), heard)

The model lives in data/wav2vec2/lv60-espeak/ and runs on the CPU (GPU stays free for
training).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
MODEL_DIR = ROOT / "data" / "wav2vec2" / "lv60-espeak"

# espeak-style IPA tokens (as the model emits them) -> ARPAbet without stress. Tokens not
# listed here are masked out at decoding time, keeping the output to English sounds.
IPA_TO_ARPA = {
    "i": "IY", "iː": "IY", "ɪ": "IH", "ᵻ": "IH", "e": "EY", "eɪ": "EY", "ɛ": "EH", "æ": "AE",
    "a": "AA", "ɑ": "AA", "ɑː": "AA", "ɒ": "AA", "ɔ": "AO", "ɔː": "AO", "o": "OW", "oʊ": "OW",
    "oː": "OW", "ʊ": "UH", "u": "UW", "uː": "UW", "ʌ": "AH", "ə": "AH", "ɐ": "AH", "ɜ": "ER",
    "ɜː": "ER", "ɚ": "ER", "aɪ": "AY", "aʊ": "AW", "ɔɪ": "OY", "oɪ": "OY",
    "əl": "AH L", "iə": "IY AH", "ɑːɹ": "AA R", "ɔːɹ": "AO R", "oːɹ": "AO R", "ɛɹ": "EH R",
    "ɪɹ": "IH R", "ʊɹ": "UH R", "aɪɚ": "AY ER", "aɪə": "AY AH", "ju": "Y UW",
    "p": "P", "b": "B", "t": "T", "d": "D", "k": "K", "ɡ": "G", "f": "F", "v": "V",
    "θ": "TH", "ð": "DH", "s": "S", "z": "Z", "ʃ": "SH", "ʒ": "ZH", "h": "HH", "tʃ": "CH",
    "dʒ": "JH", "m": "M", "n": "N", "n̩": "N", "ŋ": "NG", "l": "L", "ɫ": "L", "l̩": "L",
    "ɹ": "R", "r": "R", "w": "W", "j": "Y",
    "ɾ": "DX", "ʔ": "DX",  # flap / glottal stop: an allowed realization of T or D
}
REDUCIBLE = {"AH", "IH", "EH", "UH", "IY", "UW"}  # unstressed vowels that may surface as a schwa


def same(ref: str, hyp: str) -> bool:
    """ref carries a stress digit on vowels (AH0); hyp is a bare ARPAbet symbol."""
    base = ref.rstrip("012")
    if base == hyp:
        return True
    if hyp == "DX" and base in ("T", "D"):
        return True
    return ref.endswith("0") and base in REDUCIBLE and hyp in ("AH", "IH")


def align(ref: list[str], hyp: list[str]):
    """Levenshtein alignment with ``same`` as the match test.
    Returns (errors, ops) where ops are (kind, ref_symbol, hyp_symbol)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (not same(ref[i - 1], hyp[j - 1])))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (not same(ref[i - 1], hyp[j - 1])):
            ops.append(("ok" if same(ref[i - 1], hyp[j - 1]) else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return int(d[n, m]), ops[::-1]


_G2P = None


def expected_phonemes(text: str) -> list[str]:
    """ARPAbet (vowels with stress) the neural front end would say for this text."""
    global _G2P
    from speechpiano.neural.symbols import make_g2p, text_to_phrases
    if _G2P is None:
        _G2P = make_g2p(ROOT / "data" / "cmudict" / "cmudict.dict")
    out = []
    for words, _ in text_to_phrases(text, _G2P):
        for _, pron in words:
            out += [p if s < 0 else f"{p}{s}" for p, s in pron]
    return out


class PhonemeRecognizer:
    def __init__(self, model_dir: Path = MODEL_DIR, threads: int = 8):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        torch.set_num_threads(threads)
        self.torch = torch
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()
        vocab = json.loads((Path(model_dir) / "vocab.json").read_text(encoding="utf-8"))
        self.id_to_token = {i: t for t, i in vocab.items()}
        self.pad = self.model.config.pad_token_id
        allowed = torch.zeros(len(vocab), dtype=torch.bool)
        for tok, i in vocab.items():
            allowed[i] = tok in IPA_TO_ARPA or i == self.pad
        self.allowed = allowed

    def __call__(self, audio_16k: np.ndarray) -> list[str]:
        torch = self.torch
        x = self.fe(audio_16k, sampling_rate=16000, return_tensors="pt").input_values
        with torch.no_grad():
            logits = self.model(x).logits[0]
        logits[:, ~self.allowed] = -float("inf")
        out, prev = [], None
        for i in logits.argmax(-1).tolist():
            if i != prev and i != self.pad:
                out += IPA_TO_ARPA[self.id_to_token[i]].split()
            prev = i
        return out


def _clips(folder: Path):
    """(set, reference text, wav path) for an eval_wer / eval_ceiling output folder."""
    from eval_wer import LJ_WAVS, lj_heldout
    data = json.loads((folder / "results.json").read_text())
    counters = collections.Counter()
    heldout = None
    for r in data["results"]:
        set_name = r.get("set", "lj")
        k = counters[set_name]
        counters[set_name] += 1
        if "id" in r:
            path = folder / f"{r['id']}.wav"
        elif (folder / f"{set_name}_{k:02d}.wav").exists():
            path = folder / f"{set_name}_{k:02d}.wav"
        else:  # --backend real: the original recordings
            heldout = heldout or lj_heldout()
            path = LJ_WAVS / f"{heldout[k][0]}.wav"
        yield set_name, r["ref"], path


def score_folder(rec: PhonemeRecognizer, folder: Path) -> dict:
    from eval_wer import load_16k
    per_set = collections.defaultdict(lambda: [0, 0])
    trouble = collections.Counter()  # errors per expected phoneme
    seen = collections.Counter()
    confusions = collections.defaultdict(collections.Counter)
    details = []
    for set_name, text, path in _clips(folder):
        ref = expected_phonemes(text)
        hyp = rec(load_16k(path))
        errors, ops = align(ref, hyp)
        per_set[set_name][0] += errors
        per_set[set_name][1] += len(ref)
        for kind, r, h in ops:
            if r is not None:
                base = r.rstrip("012")
                seen[base] += 1
                if kind != "ok":
                    trouble[base] += 1
                    confusions[base][h or "-"] += 1
        details.append({"set": set_name, "ref": text, "expected": " ".join(ref), "heard": " ".join(hyp),
                        "errors": errors})
    summary = {s: {"per": e / max(n, 1), "phonemes": n} for s, (e, n) in per_set.items()}
    worst = sorted(((trouble[p] / seen[p], p) for p in trouble if seen[p] >= 8), reverse=True)[:8]
    weak = [{"phoneme": p, "error_rate": round(rate, 3), "seen": seen[p],
             "heard_as": dict(confusions[p].most_common(3))} for rate, p in worst]
    (folder / "phonemes.json").write_text(json.dumps({"summary": summary, "weakest": weak, "results": details},
                                                     indent=1, ensure_ascii=False), encoding="utf-8")
    return {"summary": summary, "weakest": weak}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="output folders of tools/eval_wer.py or eval_ceiling.py")
    args = ap.parse_args()
    rec = PhonemeRecognizer()
    for f in args.folders:
        res = score_folder(rec, Path(f))
        line = "  ".join(f"{s} PER {100 * v['per']:4.1f}%" for s, v in res["summary"].items())
        print(f"{Path(f).name:22s} {line}")
        weak = ", ".join(f"{w['phoneme']} {100 * w['error_rate']:.0f}% (as {'/'.join(w['heard_as'])})"
                         for w in res["weakest"][:5])
        print(f"{'':22s} weakest: {weak}", flush=True)


if __name__ == "__main__":
    main()
