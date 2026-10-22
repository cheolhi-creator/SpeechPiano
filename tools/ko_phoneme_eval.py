"""Korean phoneme-level intelligibility.

Default recognizer: the Korean phone model fine-tuned on Zeroth-Korean
(tools/asr_ko/train_phone_ctc.py, data/ko/wav2vec2-phone), scored on the full phone set
including the tense series. Without it, the coarse fallback below is used.

Coarse fallback: the local recognizer (data/wav2vec2/lv60-espeak, see phoneme_eval.py) has Korean's
aspirated stops but no tense ones, no ɰ and no unreleased finals, so both sides are
mapped to coarse classes: lax and tense merge (k, kk -> K), aspirated stays apart
(kh -> KH), ɾ/l merge, finals score as their stop. It still catches what Whisper
repairs from context: missed nasalization (국물 said 국물, not 궁물), liaison,
palatalization, ㅎ aspiration and vowel quality. On real KSS speech it still gives
~41% PER (ㅡ and ㅓ are almost always misheard), so treat its numbers as relative.

python tools/ko_phoneme_eval.py samples/ko/real samples/ko/neural
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from phoneme_eval import MODEL_DIR  # noqa: E402

FINE_MODEL_DIR = ROOT / "data" / "ko" / "wav2vec2-phone"

# Korean phone (speechpiano.ko.phones) -> coarse class. ɰ is dropped: the model has none.
KO_TO_CLASS = {
    "p": "P", "pp": "P", "p_": "P", "ph": "PH", "t": "T", "tt": "T", "t_": "T", "th": "TH",
    "k": "K", "kk": "K", "k_": "K", "kh": "KH", "c": "C", "cc": "C", "ch": "CH",
    "s": "S", "ss": "S", "h": "H", "m": "M", "n": "N", "ng": "NG", "l": "L", "r": "L",
    "j": "J", "w": "W", "wg": None,
    "i": "I", "e": "E", "a": "A", "eo": "EO", "o": "O", "u": "U", "eu": "EU",
}
# espeak IPA token -> coarse class(es). Other tokens are masked out at decoding.
IPA_TO_CLASS = {
    "p": "P", "b": "P", "pː": "P", "pʰ": "PH", "t": "T", "d": "T", "tː": "T", "tʰ": "TH",
    "k": "K", "ɡ": "K", "kː": "K", "kʰ": "KH", "tɕ": "C", "dʑ": "C", "tʃ": "C", "dʒ": "C",
    "tʃʰ": "CH", "s": "S", "ɕ": "S", "ʃ": "S", "h": "H", "m": "M", "n": "N", "ŋ": "NG",
    "l": "L", "ɾ": "L", "r": "L", "ɭ": "L", "j": "J", "w": "W",
    "i": "I", "iː": "I", "e": "E", "eː": "E", "ɛ": "E", "a": "A", "aː": "A", "ɐ": "A",
    "ʌ": "EO", "ə": "EO", "o": "O", "oː": "O", "u": "U", "uː": "U", "ɯ": "EU", "ɨ": "EU",
    "ja": "J A", "ju": "J U", "y": "W I", "ø": "W E",
}
def same(ref: str, hyp: str) -> bool:
    # Voiced [b d ɡ dʑ] (lax stops between vowels) already map to P T K C; a lax
    # affricate between vowels may also be heard as the fricative ʑ/ɕ.
    return ref == hyp or (ref == "C" and hyp == "S")


def align(ref: list[str], hyp: list[str]):
    """Levenshtein alignment with ``same`` as the match test, as in phoneme_eval.align.
    Returns (errors, ops) where ops are (kind, ref_symbol, hyp_symbol)."""
    import numpy as np
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (not same(ref[i - 1], hyp[j - 1])))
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


def expected_phones(text: str) -> list[str]:
    from speechpiano.ko import text_to_phrases
    return [p for words, _ in text_to_phrases(text) for _, pron in words for p, _ in pron]


class KoPhoneRecognizer:
    """The fine-tuned Korean phone model: emits speechpiano.ko phone names."""
    fine = True

    def __init__(self, model_dir: Path = FINE_MODEL_DIR, threads: int = 8):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        torch.set_num_threads(threads)
        self.torch = torch
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()
        vocab = json.loads((Path(model_dir) / "vocab.json").read_text(encoding="utf-8"))
        self.id_to_phone = {i: p for p, i in vocab.items()}

    def __call__(self, audio_16k) -> list[str]:
        x = self.fe(audio_16k, sampling_rate=16000, return_tensors="pt").input_values
        with self.torch.no_grad():
            ids = self.model(x).logits[0].argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != 0:
                out.append(self.id_to_phone[i])
            prev = i
        return out


def expected_classes(text: str) -> list[str]:
    from speechpiano.ko import text_to_phrases
    out = []
    for words, _ in text_to_phrases(text):
        for _, pron in words:
            out += [c for p, _ in pron if (c := KO_TO_CLASS[p])]
    return out


class KoPhonemeRecognizer:
    fine = False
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
            allowed[i] = tok in IPA_TO_CLASS or i == self.pad
        self.allowed = allowed

    def __call__(self, audio_16k) -> list[str]:
        torch = self.torch
        x = self.fe(audio_16k, sampling_rate=16000, return_tensors="pt").input_values
        with torch.no_grad():
            logits = self.model(x).logits[0]
        logits[:, ~self.allowed] = -float("inf")
        out, prev = [], None
        for i in logits.argmax(-1).tolist():
            if i != prev and i != self.pad:
                out += IPA_TO_CLASS[self.id_to_token[i]].split()
            prev = i
        return out


def score_folder(rec, folder: Path) -> dict:
    """Rescore an eval_ko.py output folder (its results.json lists each wav)."""
    from eval_ko import load_16k
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    per_set = collections.defaultdict(lambda: [0, 0])
    trouble, seen = collections.Counter(), collections.Counter()
    confusions = collections.defaultdict(collections.Counter)
    details = []
    for r in data["results"]:
        ref = expected_phones(r["ref"]) if getattr(rec, "fine", False) else expected_classes(r["ref"])
        hyp = rec(load_16k(Path(r["wav"])))
        errors, ops = align(ref, hyp)
        per_set[r["set"]][0] += errors
        per_set[r["set"]][1] += len(ref)
        for kind, a, b in ops:
            if a is not None:
                seen[a] += 1
                if kind != "ok":
                    trouble[a] += 1
                    confusions[a][b or "-"] += 1
        details.append({"set": r["set"], "ref": r["ref"], "expected": " ".join(ref),
                        "heard": " ".join(hyp), "errors": errors})
    summary = {s: {"per": e / max(n, 1), "phonemes": n} for s, (e, n) in per_set.items()}
    worst = sorted(((trouble[p] / seen[p], p) for p in trouble if seen[p] >= 8), reverse=True)[:8]
    weak = [{"phoneme": p, "error_rate": round(rate, 3), "seen": seen[p],
             "heard_as": dict(confusions[p].most_common(3))} for rate, p in worst]
    (folder / "phonemes.json").write_text(
        json.dumps({"summary": summary, "weakest": weak, "results": details},
                   indent=1, ensure_ascii=False), encoding="utf-8")
    return {"summary": summary, "weakest": weak}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="output folders of tools/eval_ko.py")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--coarse", action="store_true", help="use the espeak model even if the Korean one exists")
    args = ap.parse_args()
    if FINE_MODEL_DIR.joinpath("config.json").exists() and not args.coarse:
        rec = KoPhoneRecognizer(threads=args.threads)
    else:
        print("coarse espeak recognizer (fine-tuned Korean model not found or --coarse)")
        rec = KoPhonemeRecognizer(threads=args.threads)
    for f in args.folders:
        res = score_folder(rec, Path(f))
        line = "  ".join(f"{s} PER {100 * v['per']:4.1f}%" for s, v in res["summary"].items())
        print(f"{Path(f).name:22s} {line}")
        weak = ", ".join(f"{w['phoneme']} {100 * w['error_rate']:.0f}% (as {'/'.join(w['heard_as'])})"
                         for w in res["weakest"][:5])
        print(f"{'':22s} weakest: {weak}", flush=True)


if __name__ == "__main__":
    main()
