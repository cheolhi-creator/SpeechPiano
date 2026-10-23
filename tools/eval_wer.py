"""Intelligibility evaluation: synthesize test sentences, transcribe them with Whisper,
and report word error rate (WER).

Sets:
  normal  everyday sentences
  sus     semantically unpredictable sentences: grammatical nonsense, so the
          recognizer's language model can't guess words from context
  lj      held-out LJSpeech sentences (never trained on); with --backend real these
          are the original recordings, the human ceiling

python tools/eval_wer.py --backend formant
python tools/eval_wer.py --backend neural [--durations rules --pitch rules] [--checkpoint PATH]
python tools/eval_wer.py --backend neural --vocoder nsf [--pitch-shift 8]
python tools/eval_wer.py --backend real --sets lj
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "neural"))

from render_eval import SENTENCES as NORMAL  # noqa: E402
from speechpiano.normalize import normalize  # noqa: E402

SUS = [
    "The green table sang under the happy rain",
    "A small door drinks the loud mountain",
    "Seven yellow chairs walked into the quiet milk",
    "The old river painted a cold window",
    "My brave pencil sleeps behind the warm stone",
    "A heavy cloud reads the short bottle",
    "The tired garden kicked a bright shoe",
    "Her wooden voice swims across the narrow sugar",
    "The angry paper climbed over a soft lamp",
    "A silent horse cooks the early carpet",
    "The empty kitchen laughed at nine blue fish",
    "His purple question jumps beneath the thin road",
]
N_LJ = 12
LJ_WAVS = ROOT / "data" / "ljspeech" / "LJSpeech-1.1" / "wavs"


def lj_heldout() -> list[tuple[str, str]]:
    """(utterance id, text) for the first held-out validation clips."""
    from data import load_manifest, split
    ids = [m["id"] for m in load_manifest()["utterances"]]
    _, val = split([{"id": i} for i in ids])
    want = [u["id"] for u in val[:N_LJ]]
    texts = {}
    with open(ROOT / "data" / "ljspeech" / "LJSpeech-1.1" / "metadata.csv", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            texts[parts[0]] = parts[2] or parts[1]
    return [(i, texts[i]) for i in want]


def words(text: str) -> list[str]:
    """Normalize for scoring the same way the TTS reads text: numbers to words, lowercase,
    no punctuation."""
    out = []
    for phrase in normalize(text.replace("-", " ")):
        out += [w[1:] if w.startswith("#") else w for w in phrase.words]
    return out


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


def load_16k(path: Path) -> np.ndarray:
    from scipy.signal import resample_poly
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        sr = w.getframerate()
    g = np.gcd(16000, sr)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["formant", "neural", "real"], required=True)
    ap.add_argument("--sets", default="normal,sus,lj")
    ap.add_argument("--durations", default="learned")
    ap.add_argument("--pitch", default="learned")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--vocoder", default="hifigan", help="hifigan, nsf or a vocoder checkpoint path")
    ap.add_argument("--pitch-shift", type=float, default=0.0, help="semitones (neural backend)")
    ap.add_argument("--name", default=None, help="output folder name under samples/wer/")
    ap.add_argument("--model", default="medium.en")
    ap.add_argument("--device", default="cpu",
                    help="where the neural voice renders (cpu keeps the GPU free; an empty "
                         "CUDA_VISIBLE_DEVICES does not hide it on this machine)")
    args = ap.parse_args()

    name = args.name or (args.backend if args.backend != "neural" else f"neural_{args.durations}_{args.pitch}")
    if args.backend == "neural" and not args.name:
        name += "" if args.vocoder == "hifigan" else f"_{Path(args.vocoder).stem}"
        name += f"_shift{args.pitch_shift:+g}" if args.pitch_shift else ""
    out = ROOT / "samples" / "wer" / name
    out.mkdir(parents=True, exist_ok=True)

    sets = {"normal": [(None, s) for s in NORMAL], "sus": [(None, s) for s in SUS], "lj": lj_heldout()}
    chosen = [s for s in args.sets.split(",") if s]
    if args.backend == "real":
        chosen = [s for s in chosen if s == "lj"]

    # 1. Render (or point at the real recordings).
    if args.backend == "formant":
        from speechpiano import TTS
        tts = TTS()
        render = lambda text, path: tts.save(text, path)  # noqa: E731
    elif args.backend == "neural":
        from speechpiano.neural import NeuralTTS
        tts = NeuralTTS(**({"checkpoint": args.checkpoint} if args.checkpoint else {}), vocoder=args.vocoder,
                        device=args.device)
        render = lambda text, path: tts.save(text, path, durations=args.durations, pitch=args.pitch,  # noqa: E731
                                             pitch_shift=args.pitch_shift)
    files = {}
    for set_name in chosen:
        for k, (utt_id, text) in enumerate(sets[set_name]):
            if args.backend == "real":
                path = LJ_WAVS / f"{utt_id}.wav"
            else:
                path = out / f"{set_name}_{k:02d}.wav"
                render(text if text.rstrip()[-1:] in ".?!" else text + ".", path)
            files[(set_name, k)] = path
    if args.backend == "neural":
        del tts  # free GPU memory before running the recognizer

    # 2. Transcribe and score.
    from faster_whisper import WhisperModel
    asr = WhisperModel(args.model, device="cpu", compute_type="int8",
                       download_root=str(ROOT / "data" / "whisper"), cpu_threads=8)
    results, summary = [], {}
    t0 = time.time()
    for set_name in chosen:
        errors = n_words = exact = 0
        for k, (_, text) in enumerate(sets[set_name]):
            segs, _ = asr.transcribe(load_16k(files[(set_name, k)]), beam_size=5, language="en",
                                     condition_on_previous_text=False, temperature=0.0)
            hyp_text = " ".join(s.text.strip() for s in segs)
            ref, hyp = words(text), words(hyp_text)
            e = edit_distance(ref, hyp)
            errors += e
            n_words += len(ref)
            exact += e == 0
            results.append({"set": set_name, "ref": text, "hyp": hyp_text, "errors": e, "words": len(ref)})
        summary[set_name] = {"wer": errors / n_words, "exact": exact, "sentences": len(sets[set_name])}

    (out / "results.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    for r in results:
        mark = "ok " if r["errors"] == 0 else f"{r['errors']:>2}e"
        print(f"[{r['set']:6s}] {mark}  {r['hyp']}")
    print(f"\n{name}  (Whisper {args.model}, {time.time() - t0:.0f}s)")
    for set_name, s in summary.items():
        print(f"  {set_name:6s} WER {100 * s['wer']:5.1f}%   exact {s['exact']}/{s['sentences']}")


if __name__ == "__main__":
    main()
