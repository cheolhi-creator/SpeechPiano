"""Korean intelligibility evaluation: synthesize the Korean sentence sets, transcribe
them with multilingual Whisper, and report character error rate (CER) over Hangul
syllables (spaces ignored, since Korean spacing is inconsistent) and over jamo.

Both the reference and Whisper's output go through the Korean normalizer, so
"3개" and "세 개" score the same.

python tools/eval_ko.py --backend real --sets kss            # human ceiling
python tools/eval_ko.py --backend neural --checkpoint data/ko/checkpoints/acoustic_latest.pt
python tools/eval_ko.py --backend formant
python tools/eval_ko.py --backend folder --folder samples/ko/<name>   # rescore existing wavs

Runs on the CPU (int8) so it never competes with GPU training.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_wer import edit_distance  # noqa: E402
from ko_sentences import NORMAL, RULES, SUS, kss_heldout  # noqa: E402
from speechpiano.ko import normalize  # noqa: E402
from speechpiano.ko.hangul import decompose, is_syllable  # noqa: E402

SETS = {"normal": NORMAL, "sus": SUS, "rules": RULES}


def load_16k(path: Path):
    """16-bit WAV -> mono float32 at 16 kHz (KSS is stereo 44.1 kHz)."""
    import wave

    import numpy as np
    from scipy.signal import resample_poly
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        x = x.reshape(-1, w.getnchannels()).mean(1)
        sr = w.getframerate()
    g = np.gcd(16000, sr)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)


def syllable_units(text: str) -> list[str]:
    """Normalized Hangul syllables, spaces and punctuation dropped."""
    return [c for p in normalize(text) for w in p.words for c in w if is_syllable(c)]


def jamo_units(text: str) -> list[str]:
    return [j for c in syllable_units(text) for j in decompose(c) if j]


def score(ref: str, hyp: str) -> dict:
    r, h = syllable_units(ref), syllable_units(hyp)
    rj, hj = jamo_units(ref), jamo_units(hyp)
    return {"errors": edit_distance(r, h), "chars": len(r),
            "jamo_errors": edit_distance(rj, hj), "jamo": len(rj)}


def load_sets(chosen: list[str]) -> dict[str, list[tuple[str | None, str]]]:
    out = {}
    for s in chosen:
        out[s] = kss_heldout() if s == "kss" else [(None, t) for t in SETS[s]]
    return out


def make_renderer(args):
    if args.backend == "formant":
        from speechpiano import TTS
        tts = TTS(lang="ko")
        return lambda text, path: tts.save(text, path), None  # noqa: E731
    if args.backend == "neural":
        from speechpiano.neural import NeuralTTS
        kw = {"checkpoint": args.checkpoint} if args.checkpoint else {}
        tts = NeuralTTS(**kw, vocoder=args.vocoder, device=args.device)
        return (lambda text, path: tts.save(text, path, durations=args.durations,  # noqa: E731
                                            pitch=args.pitch)), tts
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["formant", "neural", "real", "folder"], required=True)
    ap.add_argument("--sets", default="normal,sus,rules")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--vocoder", default="nsf_env")
    ap.add_argument("--durations", default="learned")
    ap.add_argument("--pitch", default="learned")
    ap.add_argument("--folder", default=None, help="with --backend folder: wavs named <set>_<k>.wav")
    ap.add_argument("--name", default=None, help="output folder name under samples/ko/")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="synthesis device; cpu keeps the GPU free for training")
    args = ap.parse_args()

    chosen = [s for s in args.sets.split(",") if s]
    if args.backend == "real":
        chosen = ["kss"]
    sets = load_sets(chosen)
    out = Path(args.folder) if args.backend == "folder" else ROOT / "samples" / "ko" / (args.name or args.backend)
    out.mkdir(parents=True, exist_ok=True)

    render, tts = make_renderer(args)
    files = {}
    for set_name in chosen:
        for k, (wav, text) in enumerate(sets[set_name]):
            path = Path(wav) if args.backend == "real" else out / f"{set_name}_{k:02d}.wav"
            if render is not None:
                render(text, path)
            files[(set_name, k)] = path
    del tts  # free GPU memory (if any) before the recognizer

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from faster_whisper import WhisperModel
    asr = WhisperModel(args.model, device="cpu", compute_type="int8",
                       download_root=str(ROOT / "data" / "whisper"), cpu_threads=args.threads)
    results, summary = [], {}
    t0 = time.time()
    for set_name in chosen:
        tot = {"errors": 0, "chars": 0, "jamo_errors": 0, "jamo": 0}
        exact = 0
        for k, (_, text) in enumerate(sets[set_name]):
            # The VAD filter keeps Whisper from filling trailing silence with stock subtitle
            # lines (자막은 설정에서 선택하실 수 있습니다), which it did on real KSS clips.
            segs, _ = asr.transcribe(load_16k(files[(set_name, k)]), beam_size=5, language="ko",
                                     condition_on_previous_text=False, temperature=0.0,
                                     vad_filter=True)
            hyp = " ".join(s.text.strip() for s in segs)
            sc = score(text, hyp)
            for key in tot:
                tot[key] += sc[key]
            exact += sc["errors"] == 0
            results.append({"set": set_name, "k": k, "wav": str(files[(set_name, k)]),
                            "ref": text, "hyp": hyp, **sc})
        summary[set_name] = {"cer": tot["errors"] / max(1, tot["chars"]),
                             "jamo_cer": tot["jamo_errors"] / max(1, tot["jamo"]),
                             "exact": exact, "sentences": len(sets[set_name])}

    (out / "results.json").write_text(
        json.dumps({"summary": summary, "results": results, "model": args.model},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out.name}  (Whisper {args.model}, {time.time() - t0:.0f}s)")
    for set_name, s in summary.items():
        print(f"  {set_name:6s} CER {100 * s['cer']:5.1f}%   jamo CER {100 * s['jamo_cer']:5.1f}%"
              f"   exact {s['exact']}/{s['sentences']}")
    print(f"details: {out / 'results.json'}")


if __name__ == "__main__":
    main()
