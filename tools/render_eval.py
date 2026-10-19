"""Render the evaluation sentences used by tools/asr_check.ps1.

python tools/render_eval.py                                   # formant backend
python tools/render_eval.py --backend neural --out samples/eval_neural
python tools/render_eval.py --backend neural --durations rules --pitch rules --out samples/eval_rules
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SENTENCES = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog",
    "Can you hear me",
    "Thank you very much",
    "Good morning how are you today",
    "Seven eight nine ten",
    "Please call me back later",
    "The weather is nice today",
    "I would like a cup of coffee",
    "Where is the train station",
    "This is a test of the speech synthesizer",
    "My name is Peter",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["formant", "neural"], default="formant")
    ap.add_argument("--out", default=str(ROOT / "samples" / "eval"))
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--sr", type=int, default=16000, help="formant backend only")
    ap.add_argument("--pitch", default=None, help="formant: base Hz; neural: learned|rules")
    ap.add_argument("--durations", default="learned", help="neural: learned|rules")
    ap.add_argument("--checkpoint", default=None, help="neural: acoustic checkpoint path")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.backend == "formant":
        from speechpiano import TTS
        tts = TTS(sample_rate=args.sr, rate=args.rate, pitch=float(args.pitch or 110.0))
        save = lambda text, path: tts.save(text, path)  # noqa: E731
    else:
        from speechpiano.neural import NeuralTTS
        kw = {"checkpoint": args.checkpoint} if args.checkpoint else {}
        tts = NeuralTTS(**kw)
        opts = {"durations": args.durations, "pitch": args.pitch or "learned", "speed": args.rate}
        save = lambda text, path: tts.save(text, path, **opts)  # noqa: E731

    for i, s in enumerate(SENTENCES):
        save(s + ".", out / f"{i}.wav")
    (out / "sentences.txt").write_text("\n".join(SENTENCES), encoding="utf-8")
    print(f"rendered {len(SENTENCES)} sentences to {out}")
