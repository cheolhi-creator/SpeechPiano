"""Score each acoustic checkpoint with Whisper as training saves it.

python tools/neural/watch_checkpoints.py

Every new data/checkpoints/acoustic_<step>.pt is rendered and transcribed with
tools/eval_wer.py on the CPU (CUDA hidden), so it never competes with GPU training.
Results are appended to data/checkpoints/wer_by_step.tsv (Whisper word error rate) and
per_by_step.tsv (wav2vec2 phoneme error rate, tools/phoneme_eval.py). Exits once the training
process (acoustic.pid) has ended and every checkpoint has been scored.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "data" / "checkpoints"
TABLE = CK / "wer_by_step.tsv"
PER_TABLE = CK / "per_by_step.tsv"
_RECOGNIZER = None
SETS = ("normal", "sus", "lj")


def training_alive() -> bool:
    pid_file = CK / "acoustic.pid"
    if not pid_file.exists():
        return False
    pid = pid_file.read_text().strip()
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return pid in out


def scored_steps() -> set[int]:
    if not TABLE.exists():
        return set()
    return {int(line.split("\t")[0]) for line in TABLE.read_text().splitlines()[1:] if line.strip()}


def score_phonemes(step: int) -> None:
    """Phoneme error rate for an already-rendered checkpoint folder."""
    global _RECOGNIZER
    sys.path.insert(0, str(ROOT / "tools"))
    from phoneme_eval import PhonemeRecognizer, score_folder
    if _RECOGNIZER is None:
        _RECOGNIZER = PhonemeRecognizer()
    res = score_folder(_RECOGNIZER, ROOT / "samples" / "wer" / f"ckpt_{step:06d}")
    if not PER_TABLE.exists():
        PER_TABLE.write_text("step\t" + "\t".join(f"{s}_per" for s in SETS) + "\tweakest\n")
    weak = ", ".join(f"{w['phoneme']} {100 * w['error_rate']:.0f}%" for w in res["weakest"][:4])
    row = [str(step)] + [f"{100 * res['summary'][s]['per']:.1f}" for s in SETS] + [weak]
    with open(PER_TABLE, "a", encoding="utf-8") as f:
        f.write("\t".join(row) + "\n")
    print("PER\t" + "\t".join(row), flush=True)


def per_steps() -> set[int]:
    if not PER_TABLE.exists():
        return set()
    return {int(line.split("\t")[0]) for line in PER_TABLE.read_text(encoding="utf-8").splitlines()[1:] if line.strip()}


def score(path: Path, step: int) -> None:
    name = f"ckpt_{step:06d}"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "eval_wer.py"), "--backend", "neural",
                           "--checkpoint", str(path), "--name", name],
                          cwd=ROOT, env=env, capture_output=True, text=True)
    results = ROOT / "samples" / "wer" / name / "results.json"
    if proc.returncode != 0 or not results.exists():
        print(f"step {step}: eval failed\n{proc.stderr[-2000:]}", flush=True)
        return
    summary = json.loads(results.read_text())["summary"]
    if not TABLE.exists():
        TABLE.write_text("step\t" + "\t".join(f"{s}_wer\t{s}_exact" for s in SETS) + "\tminutes\n")
    row = [str(step)] + [f"{100 * summary[s]['wer']:.1f}\t{summary[s]['exact']}/{summary[s]['sentences']}"
                         for s in SETS] + [f"{(time.time() - t0) / 60:.1f}"]
    with open(TABLE, "a", encoding="utf-8") as f:
        f.write("\t".join(row) + "\n")
    print("\t".join(row), flush=True)
    try:
        score_phonemes(step)
    except Exception as e:  # a phoneme-scoring problem must not stop WER tracking
        print(f"step {step}: phoneme scoring failed: {e!r}", flush=True)


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the phoneme model runs in this process
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for step in sorted(scored_steps() - per_steps()):  # backfill checkpoints scored before PER existed
        score_phonemes(step)
    while True:
        alive = training_alive()  # check before listing, so no final checkpoint is missed
        done = scored_steps()
        pending = sorted((int(p.stem.split("_")[1]), p) for p in CK.glob("acoustic_[0-9]*.pt"))
        pending = [(s, p) for s, p in pending if s not in done]
        if pending:
            time.sleep(30)  # let the trainer finish writing the file
            step, path = pending[-1] if len(pending) > 2 else pending[0]  # catch up on the newest
            score(path, step)
            continue
        if not alive:
            print("training finished and all checkpoints scored", flush=True)
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
