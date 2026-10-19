"""Score a listening-test session against the machine judges on the same audio.

python tools/score_listening.py RESPONSES_DIR_OR_JSON
RESPONSES_DIR: JSON files from the page's "responses" collection (ArtifactData list with
out_dir), or the JSON the page's "Copy results" button produces. Decodes the neutral method
codes with samples/piano_listen/listening_key.json, scores the human transcripts with the
eval_wer word normalizer (words recovered in order, WER), and runs Whisper and wav2vec2 on
every clip of samples/piano_listen/ (cached in samples/piano_listen/machine.json).
Writes samples/piano_listen/results.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_piano import clean, recovered  # noqa: E402
from eval_wer import edit_distance, words  # noqa: E402

import os  # noqa: E402

LISTEN = ROOT / os.environ.get("LISTEN_SET", "samples/piano_listen")
RATING = ["Nothing", "A few words", "Most of it", "All of it"]


def load_trials(src: Path) -> list[dict]:
    if src.is_dir():
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(src.glob("*.json"))]
    data = json.loads(src.read_text(encoding="utf-8"))
    return [{"clip": t["id"], "code": t["code"], **t} for t in data["trials"]]


def machine_scores(key: dict, texts: dict) -> dict:
    cache_path = LISTEN / "machine.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    from faster_whisper import WhisperModel
    from phoneme_eval import PhonemeRecognizer, align, expected_phonemes
    from speechpiano.piano.voice import load_wav
    asr = rec = None
    for cond in key.values():
        for cid, text in texts.items():
            k = f"{cond}/{cid}"
            if k in cache:
                continue
            asr = asr or WhisperModel("medium.en", device="cpu", compute_type="int8",
                                      download_root=str(ROOT / "data" / "whisper"), cpu_threads=6)
            rec = rec or PhonemeRecognizer(threads=6)
            x = load_wav(LISTEN / cond / f"{cid}.wav", 16000)  # recognizers run at 16 kHz
            segs, _ = asr.transcribe(x, beam_size=5, language="en", condition_on_previous_text=False, temperature=0.0)
            hyp = " ".join(s.text.strip() for s in segs)
            ph = expected_phonemes(text)
            cache[k] = {"hyp": hyp, "per_errors": align(ph, rec(x))[0], "phonemes": len(ph)}
            cache_path.write_text(json.dumps(cache, indent=1))
    return cache


def main():
    trials = load_trials(Path(sys.argv[1]))
    key = json.loads((LISTEN / "listening_key.json").read_text())
    texts = {s["id"]: s["text"] for s in json.loads((LISTEN / "sentences.json").read_text(encoding="utf-8"))}
    machine = machine_scores(key, texts)

    out = {}
    print(f"{'method':18s} {'n':>2s}  {'you: words':>12s} {'you: WER':>9s}  {'Whisper same clips':>18s}  "
          f"{'Whisper all 12':>14s}  {'PER all 12':>10s}  ratings after reveal")
    for code, cond in key.items():
        rows = [t for t in trials if t["code"] == code]
        h_hits = h_err = n_ref = m_hits = 0
        for t in rows:
            ref, hyp = words(texts[t["clip"]]), clean(t["typed"])
            h_hits += recovered(ref, hyp)
            h_err += edit_distance(ref, hyp)
            n_ref += len(ref)
            m_hits += recovered(ref, clean(machine[f"{cond}/{t['clip']}"]["hyp"]))
        all_ref = sum(len(words(t)) for t in texts.values())
        all_hits = sum(recovered(words(texts[c]), clean(machine[f"{cond}/{c}"]["hyp"])) for c in texts)
        per = sum(machine[f"{cond}/{c}"]["per_errors"] for c in texts) / sum(machine[f"{cond}/{c}"]["phonemes"] for c in texts)
        ratings = [RATING[t["rating"]] for t in rows if t.get("rating") is not None]
        out[cond] = {"code": code, "sentences": len(rows), "human_recovered": h_hits / n_ref, "human_wer": h_err / n_ref,
                     "whisper_recovered_same": m_hits / n_ref, "whisper_recovered_all": all_hits / all_ref,
                     "per_all": per, "plays": [t["plays"] for t in rows], "ratings": ratings}
        s = out[cond]
        print(f"{cond:18s} {len(rows):2d}  {h_hits:3d}/{n_ref:<3d} {100 * s['human_recovered']:4.0f}% {100 * s['human_wer']:8.0f}%  "
              f"{100 * s['whisper_recovered_same']:17.0f}%  {100 * s['whisper_recovered_all']:13.0f}%  {100 * per:9.1f}%  "
              f"{', '.join(ratings)}")
    (LISTEN / "results.json").write_text(json.dumps({"trials": trials, "summary": out}, indent=1))


if __name__ == "__main__":
    main()
