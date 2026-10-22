"""Korean speaking piano: convert held-out KSS recordings (real speech, female; the neural
voice never trained on them) to piano with the time-aware fit, and score original and
piano with Korean recognizers.

Judges:
  CER       Whisper large-v3 (language="ko", VAD filter on), Hangul-syllable error rate,
            spaces ignored, both sides normalized (tools/eval_ko.score)
  jamo CER  the same at jamo level (more graded when only parts of syllables survive)
  PER       fine-tuned Korean wav2vec2 phone recognizer (tools/ko_phoneme_eval), against
            the pronunciation of the transcript (expected_phones); no language model.
            Skipped (reported as "-") when ko_phoneme_eval has no KoPhoneRecognizer.

Conditions: "original" (the trimmed recording) and fit variants named as in
tools/eval_piano.py: fit-(w|env|harm|cons)<notes/s>[-i<ms>][-c<n>][-k<lowest key>].
Fits run at the fitter's 16 kHz on the recordings with their ~0.5 s silences trimmed to
0.15 s. Rendered clips are kept in samples/piano_ko/<condition>/ and reused, so an
interrupted run resumes; transcripts are cached in samples/piano_ko/results.json.

python tools/eval_piano_ko.py --variants fit-cons2000-k48,fit-cons1000-k48 [--n 12]
python tools/eval_piano_ko.py --rescore     # recompute metrics from the cached transcripts
python tools/eval_piano_ko.py --source neural --speed 0.5 --out samples/piano_ko_tts05 --variants fit-cons250-c4-k48
    # same sentences spoken by the neural Korean voice (KSS speaker) at half speed. By ear the
    # half-speed voice repeats or splits consonants (the model never saw phones held that long)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_ko import score  # noqa: E402
from ko_sentences import kss_heldout  # noqa: E402
from speechpiano.piano import write_midi, write_notes  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402

OUT = ROOT / "samples" / "piano_ko"
SR = 16000


def load_16k(path: Path) -> np.ndarray:
    """16-bit WAV -> mono float32 at 16 kHz (KSS is stereo 44.1 kHz)."""
    import wave
    from scipy.signal import resample_poly
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        x = x.reshape(-1, w.getnchannels()).mean(1)
        sr = w.getframerate()
    g = np.gcd(SR, sr)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def trim(x: np.ndarray, pad: float = 0.15, floor_db: float = -45.0) -> np.ndarray:
    """Cut leading/trailing silence to ``pad`` seconds (10 ms frames below floor_db
    relative to the loudest frame count as silence)."""
    hop = SR // 100
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    db = 10 * np.log10(np.mean(frames ** 2, 1) + 1e-12)
    on = np.flatnonzero(db > db.max() + floor_db)
    a = max(0, on[0] * hop - int(pad * SR))
    b = min(len(x), (on[-1] + 1) * hop + int(pad * SR))
    return x[a:b]


def fitter_kwargs(spec: str) -> dict:
    f = re.fullmatch(r"fit-(w|env|harm|cons)(\d+)(?:-i(\d+))?(?:-c(\d+))?(?:-k(\d+))?", spec)
    if not f:
        raise SystemExit(f"bad variant {spec!r}")
    views = {"w": ("whisper",), "env": ("envelope", "env_delta"),
             "harm": ("envelope", "env_delta", "harmonics"),
             "cons": ("envelope", "env_delta", "harmonics", "shape", "closure", "onset")}[f.group(1)]
    kw = {"notes_per_second": float(f.group(2)), "loss_views": views,
          "min_interval": int(f.group(3) or 0) / 1000,
          "max_strikes_per_frame": int(f.group(4)) if f.group(4) else None}
    if f.group(5):
        kw["keys"] = (int(f.group(5)), 108)
    return kw


def summarize(rows: list[dict], stats: dict) -> dict:
    out = {}
    for cond in dict.fromkeys(r["condition"] for r in rows):
        rs = [r for r in rows if r["condition"] == cond]
        e, n = sum(r["errors"] for r in rs), sum(r["chars"] for r in rs)
        je, jn = sum(r["jamo_errors"] for r in rs), sum(r["jamo"] for r in rs)
        ph = [r for r in rs if r.get("phone_errors") is not None]
        pe, pn = sum(r["phone_errors"] for r in ph), sum(r["phones"] for r in ph)
        out[cond] = {"clips": len(rs), "cer": e / n, "jamo_cer": je / jn, "per": pe / pn if pn else None,
                     "exact": sum(r["errors"] == 0 for r in rs), **stats.get(cond, {})}
    return out


def print_summary(summary: dict) -> None:
    print(f"{'condition':20s} {'notes/s':>7s} {'CER':>6s} {'jamo':>6s} {'PER':>6s} {'exact':>6s}")
    for k, v in summary.items():
        nps = f"{v['notes_per_second']:.0f}" if "notes_per_second" in v else "-"
        per = f"{v['per']:6.1%}" if v["per"] is not None else f"{'-':>6s}"
        print(f"{k:20s} {nps:>7s} {v['cer']:6.1%} {v['jamo_cer']:6.1%} {per} "
              f"{v['exact']:>3d}/{v['clips']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="fit-cons2000-k48,fit-cons1000-k48")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--played", default="",
                    help="comma list of extra conditions to judge as already rendered in samples/piano_ko/<name>/ "
                         "(e.g. tools/midi_playback.py output); nothing is fitted for them")
    ap.add_argument("--source", choices=["kss", "neural"], default="kss",
                    help="kss: the recordings; neural: the same texts spoken by the neural Korean voice")
    ap.add_argument("--speed", type=float, default=1.0, help="neural voice speaking-rate multiplier")
    ap.add_argument("--checkpoint", default="data/ko/checkpoints/acoustic_latest.pt")
    ap.add_argument("--out", default=None, help="results folder (default samples/piano_ko)")
    ap.add_argument("--rescore", action="store_true")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = ROOT / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = OUT / "results.json"
    saved = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {"rows": [], "stats": {}}
    if args.rescore:
        summary = summarize(saved["rows"], saved["stats"])
        res_path.write_text(json.dumps({**saved, "summary": summary}, indent=1, ensure_ascii=False), encoding="utf-8")
        print_summary(summary)
        return

    if args.source == "kss":
        clips = [(Path(p).stem, t, trim(load_16k(Path(p)))) for p, t in kss_heldout(args.n)]
    else:
        from scipy.signal import resample_poly
        from speechpiano.neural import NeuralTTS
        tts = NeuralTTS(checkpoint=ROOT / args.checkpoint, device="cpu")
        g = np.gcd(SR, tts.sample_rate)
        clips = [(Path(p).stem, t, trim(resample_poly(tts.synthesize(t, speed=args.speed), SR // g,
                                                      tts.sample_rate // g).astype(np.float32)))
                 for p, t in kss_heldout(args.n)]
        del tts
    dur = sum(len(x) for _, _, x in clips) / SR
    print(f"{len(clips)} KSS clips, {dur:.1f} s after trimming", flush=True)
    (OUT / "original").mkdir(exist_ok=True)
    for cid, _, x in clips:
        write_wav(OUT / "original" / f"{cid}.wav", x, SR)
    audio = {"original": {cid: x for cid, _, x in clips}}
    stats = dict(saved["stats"])

    # 1. Fit (CPU). Existing renderings are reused.
    from speechpiano.piano import read_notes
    from speechpiano.piano.fit import SAMPLE_RATE as FIT_SR, PianoFitter
    assert FIT_SR == SR
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    t0 = time.time()
    for spec in variants:
        fitter = PianoFitter(threads=args.threads, **fitter_kwargs(spec))
        d = OUT / spec
        d.mkdir(exist_ok=True)
        audio[spec], n_notes, fit_s = {}, 0, 0.0
        for cid, _, x in clips:
            if (d / f"{cid}.wav").exists() and (d / f"{cid}.notes").exists():
                notes = read_notes(d / f"{cid}.notes")
                y = load_16k(d / f"{cid}.wav")
                secs = stats.get(spec, {}).get("fit_seconds", {}).get(cid, 0.0)
            else:
                r = fitter.fit(x)
                notes, secs = r.notes, r.seconds
                y = fitter.synth.render(notes, normalize=0.9)
                write_wav(d / f"{cid}.wav", y, SR)
                write_notes(d / f"{cid}.notes", notes)
                write_midi(d / f"{cid}.mid", notes)
                print(f"  {spec} {cid}: {len(notes)} notes ({secs:.0f}s, total {time.time() - t0:.0f}s)", flush=True)
            audio[spec][cid] = y
            n_notes += len(notes)
            fit_s += secs
            stats.setdefault(spec, {}).setdefault("fit_seconds", {})[cid] = secs
        stats[spec].update(notes_per_second=n_notes / dur, fit_seconds_per_audio_second=fit_s / dur)
        print(f"{spec}: {n_notes / dur:.0f} notes/s", flush=True)

    for name in [v.strip() for v in args.played.split(",") if v.strip()]:
        audio[name] = {cid: load_16k(OUT / name / f"{cid}.wav") for cid, _, _ in clips}
        pb = OUT / name / "playback.json"
        if pb.exists():
            rep = json.loads(pb.read_text())
            n = sum(c["notes"] for c in rep["clips"].values())
            stats[name] = {"notes_per_second": n / dur,
                           "stolen_share": sum(c["stolen"] for c in rep["clips"].values()) / n,
                           "delay_ms_median": float(np.median([c["delay_ms_median"] for c in rep["clips"].values()]))}

    # 2. Judge. Cached rows are reused when the audio was not re-rendered this run.
    done = {(r["condition"], r["id"]) for r in saved["rows"]}
    todo = [(c, cid) for c in audio for cid, _, _ in clips if (c, cid) not in done]
    rows = list(saved["rows"])
    if todo:
        from faster_whisper import WhisperModel
        try:
            from ko_phoneme_eval import KoPhoneRecognizer, align, expected_phones
        except ImportError:
            KoPhoneRecognizer = None
            print("ko_phoneme_eval has no KoPhoneRecognizer: skipping PER", flush=True)
        asr = WhisperModel(args.model, device="cpu", compute_type="int8",
                           download_root=str(ROOT / "data" / "whisper"), cpu_threads=args.threads)
        rec = KoPhoneRecognizer(threads=args.threads) if KoPhoneRecognizer else None
        texts = {cid: t for cid, t, _ in clips}
        for cond, cid in todo:
            x = audio[cond][cid]
            segs, _ = asr.transcribe(x, beam_size=5, language="ko", condition_on_previous_text=False,
                                     temperature=0.0, vad_filter=True)
            hyp = " ".join(s.text.strip() for s in segs)
            row = {"condition": cond, "id": cid, "ref": texts[cid], "hyp": hyp, **score(texts[cid], hyp),
                   "phone_errors": None, "phones": 0}
            if rec:
                ref_ph, hyp_ph = expected_phones(texts[cid]), rec(x)
                row.update(phone_errors=align(ref_ph, hyp_ph)[0], phones=len(ref_ph), phone_hyp=" ".join(hyp_ph))
            rows.append(row)
            print(f"  [{cond}] {cid}: {hyp}", flush=True)
    summary = summarize(rows, stats)
    res_path.write_text(json.dumps({"rows": rows, "stats": stats, "summary": summary}, indent=1,
                                   ensure_ascii=False), encoding="utf-8")
    print()
    print_summary(summary)


if __name__ == "__main__":
    main()
