"""Speaking-piano evaluation: convert held-out LJSpeech recordings to piano, transcribe
original and piano audio with Whisper, and compare.

Metrics per condition (over the 12 held-out clips used by eval_wer.py):
  WER-ref   word error rate against the LJSpeech transcript
  WER-asr   word error rate against Whisper's transcript of the original recording
  CER-ref   character error rate against the transcript (more graded than WER when
            only fragments survive)
  recovered share of transcript words that appear, in order, in the recognized text
            (longest common subsequence). Unlike WER it ignores insertions, so
            recognizer hallucinations ("Thanks for watching!") don't swamp it.
  mel-dB    mean absolute log-mel distance to the original (dB; level-matched)

Conditions:
  original           the recording itself (ceiling)
  piano-rRR          baseline converter at RR strikes/s (speechpiano.piano.voice)
  piano-r20-flat     same at 20/s without band weighting
  voc-slot-r20       control: speech mel averaged over the 50 ms strike slots, vocoded by
                     HiFi-GAN. How much the time grid alone costs.
  voc-fit-r20        control: the converter's fitted mix of key spectra, vocoded by
                     HiFi-GAN. How much the 88-key spectral approximation costs, before
                     piano acoustics (attacks, ringing, fixed timbre) enter.
  fit-wNNN           time-aware fit (speechpiano.piano.fit), NNN notes/s budget, matching
                     Whisper's spectrogram view
  fit-envNNN         same, matching band envelopes and their changes (recognition cues)
  fit-harmNNN        envelopes + resolved low harmonics (recognition cues + pitch)
  fit-consNNN        harm + consonant views: spectral shape, closures, onsets
  ...-iMS-cN         with a per-key re-strike interval of MS ms and <= N strikes per 10 ms
  ...-kNN            only keys NN (MIDI) and up, e.g. -k48 = C3 and up

Results are merged into samples/piano_eval/results.json: conditions not re-run are kept,
and the original recordings are transcribed only once.

python tools/eval_piano.py [--variants piano-r20,piano-r20-kl] [--n 12] [--no-controls]
python tools/eval_piano.py --rescore      # recompute metrics from samples/piano_eval/results.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval_wer import LJ_WAVS, edit_distance, lj_heldout, words  # noqa: E402
from speechpiano.piano import write_midi, write_notes  # noqa: E402
from speechpiano.piano.voice import SAMPLE_RATE, VoiceToPiano, load_wav, mel_magnitude  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402

OUT = ROOT / "samples" / "piano_eval"


def clean(text: str) -> list[str]:
    """Whisper text -> scoring words; drops non-speech tags like [Music], (piano), ♪."""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*", " ", text)
    text = re.sub(r"[^A-Za-z0-9$%.,'?!\- ]", " ", text)
    return words(text) if text.strip() else []


def cer(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    r, h = " ".join(ref), " ".join(hyp)
    return edit_distance(list(r), list(h)), len(r)


def recovered(ref: list[str], hyp: list[str]) -> int:
    """Longest common subsequence length: reference words found in order."""
    prev = [0] * (len(hyp) + 1)
    for r in ref:
        cur = [0]
        for j, h in enumerate(hyp):
            cur.append(prev[j] + 1 if r == h else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def summarize(results: list[dict], extra: dict) -> dict:
    """Per-condition metrics from per-clip transcripts."""
    orig = {r["id"]: clean(r["hyp"]) for r in results if r["condition"] == "original"}
    summary = {}
    for name in dict.fromkeys(r["condition"] for r in results):
        rows = [r for r in results if r["condition"] == name]
        e_ref = e_asr = n_ref = n_asr = c_err = c_n = hits = 0
        for r in rows:
            ref, hyp = words(r["ref"]), clean(r["hyp"])
            ce, cn = cer(ref, hyp)
            e_ref += edit_distance(ref, hyp)
            n_ref += len(ref)
            e_asr += edit_distance(orig[r["id"]], hyp)
            n_asr += len(orig[r["id"]])
            c_err, c_n, hits = c_err + ce, c_n + cn, hits + recovered(ref, hyp)
        summary[name] = {"wer_ref": e_ref / n_ref, "wer_asr": e_asr / max(n_asr, 1), "cer_ref": c_err / c_n,
                         "recovered": hits / n_ref, "mel_db": float(np.mean([r["mel_db"] for r in rows])),
                         **extra.get(name, {})}
    return summary


def print_summary(summary: dict) -> None:
    for name, s in summary.items():
        print(f"{name:17s} WER-ref {100 * s['wer_ref']:5.1f}%  WER-asr {100 * s['wer_asr']:5.1f}%  "
              f"CER-ref {100 * s['cer_ref']:5.1f}%  recovered {100 * s['recovered']:5.1f}%  "
              f"mel {s['mel_db']:4.1f} dB", flush=True)


def mel_distance(ref: np.ndarray, test: np.ndarray) -> float:
    a, b = mel_magnitude(ref), mel_magnitude(test)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    b = b * np.sqrt((a ** 2).mean() / max((b ** 2).mean(), 1e-12))
    floor = 1e-3 * a.max()
    da, db = 20 * np.log10(a + floor), 20 * np.log10(b + floor)
    return float(np.abs(da - db).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="piano-r10,piano-r20,piano-r40,piano-r20-flat,piano-r20-kl,piano-r20-is",
                    help="comma list of piano-r<strikes per s>[-flat|-kl|-is] or fit-(w|env|harm)<notes per s>[-i<ms>][-c<n>]")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--model", default="medium.en")
    ap.add_argument("--controls", action=argparse.BooleanOptionalAction, default=True,
                    help="also vocode the slot-averaged and fitted mels with HiFi-GAN")
    ap.add_argument("--rescore", action="store_true", help="only recompute metrics from results.json")
    args = ap.parse_args()

    if args.rescore:
        saved = json.loads((OUT / "results.json").read_text())
        extra = {k: {"notes_per_second": v["notes_per_second"]}
                 for k, v in saved["summary"].items() if "notes_per_second" in v}
        summary = summarize(saved["results"], extra)
        (OUT / "results.json").write_text(json.dumps({"summary": summary, "results": saved["results"]}, indent=1))
        print_summary(summary)
        return

    clips = lj_heldout()[: args.n]
    audio = {cid: load_wav(LJ_WAVS / f"{cid}.wav") for cid, _ in clips}
    conds: dict[str, dict[str, np.ndarray]] = {"original": audio}
    stats: dict[str, dict] = {}

    # 1. Convert.
    t0 = time.time()
    variants, fits = [], []
    for spec in [v.strip() for v in args.variants.split(",") if v.strip()]:
        m = re.fullmatch(r"piano-r([\d.]+)(?:-(flat|kl|is))?", spec)
        f = re.fullmatch(r"fit-(w|env|harm|cons)(\d+)(?:-i(\d+))?(?:-c(\d+))?(?:-k(\d+))?", spec)
        if m:
            opt = m.group(2)
            kw = {"band_weighting": opt != "flat", "beta": {"kl": 1.0, "is": 0.0}.get(opt)}
            variants.append((spec, float(m.group(1)), kw))
        elif f:
            views = {"w": ("whisper",), "env": ("envelope", "env_delta"),
                     "harm": ("envelope", "env_delta", "harmonics"),
                     "cons": ("envelope", "env_delta", "harmonics", "shape", "closure", "onset")}[f.group(1)]
            limits = {"min_interval": int(f.group(3) or 0) / 1000,
                      "max_strikes_per_frame": int(f.group(4)) if f.group(4) else None}
            keys = {"keys": (int(f.group(5)), 108)} if f.group(5) else {}
            fits.append((spec, {"notes_per_second": float(f.group(2)), "loss_views": views, **limits, **keys}))
        else:
            raise SystemExit(f"bad variant {spec!r}")
    vocoder = None
    if args.controls:
        import torch
        from speechpiano.neural.vocoder import HiFiGAN
        vocoder = HiFiGAN.from_checkpoint(ROOT / "data" / "hifigan" / "generator.ckpt", "cpu").eval()

    def vocode(name, cid, mel_slots, conv, n_frames):
        mel = np.repeat(mel_slots / conv.scale, conv.frames_per_slot, 0)[:n_frames]
        with torch.no_grad():
            v = vocoder(torch.from_numpy(np.log(np.maximum(mel, 1e-5)).T[None]).float())[0].numpy()
        conds.setdefault(name, {})[cid] = v
        (OUT / name).mkdir(parents=True, exist_ok=True)
        write_wav(OUT / name / f"{cid}.wav", v, SAMPLE_RATE)

    templates = {}
    for name, rate, kw in variants:
        conv_tool = VoiceToPiano(rate=rate, **kw)
        conv_tool._templates = templates.get(rate)
        conds[name] = {}
        n_notes = 0
        for cid, x in audio.items():
            conv = conv_tool.convert(x)
            y = conv_tool.synth.render(conv.notes)
            conds[name][cid] = y
            n_notes += len(conv.notes)
            d = OUT / name
            d.mkdir(parents=True, exist_ok=True)
            write_wav(d / f"{cid}.wav", y, SAMPLE_RATE)
            write_notes(d / f"{cid}.notes", conv.notes)
            write_midi(d / f"{cid}.mid", conv.notes)
            if vocoder is not None:
                n_frames = len(mel_magnitude(x))
                slot_name = f"voc-slot-r{rate:g}"
                if cid not in conds.get(slot_name, {}):
                    vocode(slot_name, cid, conv.target, conv, n_frames)
                vocode("voc-fit-" + name[len("piano-"):], cid, conv.approx, conv, n_frames)
        templates[rate] = conv_tool.templates()
        dur = sum(len(x) for x in audio.values()) / SAMPLE_RATE
        stats[name] = {"notes_per_second": n_notes / dur}
        print(f"{name}: {n_notes / dur:.0f} notes/s ({time.time() - t0:.0f}s)", flush=True)
    del vocoder

    # Time-aware fits run at Whisper's 16 kHz; their 16 kHz rendering is stored at 22.05 kHz.
    if fits:
        from scipy.signal import resample_poly
        from speechpiano.piano.fit import SAMPLE_RATE as FIT_SR, PianoFitter
    for name, kw in fits:
        fitter = PianoFitter(threads=8, **kw)
        conds[name] = {}
        n_notes, fit_s = 0, 0.0
        for cid, x in audio.items():
            r = fitter.fit(resample_poly(x, 320, 441).astype(np.float32))
            y16 = fitter.synth.render(r.notes, normalize=0.9)
            y = resample_poly(y16, 441, 320).astype(np.float32)[: len(x) + SAMPLE_RATE // 10]
            conds[name][cid] = y
            n_notes += len(r.notes)
            fit_s += r.seconds
            d = OUT / name
            d.mkdir(parents=True, exist_ok=True)
            write_wav(d / f"{cid}.wav", y, SAMPLE_RATE)
            write_notes(d / f"{cid}.notes", r.notes)
            write_midi(d / f"{cid}.mid", r.notes)
            print(f"  {name} {cid}: {len(r.notes)} notes, losses {r.losses} ({r.seconds:.0f}s)", flush=True)
        dur = sum(len(x) for x in audio.values()) / SAMPLE_RATE
        stats[name] = {"notes_per_second": n_notes / dur, "fit_seconds_per_audio_second": fit_s / dur}
        print(f"{name}: {n_notes / dur:.0f} notes/s ({time.time() - t0:.0f}s)", flush=True)

    # 2. Transcribe and score.
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    asr = WhisperModel(args.model, device="cpu", compute_type="int8",
                       download_root=str(ROOT / "data" / "whisper"), cpu_threads=8)

    def transcribe(x: np.ndarray) -> str:
        x16 = resample_poly(x, 320, 441).astype(np.float32)
        segs, _ = asr.transcribe(x16, beam_size=5, language="en", condition_on_previous_text=False,
                                 temperature=0.0)
        return " ".join(s.text.strip() for s in segs)

    old_rows, old_summary = [], {}
    if (OUT / "results.json").exists():
        saved = json.loads((OUT / "results.json").read_text())
        old_rows = [r for r in saved["results"] if r["condition"] not in conds or r["condition"] == "original"]
        old_summary = saved["summary"]
    have_original = {r["id"] for r in old_rows if r["condition"] == "original"} >= {cid for cid, _ in clips}
    if have_original:
        conds.pop("original")
    else:
        old_rows = [r for r in old_rows if r["condition"] != "original"]
    for k, v in old_summary.items():
        if k not in stats and "notes_per_second" in v:
            stats[k] = {kk: vv for kk, vv in v.items() if kk in ("notes_per_second", "fit_seconds_per_audio_second")}

    results = []
    for name, outs in conds.items():
        t1 = time.time()
        for cid, text in clips:
            dist = mel_distance(audio[cid], outs[cid]) if name != "original" else 0.0
            results.append({"condition": name, "id": cid, "ref": text, "hyp": transcribe(outs[cid]), "mel_db": dist})
        print(f"{name}: transcribed ({time.time() - t1:.0f}s)", flush=True)
    results = old_rows + results
    summary = summarize(results, stats)

    (OUT / "results.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print()
    print_summary(summary)
    print()
    for r in results:
        if r["condition"] != "original":
            print(f"[{r['condition']:14s}] {r['id']}  {r['hyp'][:110]}")


if __name__ == "__main__":
    main()
