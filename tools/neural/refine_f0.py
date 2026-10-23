"""Re-estimate F0 for voices where YIN slips an octave: YIN voicing, WORLD Harvest values.

On the Hi-Fi TTS male reader, YIN's first-dip rule jumps an octave up on 2-4% of voiced
frames (checked against Harvest, pyworld, MIT), and its default voicing threshold marks only
36% of frames voiced (LJSpeech: 49%) because the voice is breathier. Harvest has the right
values but calls ~85% of frames voiced. So: voiced where YIN with a looser voicing threshold
(0.35) says so; the value is Harvest's where Harvest is voiced too, else YIN's. LJSpeech
keeps plain YIN. Harvest runs on the CPU at ~0.27 s per second of audio.

    SP_VOICE=hifi9017 python tools/neural/refine_f0.py            # writes <DATA>/f0_harvest/<id>.npy
    SP_VOICE=hifi9017 python tools/neural/refine_f0.py --merge    # puts them into the feature files

The two steps are split so the aligner (which reads the feature files but not F0) can train
meanwhile. --merge rewrites each .npz with the Harvest track (same length as the mel) and
updates the manifest's pitch statistics.
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lang import CORPUS, DATA, FEATURES  # noqa: E402

HOP, SR = 256, 22050
OUT = DATA / "f0_harvest"


def harvest(utt_id: str) -> str:
    import pyworld
    from speechpiano.neural.audio import yin_f0
    with wave.open(str(CORPUS / "wavs" / f"{utt_id}.wav")) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64) / 32768.0
    n = np.load(FEATURES / f"{utt_id}.npz")["mel"].shape[1]
    h, _ = pyworld.harvest(x, SR, f0_floor=60.0, f0_ceil=500.0, frame_period=1000.0 * HOP / SR)
    h = np.pad(h, (0, max(0, n - len(h))))[:n]  # frame i at i*hop, like the centered mel
    y = yin_f0(x.astype(np.float32), voicing_threshold=0.35)[:n]
    y = np.pad(y, (0, n - len(y)))
    f0 = np.where((y > 0) & (h > 0), h, y)
    np.save(OUT / f"{utt_id}.npy", f0.astype(np.float32))
    return utt_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    man = json.loads((FEATURES / "manifest.json").read_text())
    ids = [u["id"] for u in man["utterances"]]
    if not args.merge:
        OUT.mkdir(parents=True, exist_ok=True)
        todo = [i for i in ids if not (OUT / f"{i}.npy").exists()]  # resumable
        with Pool(args.workers) as pool:
            for n, _ in enumerate(pool.imap_unordered(harvest, todo, chunksize=8)):
                if n % 2000 == 0:
                    print(f"{n}/{len(todo)}", flush=True)
        print(f"harvest done: {len(ids)} files in {OUT}")
        return
    voiced = []
    for n, i in enumerate(ids):
        z = dict(np.load(FEATURES / f"{i}.npz"))
        f0 = np.load(OUT / f"{i}.npy")
        assert len(f0) == z["mel"].shape[1], i
        z["f0"] = f0
        np.savez(FEATURES / f"{i}.npz", **z)
        voiced.append(np.log(f0[f0 > 0]))
        if n % 5000 == 0:
            print(f"merged {n}/{len(ids)}", flush=True)
    lf0 = np.concatenate(voiced)
    man["stats"].update({"lf0_mean": float(lf0.mean()), "lf0_std": float(lf0.std()),
                         "f0_median_hz": float(np.exp(np.median(lf0))), "f0_tracker": "harvest"})
    (FEATURES / "manifest.json").write_text(json.dumps(man))
    print(json.dumps(man["stats"], indent=1))


if __name__ == "__main__":
    main()
