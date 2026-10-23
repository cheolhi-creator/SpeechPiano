"""Ground-truth-aligned (GTA) mels: the acoustic model's own output for every LJSpeech
clip, decoded with the real durations and pitch, so each frame lines up with the real
recording. Fine-tuning the vocoder on (GTA mel, real audio) pairs teaches it to undo the
acoustic model's blur, e.g. fricative and burst noise smeared into neighbouring sounds
(the HiFi-GAN paper's fine-tuning step).

python tools/neural/make_gta.py [--checkpoint bert]   -> data/features_gta/<id>.npy (80 x T, float16)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from data import CHECKPOINTS, ROOT, load_utterances
from speechpiano.neural import ACOUSTIC_MODELS
from speechpiano.neural.model import AcousticConfig, AcousticModel
from train_acoustic import batch_tensors, prepare

from lang import DATA  # noqa: E402
OUT = DATA / "features_gta"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="bert", help="name in ACOUSTIC_MODELS or a path")
    args = ap.parse_args()
    path = ACOUSTIC_MODELS.get(args.checkpoint, args.checkpoint)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = AcousticModel(AcousticConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    OUT.mkdir(parents=True, exist_ok=True)

    utts, _ = load_utterances(with_durations=True)
    prepare(utts, ck["stats"])
    t0, err = time.time(), []
    with torch.no_grad():
        for n, u in enumerate(utts):
            b = batch_tensors([u], [0], dev)
            _, mel, _ = model.decode(model.encode(b["tokens"], b["text_lens"])[0], b["dur"], b["pitch"])
            mel = mel[0].cpu().numpy()
            assert mel.shape == u["mel"].shape, (u["id"], mel.shape, u["mel"].shape)
            np.save(OUT / f"{u['id']}.npy", mel.astype(np.float16))
            err.append(np.abs(mel - u["mel"].astype(np.float32)).mean())
            if n % 2000 == 0:
                print(f"{n}/{len(utts)} ({time.time() - t0:.0f}s)", flush=True)
    (OUT / "info.json").write_text(json.dumps({"checkpoint": str(path), "count": len(utts),
                                               "mean_abs_log_mel_error": float(np.mean(err))}))
    print(f"wrote {len(utts)} GTA mels to {OUT}; mean |GTA - real| log-mel {np.mean(err):.3f}")


if __name__ == "__main__":
    main()
