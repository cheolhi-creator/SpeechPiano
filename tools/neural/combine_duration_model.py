"""Build an acoustic checkpoint whose durations come from another (earlier) checkpoint.

The duration predictor overfits long before the decoder stops improving: for the
Korean voice, held-out duration loss is lowest near step 2k-5k (0.135) and climbs to
0.155 by step 100k, and the 100k model slides frames between neighbouring tokens
(어제부터 heard as "어에부터": ㅈ 14 -> 1 frame). NeuralTTS uses the embedded model's
encoder and duration predictor for durations, and the main model for pitch and sound.

python tools/neural/combine_duration_model.py data/ko/checkpoints/acoustic_latest.pt \
    data/ko/checkpoints/acoustic_005000.pt data/ko/checkpoints/acoustic_default.pt
"""
from __future__ import annotations

import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main", help="checkpoint for sound and pitch")
    ap.add_argument("durations", help="checkpoint whose encoder + duration predictor give durations")
    ap.add_argument("out")
    args = ap.parse_args()
    main_ck = torch.load(args.main, map_location="cpu", weights_only=False)
    dur_ck = torch.load(args.durations, map_location="cpu", weights_only=False)
    if main_ck["stats"] != dur_ck["stats"]:
        raise SystemExit("the two checkpoints come from different training data (stats differ)")
    if dur_ck["config"].get("bert_dim", 0):
        raise SystemExit("the duration checkpoint must not use BERT features")
    keep = ("encoder.", "embed.", "duration_predictor.")
    dur_state = {k: v for k, v in dur_ck["model"].items() if k.startswith(keep)}
    out = {k: v for k, v in main_ck.items() if k not in ("opt", "sched")}
    out["duration_model"] = {"config": dur_ck["config"], "model": dur_state,
                             "source": str(args.durations), "step": dur_ck.get("step")}
    torch.save(out, args.out)
    print(f"wrote {args.out}: sound/pitch from {args.main} (step {main_ck.get('step')}), "
          f"durations from {args.durations} (step {dur_ck.get('step')})")


if __name__ == "__main__":
    main()
