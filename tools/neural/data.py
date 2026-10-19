"""Feature loading and length-bucketed batching shared by the training scripts."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FEATURES = ROOT / "data" / "features"
CHECKPOINTS = ROOT / "data" / "checkpoints"
N_VAL = 64


def load_manifest(features: Path = FEATURES):
    return json.loads((features / "manifest.json").read_text())


def load_utterances(features: Path = FEATURES, with_durations: bool = False):
    man = load_manifest(features)
    utts = []
    for m in man["utterances"]:
        z = np.load(features / f"{m['id']}.npz")
        u = {"id": m["id"], "tokens": z["tokens"].astype(np.int64), "mel": z["mel"], "f0": z["f0"]}
        if with_durations:
            u["dur"] = np.load(features / f"{m['id']}_dur.npy")
        utts.append(u)
    return utts, man["stats"]


def split(utts):
    """Deterministic validation split: every ~200th utterance."""
    val_ids = {u["id"] for u in utts[:: max(1, len(utts) // N_VAL)][:N_VAL]}
    return [u for u in utts if u["id"] not in val_ids], [u for u in utts if u["id"] in val_ids]


def make_batches(utts, max_frames: int, shuffle: bool = True, seed: int | None = None):
    """Group utterances of similar length so batches have little padding."""
    order = sorted(range(len(utts)), key=lambda i: utts[i]["mel"].shape[1])
    batches, cur, cur_max = [], [], 0
    for i in order:
        n = utts[i]["mel"].shape[1]
        if cur and max(cur_max, n) * (len(cur) + 1) > max_frames:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches


def pad_stack(arrays, value=0.0, dtype=torch.float32):
    """Pad a list of arrays along their last axis and stack."""
    n = max(a.shape[-1] for a in arrays)
    out = np.full((len(arrays),) + arrays[0].shape[:-1] + (n,), value, dtype=np.float32)
    for i, a in enumerate(arrays):
        out[i, ..., : a.shape[-1]] = a
    return torch.from_numpy(out).to(dtype)
