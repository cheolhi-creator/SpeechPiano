"""Train the unsupervised aligner, then extract per-token durations for every utterance.

python tools/neural/train_aligner.py --steps 8000
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from data import CHECKPOINTS, FEATURES, load_utterances, make_batches, pad_stack
from speechpiano.neural.aligner import Aligner, forward_sum_loss, monotonic_alignment
from speechpiano.neural.symbols import SYMBOLS


def batch_tensors(utts, idx, dev):
    sel = [utts[i] for i in idx]
    tokens = pad_stack([u["tokens"].astype(np.float32) for u in sel], dtype=torch.long).to(dev)
    mel = pad_stack([u["mel"].astype(np.float32) for u in sel], value=np.log(1e-5)).to(dev)
    text_lens = torch.tensor([len(u["tokens"]) for u in sel], device=dev)
    mel_lens = torch.tensor([u["mel"].shape[1] for u in sel], device=dev)
    return tokens, text_lens, mel, mel_lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--max-frames", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--extract-prior", action="store_true", help="keep the diagonal prior when extracting")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    ckpt = CHECKPOINTS / "aligner.pt"

    features = Path(args.features)
    utts, _ = load_utterances(features)
    print(f"{len(utts)} utterances", flush=True)
    model = Aligner(len(SYMBOLS)).to(dev)

    if not args.extract_only:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        step, t0, running = 0, time.time(), []
        while step < args.steps:
            for idx in make_batches(utts, args.max_frames, seed=step):
                tokens, text_lens, mel, mel_lens = batch_tensors(utts, idx, dev)
                loss = forward_sum_loss(model(tokens, text_lens, mel, mel_lens), text_lens, mel_lens)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                running.append(loss.item())
                step += 1
                if step % 200 == 0:
                    print(f"step {step} loss {np.mean(running):.4f} ({time.time() - t0:.0f}s)", flush=True)
                    running = []
                if step % 2000 == 0 or step == args.steps:
                    torch.save(model.state_dict(), ckpt)
                if step >= args.steps:
                    break

    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    model.eval()
    one_frame, confidence = 0, []
    with torch.no_grad():
        for n, u in enumerate(utts):
            tokens, text_lens, mel, mel_lens = batch_tensors(utts, [n], dev)
            # The prior only helps training converge; at extraction it biases every
            # token toward equal length, so it is off by default.
            logprob = model(tokens, text_lens, mel, mel_lens, use_prior=args.extract_prior)[0].cpu().numpy()
            dur = monotonic_alignment(logprob)
            assert dur.sum() == u["mel"].shape[1]
            np.save(features / f"{u['id']}_dur.npy", dur.astype(np.int32))
            one_frame += int((dur[1:-1] == 1).sum())
            path = np.repeat(np.arange(len(dur)), dur)
            # Renormalize per frame: the prior makes rows unnormalized.
            post = logprob - np.logaddexp.reduce(logprob, axis=1, keepdims=True)
            confidence.append(np.exp(post[np.arange(len(path)), path]).mean())
            if n % 2000 == 0:
                print(f"extracted {n}/{len(utts)}", flush=True)
    total = sum(len(u["tokens"]) - 2 for u in utts)
    print(f"done: mean path attention {np.mean(confidence):.3f}, "
          f"1-frame tokens {100 * one_frame / total:.1f}%")


if __name__ == "__main__":
    main()
