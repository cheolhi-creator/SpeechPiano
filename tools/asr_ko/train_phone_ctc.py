"""Fine-tune wav2vec2 XLS-R (300M) as a Korean phone recognizer, for phoneme-level
evaluation of the Korean voices (tools/ko_phoneme_eval.py).

Data: Zeroth-Korean (CC BY 4.0; ~51 h, 105 speakers, separate test speakers). Targets
are the pronounced phones from speechpiano.ko (rules + connected speech), the same
phone set the Korean voices speak, including the tense series the espeak model lacks.

Fits a GTX 1080 (8 GB, fp32): the convolutional feature encoder and the lower half of
the transformer stay frozen, gradient checkpointing is on, and batches are built by
total audio seconds.

python tools/asr_ko/train_phone_ctc.py --steps 15000
Output: data/ko/wav2vec2-phone/ (Hugging Face format + vocab.json), train_log.txt.
Resumes from data/ko/wav2vec2-phone/train_state.pt.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ZEROTH = ROOT / "data" / "zeroth"
BASE = ROOT / "data" / "wav2vec2" / "xls-r-300m"
OUT = ROOT / "data" / "ko" / "wav2vec2-phone"
SR = 16000


def phone_vocab() -> dict[str, int]:
    from speechpiano.ko.phones import PHONES
    return {"<pad>": 0, **{p: i + 1 for i, p in enumerate(PHONES)}}


def text_to_phones(text: str, g2p) -> list[str]:
    from speechpiano.ko import text_to_phrases
    return [p for words, _ in text_to_phrases(text, g2p) for _, pron in words for p, _ in pron]


def load_split(name: str, g2p, vocab) -> list[dict]:
    """[{path, labels, seconds}] for train_data_01 or test_data_01."""
    import soundfile as sf
    items = []
    for trans in sorted((ZEROTH / name).rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            utt, _, text = line.partition(" ")
            path = trans.parent / f"{utt}.flac"
            phones = text_to_phones(text, g2p)
            if not phones or not path.exists():
                continue
            items.append({"path": str(path), "labels": [vocab[p] for p in phones],
                          "seconds": sf.info(str(path)).duration, "text": text})
    return items


def batches(items, max_seconds: float, seed: int):
    order = sorted(range(len(items)), key=lambda i: items[i]["seconds"])
    out, cur, cur_max = [], [], 0.0
    for i in order:
        s = items[i]["seconds"]
        if cur and max(cur_max, s) * (len(cur) + 1) > max_seconds:
            out.append(cur)
            cur, cur_max = [], 0.0
        cur.append(i)
        cur_max = max(cur_max, s)
    if cur:
        out.append(cur)
    random.Random(seed).shuffle(out)
    return out


def collate(items, idx, fe, device):
    import soundfile as sf
    audio = [sf.read(items[i]["path"], dtype="float32")[0] for i in idx]
    x = fe(audio, sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True)
    n = max(len(items[i]["labels"]) for i in idx)
    labels = torch.full((len(idx), n), -100, dtype=torch.long)
    for k, i in enumerate(idx):
        labels[k, : len(items[i]["labels"])] = torch.tensor(items[i]["labels"])
    return x.input_values.to(device), x.attention_mask.to(device), labels.to(device)


def greedy(logits: torch.Tensor, pad: int = 0) -> list[int]:
    out, prev = [], None
    for i in logits.argmax(-1).tolist():
        if i != prev and i != pad:
            out.append(i)
        prev = i
    return out


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


@torch.no_grad()
def evaluate(model, items, fe, device, limit: int = 200) -> float:
    model.eval()
    errors = total = 0
    for it in items[:limit]:
        x, mask, _ = collate([it], [0], fe, device)
        hyp = greedy(model(x, attention_mask=mask).logits[0])
        errors += edit_distance(it["labels"], hyp)
        total += len(it["labels"])
    model.train()
    return errors / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--max-seconds", type=float, default=50.0, help="audio per batch")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--train-layers", type=int, default=12, help="top transformer layers to fine-tune")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="use only N training clips (smoke test)")
    args = ap.parse_args()

    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    from speechpiano.ko import KoreanG2P
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    vocab = phone_vocab()
    (OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=0), encoding="utf-8")

    g2p = KoreanG2P()
    train = load_split("train_data_01", g2p, vocab)
    test = load_split("test_data_01", g2p, vocab)
    train = [t for t in train if t["seconds"] <= 20.0]
    if args.limit:
        train = train[: args.limit]
    random.Random(0).shuffle(test)
    print(f"train {len(train)} clips {sum(t['seconds'] for t in train) / 3600:.1f} h, test {len(test)}", flush=True)

    fe = Wav2Vec2FeatureExtractor.from_pretrained(BASE)
    model = Wav2Vec2ForCTC.from_pretrained(
        BASE, vocab_size=len(vocab), pad_token_id=0, ctc_loss_reduction="mean", ctc_zero_infinity=True,
        mask_time_prob=0.05, layerdrop=0.0, attention_dropout=0.0, hidden_dropout=0.0,
        feat_proj_dropout=0.0, final_dropout=0.0, ignore_mismatched_sizes=True)
    model.freeze_feature_encoder()
    # Non-reentrant: the frozen lower layers feed activations that don't require grad, and
    # reentrant checkpointing would then silently give the trainable layers no gradients.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = model.wav2vec2.encoder.layers
    for p in model.wav2vec2.parameters():
        p.requires_grad = False
    for layer in layers[len(layers) - args.train_layers:]:
        for p in layer.parameters():
            p.requires_grad = True
    for p in model.wav2vec2.encoder.layer_norm.parameters():
        p.requires_grad = True
    model.to(device).train()
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("lm_head")]
    head = list(model.lm_head.parameters())
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.head_lr}])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.05, 1 - s / args.steps))
    n_train = sum(p.numel() for p in body + head)
    print(f"training {n_train / 1e6:.0f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters",
          flush=True)

    step, best = 0, 1.0
    state = OUT / "train_state.pt"
    if state.exists():
        ck = torch.load(state, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck["best"]
        print(f"resumed at step {step} (best PER {best:.3f})", flush=True)

    log = open(OUT / "train_log.txt", "a")
    t0, running, epoch = time.time(), [], step
    while step < args.steps:
        for k, idx in enumerate(batches(train, args.max_seconds, seed=epoch)):
            x, mask, labels = collate(train, idx, fe, device)
            loss = model(x, attention_mask=mask, labels=labels).loss / args.accum
            loss.backward()
            running.append(loss.item() * args.accum)
            if (k + 1) % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(body + head, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                line = f"step {step} loss {np.mean(running):.3f} lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f}s)"
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                running = []
            if step % args.eval_every == 0 or step == args.steps:
                per = evaluate(model, test, fe, device)
                line = f"step {step} test PER {per:.3f}"
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                if per < best:
                    best = per
                    model.save_pretrained(OUT)
                    fe.save_pretrained(OUT)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "step": step, "best": best}, state)
            if step >= args.steps:
                break
        epoch += 1
    print(f"done: best test PER {best:.3f} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
