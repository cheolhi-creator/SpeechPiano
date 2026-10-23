"""Retrain the duration and pitch predictors with DistilBERT word features.

Everything else in the acoustic model is frozen, so rendering quality can't change,
only the predicted durations and pitch. The BERT projection starts at zero, so step 0
reproduces the starting model exactly (the baseline row).

python tools/neural/bert_preprocess.py            # once: data/features_bert/
python tools/neural/train_prosody_bert.py         # -> data/checkpoints/acoustic_bert_latest.pt
python tools/neural/train_prosody_bert.py --no-bert --out acoustic_nobert_control   # control run
python tools/neural/train_prosody_bert.py --init data/checkpoints/acoustic_bert_latest.pt --dur-from bert --out acoustic_bertdur --steps 20000

Validation metrics on the 64 held-out clips: per-utterance correlation of predicted
vs real token pitch and token durations, and the predicted/real pitch range ratio.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from bert_preprocess import load_texts, utterance_words
from data import CHECKPOINTS, ROOT, load_utterances, pad_stack, split
from speechpiano.neural.bert_features import BERT_DIM, expand, token_items
from speechpiano.neural.model import AcousticConfig, AcousticModel, lengths_to_mask
from speechpiano.neural.symbols import SYMBOLS, make_g2p
from train_acoustic import prepare

from lang import DATA, LANG  # noqa: E402
from lang import SYMBOLS as LANG_SYMBOLS  # noqa: E402  (the voice's symbol table)
BERT_FEATURES = DATA / "features_bert"


def attach_bert(utts, words):
    for u in utts:
        syms = [LANG_SYMBOLS[t] for t in u["tokens"]]
        _, index = token_items(syms, words[u["id"]])
        u["bert"] = expand(np.load(BERT_FEATURES / f"{u['id']}.npy").astype(np.float32), index)


def batches(utts, size, shuffle, seed):
    order = sorted(range(len(utts)), key=lambda i: len(utts[i]["tokens"]))
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        np.random.default_rng(seed).shuffle(chunks)
    return chunks


def tensors(utts, idx, dev, use_bert):
    sel = [utts[i] for i in idx]
    tok = pad_stack([u["tokens"].astype(np.float32) for u in sel], dtype=torch.long).to(dev)
    lens = torch.tensor([len(u["tokens"]) for u in sel], device=dev)
    dur = pad_stack([u["dur"].astype(np.float32) for u in sel]).to(dev)
    pit = pad_stack([u["token_pitch"] for u in sel]).to(dev)
    bert = pad_stack([u["bert"].T for u in sel]).transpose(1, 2).to(dev)  # B, T, 768
    if not use_bert:
        bert = torch.zeros_like(bert)
    return tok, lens, dur, pit, bert


def losses(model, b):
    tok, lens, dur, pit, bert = b
    with torch.no_grad():
        x, mask = model.encode(tok, lens)
    keep = ~lengths_to_mask(lens, tok.shape[1])
    log_dur = model.duration_predictor(model.duration_input(x, bert, tok), mask)
    pitch = model.pitch_predictor(model.pitch_input(x, bert, tok), mask)
    return (F.mse_loss(log_dur[keep], torch.log(dur + 1)[keep]), F.mse_loss(pitch[keep], pit[keep]),
            log_dur, pitch, keep)


def validate(model, val, dev, use_bert):
    model.eval()
    dl = pl = 0.0
    pc, rr, dc = [], [], []
    with torch.no_grad():
        for idx in batches(val, 16, False, 0):
            b = tensors(val, idx, dev, use_bert)
            d_loss, p_loss, log_dur, pitch, keep = losses(model, b)
            dl += d_loss.item() * len(idx)
            pl += p_loss.item() * len(idx)
            for j, i in enumerate(idx):
                n = int(keep[j].sum())
                pp, tp = pitch[j, :n].cpu().numpy(), val[i]["token_pitch"][:n]
                pd, td = (torch.exp(log_dur[j, :n]) - 1).cpu().numpy(), val[i]["dur"][:n].astype(float)
                pc.append(np.corrcoef(pp, tp)[0, 1])
                rr.append(pp.std() / tp.std())
                dc.append(np.corrcoef(pd, td)[0, 1])
    model.train()
    n = len(val)
    return {"dur_loss": dl / n, "pitch_loss": pl / n, "pitch_corr": float(np.nanmean(pc)),
            "pitch_range": float(np.nanmean(rr)), "dur_corr": float(np.nanmean(dc))}


def fmt(m):
    return (f"pitch corr {m['pitch_corr']:.3f}  range {m['pitch_range']:.2f}  dur corr {m['dur_corr']:.3f}  "
            f"(losses dur {m['dur_loss']:.4f} pitch {m['pitch_loss']:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(CHECKPOINTS / "acoustic_pitchft_latest.pt"))
    ap.add_argument("--out", default="acoustic_bert")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-bert", action="store_true", help="control: same training, BERT features zeroed")
    ap.add_argument("--pitch-from", choices=["encoder", "bert"], default=None,
                    help="bert: a fresh pitch predictor fed by word features + its own phoneme embedding "
                         "(default: keep the starting model's)")
    ap.add_argument("--dur-from", choices=["encoder", "bert"], default=None,
                    help="bert: train only a fresh duration predictor fed by word features + its own "
                         "phoneme embedding; pitch stays as in the starting model")
    args = ap.parse_args()
    use_bert = not args.no_bert
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    stats = ck["stats"]
    pitch_from = args.pitch_from or ck["config"].get("pitch_from", "encoder")
    dur_from = args.dur_from or ck["config"].get("dur_from", "encoder")
    config = AcousticConfig(**{**ck["config"], "bert_dim": BERT_DIM, "pitch_from": pitch_from, "dur_from": dur_from})
    model = AcousticModel(config)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    new = ("bert_proj", "pitch_token_embed", "pitch_bert_proj", "dur_token_embed", "dur_bert_proj")
    assert not unexpected and all(k.startswith(new) for k in missing), (missing, unexpected)
    if args.dur_from == "bert":  # fresh duration predictor; everything else frozen
        # (dur_token_embed / dur_bert_proj are new; the encoder-fed predictor is replaced
        # after the step-0 baseline below, so that row shows the starting model.)
        fresh_dur = AcousticModel(config).duration_predictor.state_dict()
        trainable_prefixes = ("dur_token_embed", "dur_bert_proj", "duration_predictor")
    elif args.pitch_from == "bert":  # fresh pitch predictor: don't inherit the starting one
        fresh_pitch = AcousticModel(config).pitch_predictor.state_dict()  # applied after the baseline
        trainable_prefixes = ("pitch_token_embed", "pitch_bert_proj", "pitch_predictor")  # durations unchanged
    else:
        trainable_prefixes = ("bert_proj", "duration_predictor", "pitch_predictor")
    model.to(dev)
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(trainable_prefixes)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"training {sum(p.numel() for p in trainable) / 1e6:.2f}M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters; BERT features: {use_bert}", flush=True)

    utts, _ = load_utterances(with_durations=True)
    prepare(utts, stats)
    if LANG == "ko":
        from bert_preprocess_ko import korean_words
        words = korean_words()
    else:
        words = utterance_words(load_texts(), make_g2p(ROOT / "data" / "cmudict" / "cmudict.dict"))
    attach_bert(utts, words)
    train, val = split(utts)
    model.eval()  # dropout off for frozen parts; predictors are switched to train below
    start_pitch_from = ck["config"].get("pitch_from", "encoder")
    if args.dur_from == "bert":
        config.dur_from = "encoder"  # baseline through the starting model's encoder-fed predictor
    elif args.pitch_from == "bert":
        config.pitch_from = start_pitch_from  # likewise for a fresh BERT-fed pitch predictor
    base = validate(model, val, dev, use_bert)
    print(f"step 0 (= starting model)  {fmt(base)}", flush=True)
    if args.dur_from == "bert":
        config.dur_from = "bert"
        model.duration_predictor.load_state_dict(fresh_dur)
    elif args.pitch_from == "bert":
        config.pitch_from = "bert"
        model.pitch_predictor.load_state_dict(fresh_pitch)

    opt = torch.optim.Adam(trainable, lr=args.lr)
    best, step, t0 = None, 0, time.time()
    log = open(CHECKPOINTS / f"{args.out}_log.txt", "w")
    log.write(f"step 0 {fmt(base)}\n")
    while step < args.steps:
        for idx in batches(train, args.batch, True, step):
            model.duration_predictor.train()
            model.pitch_predictor.train()
            d_loss, p_loss, *_ = losses(model, tensors(train, idx, dev, use_bert))
            opt.zero_grad(set_to_none=True)
            (d_loss + p_loss).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            step += 1
            if step % 500 == 0 or step == args.steps:
                m = validate(model, val, dev, use_bert)
                model.eval()
                msg = f"step {step}  {fmt(m)}  ({time.time() - t0:.0f}s)"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                score = m["dur_loss"] + m["pitch_loss"]
                if best is None or score < best[0]:
                    best = (score, step, m)
                    torch.save({"model": model.state_dict(), "config": config.__dict__, "stats": stats,
                                "step": step, "init": str(args.init), "bert_features": use_bert,
                                "val": m, "val_baseline": base, "pitch_scale": ck.get("pitch_scale", 1.0),
                                "duration_scale": ck.get("duration_scale", 1.0)},
                               CHECKPOINTS / f"{args.out}_latest.pt")
            if step >= args.steps:
                break
    print(f"best: step {best[1]}  {fmt(best[2])}")
    print(f"baseline:         {fmt(base)}")


if __name__ == "__main__":
    main()
