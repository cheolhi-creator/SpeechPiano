"""Retrain only the duration predictor, from scratch, with early stopping.

Trained jointly with the acoustic model for 100k steps, the duration predictor can
memorize its training clips: the Korean voice ended at duration loss 0.017 on training
clips vs 0.155 held out, and on new text it slides frames between neighbouring tokens
(어제부터: ㅈ 14 -> 1 frame, the next vowel 5 -> 12), which listeners hear as dropped or
doubled consonants. Here the encoder stays frozen, its outputs are computed once, and a
freshly initialized predictor of the same shape (so checkpoints load unchanged) is
trained on them, keeping the step with the lowest held-out loss.

Held-out metrics: duration loss (MSE of log(frames+1)), per-utterance duration
correlation, and "squeezed": consonants predicted at <= 2 frames where the aligner has
>= 4.

SP_LANG=ko python tools/neural/train_duration.py --init data/ko/checkpoints/acoustic_latest.pt
  -> data/ko/checkpoints/acoustic_dur_latest.pt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import CHECKPOINTS, load_utterances, split
from lang import LANG, SYMBOLS
from speechpiano.neural.model import AcousticConfig, AcousticModel, VariancePredictor

if LANG == "ko":
    from speechpiano.ko.phones import PHONES as _PH
    CONSONANT = {i for i, s in enumerate(SYMBOLS) if s in _PH and not _PH[s].is_vowel}
else:
    from speechpiano.phonemes import PHONES as _PH
    CONSONANT = {i for i, s in enumerate(SYMBOLS) if s in _PH and not _PH[s].is_vowel}


_FINALS = {"t_", "k_", "p_"}
_OBSTRUENT_ONSETS = {"p", "pp", "ph", "t", "tt", "th", "k", "kk", "kh", "c", "cc", "ch", "s", "ss"}


def closure_to_next(utts, keep: int = 2) -> int:
    """Move all but ``keep`` frames of an unreleased final onto the following obstruent
    (across one ``sp``). Returns the number of changed places."""
    if LANG != "ko":
        raise SystemExit("--closure-to-next is for the Korean phone set")
    changed = 0
    for u in utts:
        sy = [SYMBOLS[t] for t in u["tokens"]]
        d = u["dur"] = u["dur"].copy()
        for i, s in enumerate(sy):
            if s not in _FINALS:
                continue
            j = i + 2 if i + 2 < len(sy) and sy[i + 1] == "sp" else i + 1
            if j < len(sy) and sy[j] in _OBSTRUENT_ONSETS and d[i] > keep:
                d[j] += d[i] - keep
                d[i] = keep
                changed += 1
    return changed


_STOPS = {"p", "pp", "ph", "t", "tt", "th", "k", "kk", "kh", "c", "cc", "ch"}


def closure_to_stop(utts, min_vowel: int = 2) -> int:
    """For vowel + stop + vowel, put the vowel/stop boundary where the closure starts.

    The closure is the quiet stretch in the low mel bands (0-19). Within the preceding
    vowel's span, the closure onset is the first frame of the final run of frames below
    halfway (in log energy) between the vowel's loud part and the quietest frame between
    the two vowels. Frames from there on move to the stop; the vowel keeps at least
    ``min_vowel`` frames. Returns the number of changed places."""
    if LANG != "ko":
        raise SystemExit("--closure-to-stop is for the Korean phone set")
    from speechpiano.ko.phones import PHONES as KO
    vowels = {s for s, p in KO.items() if p.is_vowel}
    changed = 0
    for u in utts:
        sy = [SYMBOLS[t] for t in u["tokens"]]
        d = u["dur"] = u["dur"].copy()
        e = u["mel"].astype(np.float32)[:20].mean(0)
        b = np.concatenate([[0], np.cumsum(d)])
        for i in range(1, len(sy) - 1):
            if not (sy[i] in _STOPS and sy[i - 1] in vowels and sy[i + 1] in vowels) or d[i - 1] <= min_vowel:
                continue
            a, c, f = b[i - 1], b[i], b[i + 1]
            low = e[a:f].min()
            loud = np.median(e[a:a + max(1, (c - a) // 2)])
            if loud - low < 1.0:  # no clear closure (e.g. a voiced, lenited stop)
                continue
            quiet = e[a:c] < (loud + low) / 2
            if not quiet[-1]:
                continue  # the vowel ends loud: the closure is already in the stop
            k = len(quiet)
            while k > 0 and quiet[k - 1]:
                k -= 1
            k = max(k, min_vowel)
            moved = (c - a) - k
            if moved > 0:
                d[i - 1] -= moved
                d[i] += moved
                b[i] -= moved
                changed += 1
    return changed


@torch.no_grad()
def encode_all(model, utts, dev, batch: int = 64):
    """Frozen encoder outputs per utterance, kept on the CPU as float16."""
    model.eval()
    order = sorted(range(len(utts)), key=lambda i: len(utts[i]["tokens"]))
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        n = max(len(utts[i]["tokens"]) for i in idx)
        tok = torch.zeros(len(idx), n, dtype=torch.long)
        for j, i in enumerate(idx):
            tok[j, : len(utts[i]["tokens"])] = torch.from_numpy(utts[i]["tokens"])
        lens = torch.tensor([len(utts[i]["tokens"]) for i in idx])
        x, _ = model.encode(tok.to(dev), lens.to(dev))
        for j, i in enumerate(idx):
            utts[i]["enc"] = x[j, : lens[j]].half().cpu()


def batch_tensors(utts, idx, dev):
    n = max(len(utts[i]["tokens"]) for i in idx)
    d = utts[idx[0]]["enc"].shape[1]
    x = torch.zeros(len(idx), n, d)
    tgt = torch.zeros(len(idx), n)
    tok = torch.zeros(len(idx), n, dtype=torch.long)
    pad = torch.ones(len(idx), n, dtype=torch.bool)
    for j, i in enumerate(idx):
        m = len(utts[i]["tokens"])
        x[j, :m] = utts[i]["enc"].float()
        tgt[j, :m] = torch.log(torch.from_numpy(utts[i]["dur"]).float() + 1)
        tok[j, :m] = torch.from_numpy(utts[i]["tokens"])
        pad[j, :m] = False
    return x.to(dev), tgt.to(dev), tok, pad.to(dev)


@torch.no_grad()
def validate(pred, val, dev) -> dict:
    pred.eval()
    losses, corrs, squeezed, consonants = [], [], 0, 0
    for k in range(0, len(val), 64):
        idx = list(range(k, min(k + 64, len(val))))
        x, tgt, tok, pad = batch_tensors(val, idx, dev)
        out = pred(x, pad)
        keep = ~pad
        losses.append(F.mse_loss(out[keep], tgt[keep]).item() * keep.sum().item())
        frames = (torch.exp(out) - 1).clamp(min=0).round().cpu().numpy()
        for j, i in enumerate(idx):
            m = len(val[i]["tokens"])
            p, r = frames[j, :m], val[i]["dur"]
            if m > 2 and np.std(p) > 0 and np.std(r) > 0:
                corrs.append(np.corrcoef(p, r)[0, 1])
            cons = np.array([t in CONSONANT for t in val[i]["tokens"]])
            consonants += int(cons.sum())
            squeezed += int(((p <= 2) & (r >= 4) & cons).sum())
    pred.train()
    n = sum(len(u["tokens"]) for u in val)
    return {"loss": sum(losses) / n, "corr": float(np.mean(corrs)), "squeezed": squeezed,
            "consonants": consonants}


def fmt(m: dict) -> str:
    return (f"val loss {m['loss']:.4f}  dur corr {m['corr']:.3f}  "
            f"squeezed {m['squeezed']}/{m['consonants']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="acoustic checkpoint whose predictor is replaced")
    ap.add_argument("--out", default="acoustic_dur")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=8, help="evals without improvement before stopping")
    ap.add_argument("--input-dropout", type=float, default=0.0,
                    help="dropout on the frozen encoder outputs: the encoder carries clip-specific detail "
                         "the predictor can otherwise memorize")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--closure-to-next", action="store_true",
                    help="Korean: give the closure shared by an unreleased final and the next obstruent "
                         "(것 같 = t_ sp kk) to the next consonant, leaving the final 2 frames. The aligner "
                         "splits it both ways (in 것 같 the final gets 15-20+ frames 75%% of the time, 3-4 "
                         "the rest); listeners heard the final-heavy split as a hasty, clipped consonant")
    ap.add_argument("--closure-to-stop", action="store_true",
                    help="Korean: for vowel + stop/affricate + vowel, move the stop's closure (the quiet "
                         "frames, found in the mel) from the end of the preceding vowel into the stop. The "
                         "aligner leaves the closure in the vowel about half the time, so the model learned "
                         "long vowels and short stops (같았다 heard as 가았다)")
    ap.add_argument("--full", action="store_true",
                    help="train a fresh embedding + encoder + duration predictor (no decoder) instead of "
                         "a predictor on the frozen encoder; saved as a duration model for "
                         "combine_duration_model.py")
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.manual_seed(0)

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    config = AcousticConfig(**ck["config"])
    if getattr(config, "dur_from", "encoder") != "encoder" or config.bert_dim:
        raise SystemExit("this script retrains the encoder-fed predictor of a model without BERT features")
    model = AcousticModel(config)
    model.load_state_dict(ck["model"])
    model.to(dev)

    utts, _ = load_utterances(with_durations=True)
    if args.closure_to_next:
        print(f"closure moved to the next consonant in {closure_to_next(utts)} places", flush=True)
    if args.closure_to_stop:
        print(f"closure moved from the vowel into the stop in {closure_to_stop(utts)} places", flush=True)
    train, val = split(utts)
    t0 = time.time()
    if args.full:
        return train_full(args, ck, config, train, val, dev, t0)
    encode_all(model, utts, dev)
    print(f"train {len(train)}  val {len(val)}; encoded in {time.time() - t0:.0f}s", flush=True)

    old = model.duration_predictor
    print(f"starting model  {fmt(validate(old, val, dev))}", flush=True)
    pred = VariancePredictor(config).to(dev)
    opt = torch.optim.AdamW(pred.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))
    best, best_state, since, step = None, None, 0, 0
    rng = np.random.default_rng(0)
    log = open(CHECKPOINTS / f"{args.out}_log.txt", "w")
    pred.train()
    while step < args.steps and since < args.patience:
        order = rng.permutation(len(train))
        for k in range(0, len(order) - args.batch + 1, args.batch):
            x, tgt, _, pad = batch_tensors(train, order[k:k + args.batch].tolist(), dev)
            keep = ~pad
            x = F.dropout(x, args.input_dropout, training=True) if args.input_dropout else x
            loss = F.mse_loss(pred(x, pad)[keep], tgt[keep])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % args.eval_every == 0:
                m = validate(pred, val, dev)
                line = f"step {step} train loss {loss.item():.4f}  {fmt(m)}  ({time.time() - t0:.0f}s)"
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                if best is None or m["loss"] < best["loss"]:
                    best, since = {**m, "step": step}, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in pred.state_dict().items()}
                else:
                    since += 1
                if since >= args.patience or step >= args.steps:
                    break
    print(f"best: step {best['step']}  {fmt(best)}", flush=True)
    state = {k: v for k, v in ck["model"].items() if not k.startswith("duration_predictor.")}
    state.update({f"duration_predictor.{k}": v for k, v in best_state.items()})
    out = CHECKPOINTS / f"{args.out}_latest.pt"
    torch.save({**{k: v for k, v in ck.items() if k not in ("opt", "sched")}, "model": state,
                "init": str(args.init), "duration_retrained": best}, out)
    print(f"saved {out}", flush=True)


def tokens_batch(utts, idx, dev):
    n = max(len(utts[i]["tokens"]) for i in idx)
    tok = torch.zeros(len(idx), n, dtype=torch.long)
    tgt = torch.zeros(len(idx), n)
    for j, i in enumerate(idx):
        m = len(utts[i]["tokens"])
        tok[j, :m] = torch.from_numpy(utts[i]["tokens"])
        tgt[j, :m] = torch.log(torch.from_numpy(utts[i]["dur"]).float() + 1)
    lens = torch.tensor([len(utts[i]["tokens"]) for i in idx])
    return tok.to(dev), lens.to(dev), tgt.to(dev)


@torch.no_grad()
def validate_full(model, val, dev) -> dict:
    model.eval()
    for u in val:  # reuse validate() by encoding with the model being trained
        x, _ = model.encode(torch.from_numpy(u["tokens"])[None].to(dev), torch.tensor([len(u["tokens"])], device=dev))
        u["enc"] = x[0].cpu()
    m = validate(model.duration_predictor, val, dev)
    model.train()
    return m


def train_full(args, ck, config, train, val, dev, t0):
    """A standalone duration model: fresh embedding + encoder + duration predictor."""
    model = AcousticModel(config).to(dev)
    params = [p for n, p in model.named_parameters() if n.startswith(("embed.", "encoder.", "duration_predictor."))]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))
    rng = np.random.default_rng(0)
    best, best_state, since, step = None, None, 0, 0
    log = open(CHECKPOINTS / f"{args.out}_log.txt", "w")
    model.train()
    while step < args.steps and since < args.patience:
        order = rng.permutation(len(train))
        for k in range(0, len(order) - args.batch + 1, args.batch):
            tok, lens, tgt = tokens_batch(train, order[k:k + args.batch].tolist(), dev)
            x, pad = model.encode(tok, lens)
            keep = ~pad
            loss = F.mse_loss(model.duration_predictor(x, pad)[keep], tgt[keep])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % args.eval_every == 0:
                m = validate_full(model, val, dev)
                line = f"step {step} train loss {loss.item():.4f}  {fmt(m)}  ({time.time() - t0:.0f}s)"
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                if best is None or m["loss"] < best["loss"]:
                    best, since = {**m, "step": step}, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                                  if k.startswith(("embed.", "encoder.", "duration_predictor."))}
                else:
                    since += 1
                if since >= args.patience or step >= args.steps:
                    break
    print(f"best: step {best['step']}  {fmt(best)}", flush=True)
    out = CHECKPOINTS / f"{args.out}_latest.pt"
    torch.save({"config": config.__dict__, "stats": ck["stats"], "model": best_state, "step": best["step"],
                "duration_only": True, "val": best}, out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
