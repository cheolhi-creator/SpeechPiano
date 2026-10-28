"""Train the FastSpeech2-style acoustic model on aligned LJSpeech features.

python tools/neural/train_acoustic.py --steps 100000          (resumes from latest)

Fine-tuning on extra data, e.g. formant-preserving pitch-shifted copies
(tools/neural/make_shifted.py), as a separate run that never touches the base model:
python tools/neural/train_acoustic.py --run acoustic_pitchft --init data/checkpoints/acoustic_latest.pt --extra data/features_shifted --val-extra samples/shift_check --lr 1e-4 --steps 25000

A new speaker, starting from the LJSpeech model (text side transfers, decoder adapts):
SP_VOICE=hifi9017 python tools/neural/train_acoustic.py --init data/checkpoints/acoustic_latest.pt --voice-stats --steps 60000
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path

from data import CHECKPOINTS, FEATURES, ROOT, load_utterances, make_batches, pad_stack, split
from speechpiano.neural.audio import interpolate_f0
from speechpiano.neural.model import (AcousticConfig, AcousticModel, expand_token_values,
                                      lengths_to_mask, smooth_frames)
from lang import SAMPLE_TEXT, SAMPLES, SYMBOLS


def prepare(utts, stats, train_predictors: bool = True):
    """Add normalized frame pitch and per-token pitch targets. ``train_predictors=False``
    marks utterances (e.g. pitch-shifted copies) that teach only the decoder: the duration
    and pitch predictors must not learn that text implies an arbitrary pitch offset."""
    for u in utts:
        u["var"] = np.float32(1.0 if train_predictors else 0.0)
        lf0 = interpolate_f0(u["f0"])
        pitch = np.where(lf0 != 0, (lf0 - stats["lf0_mean"]) / stats["lf0_std"], 0.0).astype(np.float32)
        u["pitch"] = pitch
        bounds = np.concatenate([[0], np.cumsum(u["dur"])])
        u["token_pitch"] = np.array([pitch[a:b].mean() if b > a else 0.0
                                     for a, b in zip(bounds[:-1], bounds[1:])], dtype=np.float32)


def batch_tensors(utts, idx, dev):
    sel = [utts[i] for i in idx]
    f = lambda key, **kw: pad_stack([u[key].astype(np.float32) for u in sel], **kw).to(dev)  # noqa: E731
    return {
        "tokens": f("tokens", dtype=torch.long),
        "text_lens": torch.tensor([len(u["tokens"]) for u in sel], device=dev),
        "dur": f("dur", dtype=torch.long),
        "mel": f("mel", value=math.log(1e-5)),
        "mel_lens": torch.tensor([u["mel"].shape[1] for u in sel], device=dev),
        "pitch": f("pitch"),
        "token_pitch": f("token_pitch"),
        "var": torch.tensor([float(u.get("var", 1.0)) for u in sel], device=dev),
    }


# Set from the command line: --decoder-only trains just the decoder side, and --stop-weight
# weights the mel loss up on stop consonants (closure + the 2 release frames after them).
LOSS = {"decoder_only": False, "stop_weight": 1.0, "disc": None, "adv": 0.0, "fm": 0.0, "last": None}
CROP = 64  # frames per discriminator patch (~0.75 s)


class MelDiscriminator(torch.nn.Module):
    """PatchGAN over log-mel crops [B, 80, CROP]: tells real spectrogram texture from the
    decoder's. L1 regression averages unpredictable detail (fricative noise, fine harmonic
    structure) into a blur, which every vocoder renders as buzz or breathiness; the
    adversarial loss pushes the decoder toward realistic texture instead."""

    def __init__(self, ch=32):
        super().__init__()
        sn = torch.nn.utils.parametrizations.spectral_norm
        chans = [1, ch, ch * 2, ch * 4, ch * 4]
        self.convs = torch.nn.ModuleList(
            sn(torch.nn.Conv2d(chans[i], chans[i + 1], (3, 5), stride=(2, 1) if i < 3 else 1, padding=(1, 2)))
            for i in range(4))
        self.out = sn(torch.nn.Conv2d(chans[-1], 1, 3, padding=1))

    def forward(self, mel):
        x, feats = mel[:, None], []
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.2)
            feats.append(x)
        return self.out(x), feats


def crops(mel, target, mel_lens):
    """Matching random CROP-frame windows of generated and real mels (clips long enough)."""
    gen, real = [], []
    for b in range(mel.shape[0]):
        n = int(mel_lens[b])
        if n >= CROP:
            s = np.random.randint(0, n - CROP + 1)
            gen.append(mel[b, :, s:s + CROP]); real.append(target[b, :, s:s + CROP])
    return (torch.stack(gen), torch.stack(real)) if gen else (None, None)


def texture(mel, fmask):
    """Mean absolute frame-to-frame change: how much the spectrogram flickers over time."""
    d = (mel[..., 1:] - mel[..., :-1]).abs() * fmask[..., 1:]
    return d.sum() / (fmask[..., 1:].sum() * mel.shape[1])


STOP_IDS = [i for i, s in enumerate(SYMBOLS) if s in ("B", "D", "G", "P", "T", "K")]
DECODER_PARTS = ("decoder.", "mel_out.", "postnet.", "pitch_embed.")


def frame_weights(b, T):
    tok = expand_token_values(b["tokens"].float(), b["dur"], T)
    stop = torch.zeros_like(tok, dtype=torch.bool)
    for i in STOP_IDS:
        stop |= tok == i
    stop = F.max_pool1d(F.pad(stop.float()[:, None], (2, 0)), 3, stride=1)[:, 0]  # + 2 release frames
    return 1.0 + (LOSS["stop_weight"] - 1.0) * stop[:, None, :]


def compute_losses(model, b, train: bool):
    pitch_in = b["pitch"]
    if train and np.random.rand() < 0.5:
        # Half the time, condition on the phone-level contour the pitch predictor
        # produces at inference, so the decoder handles both kinds of input.
        T = b["mel"].shape[2]
        pitch_in = smooth_frames(expand_token_values(b["token_pitch"], b["dur"], T))
    fmask = ~lengths_to_mask(b["mel_lens"], b["mel"].shape[2])[:, None, :]
    if LOSS["decoder_only"]:  # encoder and predictors frozen: only the mel losses
        with torch.no_grad():
            x, _ = model.encode(b["tokens"], b["text_lens"])
        mel, mel_post, _ = model.decode(x, b["dur"], pitch_in, b["mel"].shape[2])
        w = fmask * frame_weights(b, b["mel"].shape[2])
        mel_loss = ((mel - b["mel"]).abs() * w).sum() / (w.sum() * 80)
        post_loss = ((mel_post - b["mel"]).abs() * w).sum() / (w.sum() * 80)
        total = mel_loss + post_loss
        parts = {"mel": mel_loss.item(), "post": post_loss.item(),
                 "tex": (texture(mel_post, fmask) / texture(b["mel"], fmask)).item()}  # 1.0 = as real
        disc = LOSS["disc"]
        if disc is not None:
            gen, real = crops(mel_post, b["mel"], b["mel_lens"])
            if gen is not None:
                score, f_gen = disc(gen)
                with torch.no_grad():
                    _, f_real = disc(real)
                adv = ((score - 1) ** 2).mean()
                fm = sum((a - r).abs().mean() for a, r in zip(f_gen, f_real)) / len(f_gen)
                total = total + LOSS["adv"] * adv + LOSS["fm"] * fm
                parts.update(adv=adv.item(), fm=fm.item())
                LOSS["last"] = (gen.detach(), real) if train else None
        return total, parts
    mel, mel_post, log_dur_pred, pitch_pred, _ = model(b["tokens"], b["text_lens"], b["dur"], pitch_in,
                                                       max_frames=b["mel"].shape[2])
    tmask = ~lengths_to_mask(b["text_lens"], b["tokens"].shape[1])
    tmask = tmask & (b["var"][:, None] > 0)  # predictor losses only on unshifted utterances
    n = fmask.sum() * 80
    mel_loss = ((mel - b["mel"]).abs() * fmask).sum() / n
    post_loss = ((mel_post - b["mel"]).abs() * fmask).sum() / n
    if tmask.any():
        dur_loss = F.mse_loss(log_dur_pred[tmask], torch.log(b["dur"].float() + 1)[tmask])
        pitch_loss = F.mse_loss(pitch_pred[tmask], b["token_pitch"][tmask])
    else:  # batch made only of shifted copies
        dur_loss = pitch_loss = log_dur_pred.sum() * 0.0
    total = mel_loss + post_loss + dur_loss + pitch_loss
    return total, {"mel": mel_loss.item(), "post": post_loss.item(), "dur": dur_loss.item(),
                   "pitch": pitch_loss.item()}


def noam_lr(step, d_model=256, warmup=4000):
    step = max(step, 1)
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def load_extra(folder: Path):
    """Utterances from a make_shifted.py folder; durations come from the source clip."""
    man = json.loads((folder / "manifest.json").read_text())
    utts = []
    for item in man["items"]:
        z = np.load(folder / f"{item['id']}_s{item['shift']}.npz")
        utts.append({"id": f"{item['id']}_s{item['shift']}", "tokens": z["tokens"].astype(np.int64),
                     "mel": z["mel"], "f0": z["f0"], "dur": np.load(FEATURES / f"{item['id']}_dur.npy")})
    return utts


def render_sample(model, stats, step, dev, run="acoustic", shifts=(0,)):
    from speechpiano.neural import NeuralTTS
    out = SAMPLES / "neural"
    out.mkdir(parents=True, exist_ok=True)
    tts = NeuralTTS(acoustic=model, stats=stats, device=dev, pitch_guard=None)
    prefix = "step" if run == "acoustic" else f"{run}_step"
    for st in shifts:
        suffix = f"_plus{st}" if st else ""
        tts.save(SAMPLE_TEXT, out / f"{prefix}{step:06d}{suffix}.wav", pitch_shift=st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--max-frames", type=int, default=16000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--sample-every", type=int, default=5000)
    ap.add_argument("--run", default="acoustic", help="checkpoint/log name prefix")
    ap.add_argument("--init", default=None, help="start a new run from this checkpoint's weights")
    ap.add_argument("--extra", default=None, help="extra training data folder (make_shifted.py output)")
    ap.add_argument("--val-extra", default=None, help="extra validation folder, reported separately")
    ap.add_argument("--lr", type=float, default=None, help="constant learning rate (default: Noam schedule)")
    ap.add_argument("--decoder-only", action="store_true",
                    help="train only the decoder, mel projection and postnet (e.g. a BERT model's)")
    ap.add_argument("--stop-weight", type=float, default=1.0,
                    help="mel-loss weight on stop consonants and their release frames (decoder-only)")
    ap.add_argument("--adversarial", type=float, default=0.0,
                    help="decoder-only: weight of a mel-patch GAN loss (e.g. 0.05); also adds feature matching")
    ap.add_argument("--voice-stats", action="store_true",
                    help="with --init from another speaker: normalize pitch with this voice's own statistics")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # cudnn.benchmark must stay off: batch shapes vary, and re-tuning every shape made
    # steps 9x slower on a GTX 1080.
    torch.backends.cudnn.benchmark = False
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)

    utts, stats = load_utterances(with_durations=True)
    init = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None
    if init is not None and not args.voice_stats:
        stats = init["stats"]  # keep the pitch normalization the model was trained with
    prepare(utts, stats)
    train, val = split(utts)
    if args.extra:
        extra = load_extra(Path(args.extra))
        prepare(extra, stats, train_predictors=False)
        train = train + extra
    val_extra = []
    if args.val_extra:
        val_extra = load_extra(Path(args.val_extra))
        prepare(val_extra, stats, train_predictors=False)
    print(f"train {len(train)}  val {len(val)}  val_extra {len(val_extra)}", flush=True)

    LOSS.update(decoder_only=args.decoder_only, stop_weight=args.stop_weight)
    if args.adversarial:
        if not args.decoder_only:
            raise SystemExit("--adversarial needs --decoder-only")
        LOSS.update(disc=MelDiscriminator().to(dev), adv=args.adversarial, fm=args.adversarial * 10)
        opt_d = torch.optim.Adam(LOSS["disc"].parameters(), lr=1e-4, betas=(0.5, 0.9))
    config = AcousticConfig(**init["config"]) if init is not None else AcousticConfig(n_symbols=len(SYMBOLS))
    model = AcousticModel(config).to(dev)
    if args.decoder_only:
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(DECODER_PARTS)
    params = [p for p in model.parameters() if p.requires_grad]
    if args.lr is not None:
        opt = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    else:
        opt = torch.optim.Adam(params, lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, noam_lr)
    latest = CHECKPOINTS / f"{args.run}_latest.pt"
    if init is not None and latest.resolve() == Path(args.init).resolve():
        raise SystemExit("--init must differ from this run's own checkpoint; choose another --run")
    step = 0
    if init is not None and not latest.exists():
        model.load_state_dict(init["model"])
        print(f"initialized from {args.init} (its step {init['step']}); fine-tune steps count from 0", flush=True)
    if latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)

    # Voice settings stored with the starting model (pitch/tempo scales etc.) carry over.
    carried = {k: init[k] for k in ("pitch_scale", "duration_scale", "pitch_ceiling", "loudness_smoothing",
                                    "duration_model") if init is not None and k in init}

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "config": config.__dict__, "stats": stats, **carried}, path)

    def set_train():
        model.train()
        if args.decoder_only:  # frozen parts stay without dropout
            model.encoder.eval()
            model.duration_predictor.eval()
            model.pitch_predictor.eval()

    log = open(CHECKPOINTS / f"{args.run}_log.txt", "a")
    t0, running = time.time(), []
    while step < args.steps:
        set_train()
        for idx in make_batches(train, args.max_frames, seed=step):
            loss, parts = compute_losses(model, batch_tensors(train, idx, dev), train=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if LOSS["disc"] is not None and LOSS["last"] is not None:  # discriminator step (LSGAN)
                gen, real = LOSS["last"]
                d_loss = (LOSS["disc"](real)[0] - 1).pow(2).mean() + LOSS["disc"](gen)[0].pow(2).mean()
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()
                parts["d"] = d_loss.item()
                LOSS["last"] = None
            step += 1
            running.append(parts)
            if step % 200 == 0:
                keys = sorted({k for r in running for k in r})
                avg = {k: np.mean([r[k] for r in running if k in r]) for k in keys}
                msg = (f"step {step} " + " ".join(f"{k} {v:.4f}" for k, v in avg.items())
                       + f" lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f}s)")
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                running = []
            if step % args.save_every == 0:
                model.eval()
                with torch.no_grad():
                    vals = [compute_losses(model, batch_tensors(val, i, dev), train=False)[1]
                            for i in make_batches(val, args.max_frames, shuffle=False)]
                vavg = {k: np.mean([v[k] for v in vals if k in v]) for k in sorted({k for v in vals for k in v})}
                msg = f"VAL step {step} " + " ".join(f"{k} {v:.4f}" for k, v in vavg.items())
                if val_extra:
                    with torch.no_grad():
                        vx = [compute_losses(model, batch_tensors(val_extra, i, dev), train=False)[1]
                              for i in make_batches(val_extra, args.max_frames, shuffle=False)]
                    msg += " | VAL_EXTRA " + " ".join(f"{k} {np.mean([v[k] for v in vx]):.4f}" for k in vx[0])
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                save(latest)
                set_train()
            # Checked on its own (not inside the save_every block), so it fires every
            # sample_every steps even when that isn't a multiple of save_every.
            if step % args.sample_every == 0:
                model.eval()
                save(CHECKPOINTS / f"{args.run}_{step:06d}.pt")
                try:
                    render_sample(model, stats, step, dev, args.run, (0, 8) if args.extra else (0,))
                except Exception as e:  # sampling must never kill training
                    print(f"sample failed: {e!r}", flush=True)
                set_train()
            if step >= args.steps:
                break
    save(latest)
    print(json.dumps({"finished": step}))


if __name__ == "__main__":
    main()
