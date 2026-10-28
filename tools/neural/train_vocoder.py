"""Train the NSF-HiFi-GAN vocoder on LJSpeech, starting from the pretrained HiFi-GAN.

python tools/neural/train_vocoder.py --steps 200000          (resumes from latest)

Training pairs are random 32-frame (8192-sample) crops: the log-mel is recomputed from
the audio on the GPU, F0 comes from data/features/*.npz. Half the crops are pitch-shifted
by resampling (-6..+12 semitones; F0 scaled to match), so the vocoder sees pitches far
above LJSpeech's range. The generator starts from the pretrained HiFi-GAN; its pretrained
layers get a lower learning rate than the new source layers, and the fresh
discriminators train alone for the first steps. Most crops get gap-filled continuous F0 (what NeuralTTS
renders from), the rest keep zeros for unvoiced frames.

With --gta DIR (tools/neural/make_gta.py output), a share of crops (--gta-prob) uses the
acoustic model's own teacher-forced mel instead of the one computed from the audio, paired
with the real audio, so the vocoder learns to turn the acoustic model's blur back into
clean speech (HiFi-GAN's fine-tuning step). GTA crops are never pitch-shifted.

Refuses to use the GPU while the acoustic model's training process
(data/checkpoints/acoustic.pid) is alive; pass --device cpu for smoke runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data import CHECKPOINTS, FEATURES, ROOT, load_manifest, split
from speechpiano.neural.audio import HOP, SAMPLE_RATE, interpolate_f0, mel_spectrogram
from speechpiano.neural.gan import (MultiPeriodDiscriminator, MultiScaleDiscriminator, discriminator_loss,
                                    feature_matching_loss, generator_adv_loss, mel_l1_loss)
from speechpiano.neural.nsf_vocoder import NSFHiFiGAN, apply_weight_norm
from speechpiano.wav import write_wav

from lang import CORPUS, SAMPLES  # noqa: E402
WAVS = CORPUS / "wavs"
PRETRAINED = ROOT / "data" / "hifigan" / "generator.ckpt"
SAMPLE_ID = "LJ001-0124"  # reaches 400-430 Hz at 5.68-5.79 s
SEGMENT_FRAMES, MARGIN = 32, 4  # 32-frame crops; 4 frames of context so edge mels are exact


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == SAMPLE_RATE and w.getsampwidth() == 2 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def shift_pitch(audio: np.ndarray, f0: np.ndarray, semitones: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample so playback at the same rate is ``semitones`` higher (formants move
    too). Returns the new audio and its F0 on the new frame grid (0 = unvoiced)."""
    from scipy.signal import resample_poly
    frac = Fraction(2 ** (semitones / 12)).limit_denominator(48)
    ratio = frac.numerator / frac.denominator
    out = resample_poly(audio, frac.denominator, frac.numerator).astype(np.float32)
    src = np.arange(len(out) // HOP + 1) * ratio  # new frame -> old frame position
    voiced = f0 > 0
    if not voiced.any():
        return out, np.zeros(len(src), dtype=np.float32)
    lf = np.interp(src, np.arange(len(f0)), interpolate_f0(f0))
    keep = voiced[np.clip(np.round(src).astype(int), 0, len(f0) - 1)]
    return out, np.where(keep, np.exp(lf) * ratio, 0.0).astype(np.float32)


def fill_f0(f0: np.ndarray) -> np.ndarray:
    """Continuous F0: unvoiced gaps interpolated in log pitch, like NeuralTTS plans."""
    return np.exp(interpolate_f0(f0)).astype(np.float32) if (f0 > 0).any() else f0


def extra_pairs(folder: Path) -> list[tuple[Path, Path]]:
    """(wav, npz) pairs of an extra training set laid out as <folder>/wavs/<stem>.wav + <folder>/<stem>.npz
    (e.g. data/features_shifted: formant-preserving WORLD pitch shifts, npz f0 already scaled)."""
    return [(w, folder / f"{w.stem}.npz") for w in sorted((folder / "wavs").glob("*.wav"))
            if (folder / f"{w.stem}.npz").exists()]


class Segments(Dataset):
    def __init__(self, ids, shift_prob=0.5, shift_range=(-6.0, 12.0), uv_prob=0.3, extra=(), extra_prob=0.0,
                 gta=None, gta_prob=0.0):
        self.ids, self.shift_prob, self.shift_range, self.uv_prob = ids, shift_prob, shift_range, uv_prob
        self.extra, self.extra_prob = list(extra), extra_prob if extra else 0.0
        self.gta, self.gta_prob = (Path(gta) if gta else None), (gta_prob if gta else 0.0)
        self._rng, self._pid = None, None

    def __len__(self):
        return len(self.ids)

    def rng(self):
        if self._pid != os.getpid():  # one generator per worker process
            self._rng = np.random.default_rng(torch.initial_seed() % 2 ** 63)
            self._pid = os.getpid()
        return self._rng

    def __getitem__(self, i):
        rng = self.rng()
        gta_mel = None
        if rng.random() < self.gta_prob:  # the acoustic model's mel for this clip, real audio as target
            utt = self.ids[i]
            audio = read_wav(WAVS / f"{utt}.wav")
            f0 = np.load(FEATURES / f"{utt}.npz")["f0"].astype(np.float32)
            gta_mel = np.load(self.gta / f"{utt}.npy").astype(np.float32)
        elif rng.random() < self.extra_prob:  # an already-shifted clip: no further resampling
            wav, npz = self.extra[int(rng.integers(len(self.extra)))]
            audio, f0 = read_wav(wav), np.load(npz)["f0"].astype(np.float32)
        else:
            utt = self.ids[i]
            audio = read_wav(WAVS / f"{utt}.wav")
            f0 = np.load(FEATURES / f"{utt}.npz")["f0"].astype(np.float32)
            if rng.random() < self.shift_prob:
                audio, f0 = shift_pitch(audio, f0, rng.uniform(*self.shift_range))
        if rng.random() >= self.uv_prob:
            f0 = fill_f0(f0)
        n_frames = len(audio) // HOP + 1
        T, M = SEGMENT_FRAMES, MARGIN
        s = int(rng.integers(0, max(n_frames - T, 0) + 1))
        padded = np.pad(audio, (M * HOP, (T + M) * HOP))
        chunk = padded[s * HOP: (s + T + 2 * M) * HOP]  # frames s-M .. s+T+M of the original
        f0_seg = np.zeros(T, dtype=np.float32)
        part = f0[s: s + T]
        f0_seg[: len(part)] = part
        mel_seg = np.zeros((80, T), dtype=np.float32)
        if gta_mel is not None:
            m = gta_mel[:, s: s + T]
            mel_seg[:, : m.shape[1]] = m
            mel_seg[:, m.shape[1]:] = np.log(1e-5)
        return (torch.from_numpy(chunk.copy()), torch.from_numpy(f0_seg), torch.from_numpy(mel_seg),
                torch.tensor(gta_mel is not None))


def gpu_busy() -> int | None:
    """PID of another training process (acoustic.pid / nsf.pid) that is still running."""
    for name in ("acoustic.pid", "nsf.pid"):
        pid_file = CHECKPOINTS / name
        if not pid_file.exists():
            continue
        pid = int(pid_file.read_text().strip() or 0)
        if pid in (0, os.getpid()):
            continue
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        if f" {pid} " in out and "python" in out.lower():
            return pid
    return None


def copy_synthesis(gen, audio: np.ndarray, f0: np.ndarray, dev) -> np.ndarray:
    """Vocode an utterance from its own mel and (gap-filled) F0."""
    with torch.no_grad():
        mel = mel_spectrogram(torch.from_numpy(audio).to(dev))[None]
        f0 = torch.from_numpy(fill_f0(f0)[: mel.shape[-1]]).to(dev)[None]
        f0 = torch.nn.functional.pad(f0, (0, mel.shape[-1] - f0.shape[-1]), mode="replicate")
        return gen(mel, f0)[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--batch-size", type=int, default=8,
                    help="12 peaks at 6.1 GiB once GAN training starts and spills into shared memory on the "
                         "8 GB card (~9 s/step); 8 peaks at 5.3 GiB (~1.1 s/step)")
    ap.add_argument("--lr", type=float, default=2e-4, help="discriminators and the new source layers")
    ap.add_argument("--lr-pretrained", type=float, default=5e-5,
                    help="generator layers loaded from the pretrained HiFi-GAN; 2e-4 knocks them far "
                         "off the pretrained solution within a few steps")
    ap.add_argument("--g-warmup", type=int, default=2000, help="generator steps of linear LR warmup")
    ap.add_argument("--d-warmup", type=int, default=2000,
                    help="steps that train only the (fresh) discriminators, so their first random "
                         "gradients can't damage the pretrained generator")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--sample-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N utterances (smoke runs)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--checkpoints", default=str(CHECKPOINTS))
    ap.add_argument("--name", default="nsf")
    ap.add_argument("--no-source", action="store_true",
                    help="no harmonic source: plain HiFi-GAN fine-tuned from the pretrained weights")
    ap.add_argument("--envelope", action="store_true",
                    help="condition on the mel's pitch-smoothed envelope only (pitch comes from the F0 source)")
    ap.add_argument("--extra", default=None,
                    help="extra training set folder (<stem>.npz + wavs/<stem>.wav), e.g. data/features_shifted")
    ap.add_argument("--extra-prob", type=float, default=0.2, help="share of training crops drawn from --extra")
    ap.add_argument("--gta", default=None, help="folder of teacher-forced acoustic-model mels (make_gta.py)")
    ap.add_argument("--gta-prob", type=float, default=0.7, help="share of crops that use the GTA mel")
    ap.add_argument("--init", default=None,
                    help="training checkpoint (e.g. data/checkpoints/nsf_latest.pt) whose generator and "
                         "discriminator weights start a new run; optimizer state is not taken")
    args = ap.parse_args()

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda" and (pid := gpu_busy()):
        raise SystemExit(f"another training run (PID {pid}) is using the GPU; wait for it or pass --device cpu")
    # Off: variable shapes made cudnn re-tune constantly (9x slower on the GTX 1080).
    torch.backends.cudnn.benchmark = False
    ck_dir = Path(args.checkpoints)
    ck_dir.mkdir(parents=True, exist_ok=True)
    samples = SAMPLES / args.name
    samples.mkdir(parents=True, exist_ok=True)

    ids = [m["id"] for m in load_manifest()["utterances"] if (WAVS / f"{m['id']}.wav").exists()]
    if args.limit:
        ids = ids[: args.limit]
    train, val = split([{"id": i} for i in ids])
    train, val = [u["id"] for u in train], [u["id"] for u in val][:8]
    print(f"train {len(train)}  val {len(val)}", flush=True)

    gen = NSFHiFiGAN.from_pretrained_hifigan(PRETRAINED, envelope=args.envelope,
                                             n_harmonics=0 if args.no_source else 8)
    n_loaded = len(gen.loaded_keys)
    gen = apply_weight_norm(gen).to(dev)
    mpd, msd = MultiPeriodDiscriminator().to(dev), MultiScaleDiscriminator().to(dev)
    new_layers = ("source.", "noise_convs.")
    opt_g = torch.optim.AdamW(
        [{"params": [p for n, p in gen.named_parameters() if not n.startswith(new_layers)], "lr": args.lr_pretrained},
         {"params": [p for n, p in gen.named_parameters() if n.startswith(new_layers)], "lr": args.lr}],
        betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(msd.parameters()), args.lr, betas=(0.8, 0.99))
    decay = lambda s: 0.999 ** (s / 800)  # noqa: E731  (HiFi-GAN's 0.999 per epoch of ~800 steps)
    # Adam's first steps are sign-sized for every weight, so ramp the generator in gently.
    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lambda s: min(1.0, (s + 1) / args.g_warmup) * decay(s))
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, decay)

    latest = ck_dir / f"{args.name}_latest.pt"
    step = 0
    if latest.exists():
        ck = torch.load(latest, map_location=dev, weights_only=False)
        for obj, key in [(gen, "gen"), (mpd, "mpd"), (msd, "msd"), (opt_g, "opt_g"), (opt_d, "opt_d"),
                         (sched_g, "sched_g"), (sched_d, "sched_d")]:
            obj.load_state_dict(ck[key])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    elif args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        for obj, key in [(gen, "gen"), (mpd, "mpd"), (msd, "msd")]:
            obj.load_state_dict(ck[key])
        print(f"initialized generator and discriminators from {args.init} (its step {ck['step']})", flush=True)
    else:
        print(f"initialized {n_loaded} tensors from {PRETRAINED.name}", flush=True)
    count = lambda m: sum(p.numel() for p in m.parameters()) / 1e6  # noqa: E731
    print(f"generator {count(gen):.2f}M  mpd {count(mpd):.1f}M  msd {count(msd):.1f}M parameters", flush=True)

    def save():
        torch.save({"gen": gen.state_dict(), "mpd": mpd.state_dict(), "msd": msd.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "sched_g": sched_g.state_dict(),
                    "sched_d": sched_d.state_dict(), "step": step}, latest)
        torch.save(gen.export_state(), ck_dir / f"{args.name}_hifigan.pt")

    def validate():
        gen.eval()
        errs = []
        with torch.no_grad():
            for utt in val:
                audio = read_wav(WAVS / f"{utt}.wav")
                y_hat = copy_synthesis(gen, audio, np.load(FEATURES / f"{utt}.npz")["f0"], dev)
                n = min(len(y_hat), len(audio))
                errs.append(mel_l1_loss(torch.from_numpy(y_hat[:n]), torch.from_numpy(audio[:n])).item())
        gen.train()
        return float(np.mean(errs))

    def validate_gta():
        """Vocode the acoustic model's mels of held-out clips; compare with the real audio."""
        gen.eval()
        errs = []
        with torch.no_grad():
            for utt in val:
                audio = read_wav(WAVS / f"{utt}.wav")
                mel = torch.from_numpy(np.load(Path(args.gta) / f"{utt}.npy").astype(np.float32)).to(dev)[None]
                f0 = torch.from_numpy(fill_f0(np.load(FEATURES / f"{utt}.npz")["f0"])[: mel.shape[-1]]).to(dev)[None]
                f0 = torch.nn.functional.pad(f0, (0, mel.shape[-1] - f0.shape[-1]), mode="replicate")
                y_hat = gen(mel, f0)[0].cpu().numpy()
                n = min(len(y_hat), len(audio))
                errs.append(mel_l1_loss(torch.from_numpy(y_hat[:n]), torch.from_numpy(audio[:n])).item())
        gen.train()
        return float(np.mean(errs))

    def render_samples():
        gen.eval()
        audio = read_wav(WAVS / f"{SAMPLE_ID}.wav")
        f0 = np.load(FEATURES / f"{SAMPLE_ID}.npz")["f0"]
        write_wav(samples / f"step{step:06d}_copy.wav", copy_synthesis(gen, audio, f0, dev), SAMPLE_RATE)
        up_audio, up_f0 = shift_pitch(audio, f0, 8.0)
        write_wav(samples / f"step{step:06d}_up8.wav", copy_synthesis(gen, up_audio, up_f0, dev), SAMPLE_RATE)
        gen.train()

    extra = extra_pairs(Path(args.extra)) if args.extra else []
    if args.extra:
        if not extra:
            raise SystemExit(f"no <stem>.wav/<stem>.npz pairs in {args.extra}")
        print(f"extra: {len(extra)} clips from {args.extra}, {args.extra_prob:.0%} of crops", flush=True)
    if args.gta:
        print(f"GTA mels from {args.gta}, {args.gta_prob:.0%} of crops", flush=True)
    loader = DataLoader(Segments(train, extra=extra, extra_prob=args.extra_prob, gta=args.gta, gta_prob=args.gta_prob),
                        batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0,
                        pin_memory=dev.type == "cuda")
    log = open(ck_dir / f"{args.name}_log.txt", "a", encoding="utf-8")
    T, M = SEGMENT_FRAMES, MARGIN
    t0, t_last, running = time.time(), time.time(), []
    while step < args.steps:
        for chunk, f0, gta_mel, is_gta in loader:
            chunk, f0 = chunk.to(dev, non_blocking=True), f0.to(dev, non_blocking=True)
            with torch.no_grad():
                mel = mel_spectrogram(chunk)[:, :, M: M + T]
                if is_gta.any():
                    mel = torch.where(is_gta.to(dev)[:, None, None], gta_mel.to(dev), mel)
            y = chunk[:, M * HOP: (M + T) * HOP][:, None]
            y_hat = gen(mel, f0, padding=0)[:, None]

            # Discriminators.
            fake = y_hat.detach()
            loss_d = discriminator_loss(mpd(y) + msd(y), mpd(fake) + msd(fake))
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()
            sched_d.step()

            # Generator.
            parts = {"d": loss_d.item()}
            if step >= args.d_warmup:
                d_fake = mpd(y_hat) + msd(y_hat)
                with torch.no_grad():
                    d_real = mpd(y) + msd(y)
                adv, fm = generator_adv_loss(d_fake), feature_matching_loss(d_real, d_fake)
                mel_loss = mel_l1_loss(y_hat[:, 0], y[:, 0])
                loss_g = adv + fm + 45 * mel_loss
                opt_g.zero_grad(set_to_none=True)
                loss_g.backward()
                opt_g.step()
                sched_g.step()
                parts.update(adv=adv.item(), fm=fm.item(), mel=mel_loss.item())
            else:
                with torch.no_grad():
                    parts["mel"] = mel_l1_loss(y_hat[:, 0], y[:, 0]).item()
            step += 1
            running.append(parts)

            if step % args.log_every == 0:
                keys = running[-1].keys()
                avg = {k: np.mean([r[k] for r in running if k in r]) for k in keys}
                now = time.time()
                msg = (f"step {step} " + " ".join(f"{k} {v:.4f}" for k, v in avg.items())
                       + f" lr {sched_g.get_last_lr()[-1]:.2e} {(now - t_last) / args.log_every:.3f}s/step"
                       + f" ({now - t0:.0f}s)")
                if dev.type == "cuda":
                    msg += f" mem {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}G"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                running, t_last = [], now
            if step % args.save_every == 0 or step >= args.steps:
                msg = f"VAL step {step} mel {validate():.4f}"
                if args.gta:
                    msg += f" gta_mel {validate_gta():.4f}"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                save()
                if step % args.sample_every == 0 or step >= args.steps:
                    torch.save(gen.export_state(), ck_dir / f"{args.name}_hifigan_{step:06d}.pt")
                    try:
                        render_samples()
                    except Exception as e:  # sampling must never kill training
                        print(f"sample failed: {e!r}", flush=True)
                t_last = time.time()
            if step >= args.steps:
                break
    print(json.dumps({"finished": step}))


if __name__ == "__main__":
    main()
