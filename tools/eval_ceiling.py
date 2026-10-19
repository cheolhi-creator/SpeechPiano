"""Vocoder ceiling: real held-out LJSpeech recordings -> mel -> vocoder -> Whisper WER.

Separates vocoder loss from acoustic-model loss: real recordings score ~0.5% WER on
the lj set, so anything above that here is what the vocoder alone costs.

python tools/eval_ceiling.py [--vocoder data/hifigan/generator.ckpt]
python tools/eval_ceiling.py --vocoder nsf            (or an NSF checkpoint path; F0 from data/features)
Runs on the CPU so it never competes with GPU training.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_wer import LJ_WAVS, ROOT, edit_distance, lj_heldout, load_16k, words  # noqa: E402
from speechpiano.neural import VOCODERS  # noqa: E402
from speechpiano.neural.audio import mel_spectrogram  # noqa: E402
from speechpiano.neural.nsf_vocoder import NSFHiFiGAN, is_nsf_checkpoint  # noqa: E402
from speechpiano.neural.vocoder import HiFiGAN  # noqa: E402
from speechpiano.wav import write_wav  # noqa: E402

sys.path.insert(0, str(ROOT / "tools" / "neural"))
from preprocess import read_wav  # noqa: E402
from train_vocoder import FEATURES, fill_f0  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocoder", default=str(ROOT / "data" / "hifigan" / "generator.ckpt"),
                    help="checkpoint path, or hifigan / nsf")
    ap.add_argument("--name", default=None,
                    help="default: vocoded_hifigan, or vocoded_nsf[_env][_<step>] for an NSF checkpoint")
    ap.add_argument("--model", default="medium.en")
    args = ap.parse_args()
    path = Path(VOCODERS.get(args.vocoder, args.vocoder))
    nsf = is_nsf_checkpoint(path)
    name = args.name or ("vocoded_" + path.stem.replace("_hifigan", "") if nsf else "vocoded_hifigan")
    out = ROOT / "samples" / "wer" / name
    out.mkdir(parents=True, exist_ok=True)

    voc = (NSFHiFiGAN if nsf else HiFiGAN).from_checkpoint(path, "cpu")
    clips = lj_heldout()
    with torch.no_grad():
        for utt_id, _ in clips:
            mel = mel_spectrogram(torch.from_numpy(read_wav(LJ_WAVS / f"{utt_id}.wav")))[None]
            if nsf:  # gap-filled F0, as NeuralTTS renders, padded to the mel's length
                f0 = fill_f0(np.load(FEATURES / f"{utt_id}.npz")["f0"])[: mel.shape[-1]]
                f0 = np.pad(f0, (0, mel.shape[-1] - len(f0)), mode="edge")
                audio = voc(mel, torch.from_numpy(f0)[None])
            else:
                audio = voc(mel)
            write_wav(out / f"{utt_id}.wav", audio[0].numpy(), 22050)

    from faster_whisper import WhisperModel
    asr = WhisperModel(args.model, device="cpu", compute_type="int8",
                       download_root=str(ROOT / "data" / "whisper"), cpu_threads=8)
    t0, errors, n_words, exact, results = time.time(), 0, 0, 0, []
    for utt_id, text in clips:
        segs, _ = asr.transcribe(load_16k(out / f"{utt_id}.wav"), beam_size=5, language="en",
                                 condition_on_previous_text=False, temperature=0.0)
        hyp = " ".join(s.text.strip() for s in segs)
        e = edit_distance(words(text), words(hyp))
        errors, n_words, exact = errors + e, n_words + len(words(text)), exact + (e == 0)
        results.append({"id": utt_id, "ref": text, "hyp": hyp, "errors": e})
        print(f"{'ok ' if e == 0 else f'{e:>2}e'}  {hyp}")
    summary = {"lj": {"wer": errors / n_words, "exact": exact, "sentences": len(clips)}}
    (out / "results.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(f"\n{name}  (Whisper {args.model}, {time.time() - t0:.0f}s)")
    print(f"  lj     WER {100 * errors / n_words:5.1f}%   exact {exact}/{len(clips)}")


if __name__ == "__main__":
    main()
