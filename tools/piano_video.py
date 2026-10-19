"""Companion video for a piano rendering: the 88 keys seen from above, each key tinted by
the strength of its strike for as long as the key is held, with a caption of the sentence
that highlights each word as it is spoken.

python tools/piano_video.py samples/piano_eval/fit-cons2000-k48/LJ001-0001.notes \
    --audio samples/piano_eval/fit-cons2000-k48/LJ001-0001.wav -o LJ001-0001.mp4 \
    --caption "Printing, in the only sense ..." --timing-wav data/ljspeech/LJSpeech-1.1/wavs/LJ001-0001.wav

Keys: each keeps its own color (ivory or ebony) blended with a pseudo-color for velocity
(1-127, matplotlib "plasma": dark violet = soft, yellow = hard), lit from its strike until
its release (start .. start + duration); when several strikes of one key overlap a frame the
strongest shows. The ring after a key-up is not drawn.

Caption: word timings come from Whisper word timestamps on --timing-wav (the original
recording; the piano follows its timing), aligned to the caption text so the caption shows
the true sentence even where Whisper mishears; unmatched words get interpolated times.
Spoken words are bright, the current word is highlighted, upcoming words are dim.

Writes H.264 video with the AAC audio muxed in (PyAV).
"""
from __future__ import annotations

import argparse
import re
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from speechpiano.piano import HIGHEST_KEY, LOWEST_KEY, note_name, read_notes  # noqa: E402

BLACK_PCS = {1, 3, 6, 8, 10}
IVORY = np.array([246, 244, 236], dtype=np.float32)
EBONY = np.array([28, 30, 33], dtype=np.float32)
BG = (18, 20, 24)
ACCENT = (96, 128, 226)
TINT = 0.78  # how much of a lit key's color is the velocity color (rest: the key's own)


def keyboard_layout(x0: int, y0: int, white_w: int, white_h: int):
    """Rectangles (x, y, w, h) per MIDI key, and the list of white keys."""
    rects, whites = {}, []
    i = 0
    for k in range(LOWEST_KEY, HIGHEST_KEY + 1):
        if k % 12 not in BLACK_PCS:
            rects[k] = (x0 + i * white_w, y0, white_w, white_h)
            whites.append(k)
            i += 1
    bw, bh = int(round(white_w * 0.6)), int(round(white_h * 0.62))
    for k in range(LOWEST_KEY, HIGHEST_KEY + 1):
        if k % 12 in BLACK_PCS:
            left = rects[k - 1]  # the white key below it
            rects[k] = (left[0] + left[2] - bw // 2, y0, bw, bh)
    return rects, whites


def velocity_colors() -> np.ndarray:
    from matplotlib import colormaps
    cmap = colormaps["plasma"]
    return (np.array([cmap(v / 127.0)[:3] for v in range(128)]) * 255).astype(np.float32)


def read_audio(path: Path):
    with wave.open(str(path)) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, ch)[:, 0]
    return x, sr


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def word_timings(caption: str, timing_wav: Path) -> list[tuple[str, float, float]]:
    """(display word, start, end) for each whitespace token of the caption."""
    from faster_whisper import WhisperModel
    from speechpiano.piano.voice import load_wav
    asr = WhisperModel("medium.en", device="cpu", compute_type="int8",
                       download_root=str(ROOT / "data" / "whisper"), cpu_threads=8)
    segs, _ = asr.transcribe(load_wav(timing_wav, 16000), beam_size=5, language="en", word_timestamps=True,
                             condition_on_previous_text=False, temperature=0.0)
    heard = [(_norm(w.word), w.start, w.end) for s in segs for w in s.words if _norm(w.word)]
    tokens = caption.split()
    ref = [_norm(t) for t in tokens]
    # LCS alignment of caption tokens to heard words
    n, m = len(ref), len(heard)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = d[i - 1, j - 1] + 1 if ref[i - 1] and ref[i - 1] == heard[j - 1][0] else max(d[i - 1, j], d[i, j - 1])
    times: list[tuple[float, float] | None] = [None] * n
    i, j = n, m
    while i > 0 and j > 0:
        if ref[i - 1] and ref[i - 1] == heard[j - 1][0]:
            times[i - 1] = heard[j - 1][1:]
            i, j = i - 1, j - 1
        elif d[i - 1, j] >= d[i, j - 1]:
            i -= 1
        else:
            j -= 1
    # interpolate unmatched runs between their matched neighbours
    total = heard[-1][2] if heard else 1.0
    k = 0
    while k < n:
        if times[k] is not None:
            k += 1
            continue
        e = k
        while e < n and times[e] is None:
            e += 1
        t0 = times[k - 1][1] if k > 0 else (heard[0][1] if heard else 0.0)
        t1 = times[e][0] if e < n else total
        step = max(t1 - t0, 0.05 * (e - k)) / (e - k)
        for q in range(k, e):
            times[q] = (t0 + step * (q - k), t0 + step * (q - k + 1))
        k = e
    return [(tok, s, t) for tok, (s, t) in zip(tokens, times)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notes")
    ap.add_argument("--audio", help="WAV to mux in (16-bit PCM)")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--caption", default="", help="the sentence to show")
    ap.add_argument("--timing-wav", help="original recording to time the caption's words from")
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--white-key-px", type=int, default=24)
    args = ap.parse_args()

    import av
    from PIL import Image, ImageDraw, ImageFont

    def font(size, bold=False):
        names = (["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"])
        for name in names:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    notes = read_notes(args.notes)
    colors = velocity_colors()
    margin, ww, wh = 16, args.white_key_px, args.white_key_px * 6
    W = margin * 2 + 52 * ww
    header, labels = 62, 22
    rects, whites = keyboard_layout(margin, header, ww, wh)
    blacks = set(rects) - set(whites)

    # Caption layout: wrap words into lines that fit the width.
    cap_font, cap_size, line_h = font(22), 22, 32
    words = word_timings(args.caption, Path(args.timing_wav)) if args.caption and args.timing_wav else \
        [(w, float("inf"), float("inf")) for w in args.caption.split()]
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    space = measure.textlength(" ", font=cap_font)
    placed, x, line = [], 0.0, 0
    for w, s, e in words:
        width = measure.textlength(w, font=cap_font)
        if x > 0 and x + width > W - 2 * margin:
            x, line = 0.0, line + 1
        placed.append((w, s, e, x, line, width))
        x += width + space
    n_lines = (line + 1) if words else 0
    cap_top = header + wh + labels + 10
    H = cap_top + n_lines * line_h + 44
    H += H % 2

    audio, sr = read_audio(Path(args.audio)) if args.audio else (None, None)
    duration = max([n.end for n in notes] + ([len(audio) / sr] if audio is not None else [0.0])) + 0.2
    n_frames = int(np.ceil(duration * args.fps))

    # Per frame, the strongest velocity of each key held during the frame.
    lit = np.zeros((n_frames, 128), dtype=np.float32)
    for n in notes:
        f0 = int(np.floor(n.start * args.fps))
        f1 = max(f0 + 1, int(np.ceil(n.end * args.fps)))
        seg = lit[f0:min(f1, n_frames), n.key]
        np.maximum(seg, n.velocity, out=seg)

    # Static parts: title, velocity color bar, octave labels.
    base = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(base)
    draw.text((margin, 18), args.title or Path(args.notes).stem, font=font(20, True), fill=(235, 236, 238))
    small = font(13)
    bar_w, bar_x, bar_y = 220, W - margin - 220, 16
    for xx in range(bar_w):
        c = colors[int(round(1 + 126 * xx / (bar_w - 1)))]
        draw.line([(bar_x + xx, bar_y), (bar_x + xx, bar_y + 10)], fill=tuple(int(v) for v in c))
    for txt, xx in (("1", bar_x), ("64", bar_x + bar_w // 2 - 8), ("127", bar_x + bar_w - 22)):
        draw.text((xx, bar_y + 14), txt, font=small, fill=(150, 154, 160))
    draw.text((bar_x - 96, bar_y - 2), "strike velocity", font=small, fill=(150, 154, 160))
    for k in range(24, 109, 12):  # octave labels under the C keys
        x0, _, _, _ = rects[k]
        draw.text((x0 + 3, header + wh + 5), note_name(k), font=small, fill=(120, 124, 130))
    base_np = np.asarray(base).copy()
    time_font = font(16)

    out = av.open(args.output, mode="w")
    vs = out.add_stream("libx264", rate=args.fps)
    vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
    vs.options = {"crf": "18", "preset": "medium"}
    if audio is not None:
        aus = out.add_stream("aac", rate=sr)
        aus.layout = "mono"

    def key_color(k, v):
        own = EBONY if k in blacks else IVORY
        if v <= 0:
            return own
        return (1 - TINT) * own + TINT * colors[int(min(127, max(1, round(v))))]

    for f in range(n_frames):
        t = f / args.fps
        frame = base_np.copy()
        for group in (whites, sorted(blacks)):
            for k in group:
                x0, y0, w, h = rects[k]
                c = key_color(k, lit[f, k]).astype(np.uint8)
                if k in blacks:
                    frame[y0:y0 + h, x0:x0 + w] = c
                else:
                    frame[y0:y0 + h, x0 + 1:x0 + w - 1] = c  # 1 px gap between white keys
        img = Image.fromarray(frame)
        d = ImageDraw.Draw(img)
        for w, s, e, xx, ln, width in placed:
            px, py = margin + xx, cap_top + ln * line_h
            if s <= t < e:
                d.rounded_rectangle([px - 4, py - 3, px + width + 4, py + cap_size + 5], radius=5, fill=ACCENT)
                d.text((px, py), w, font=cap_font, fill=(255, 255, 255))
            else:
                d.text((px, py), w, font=cap_font, fill=(236, 237, 240) if t >= e else (104, 108, 116))
        d.text((W - margin - 80, H - 32), f"{t:5.2f} s", font=time_font, fill=(200, 202, 206))
        prog = int((W - 2 * margin) * f / max(1, n_frames - 1))
        d.line([(margin, H - 9), (margin + prog, H - 9)], fill=ACCENT, width=3)
        for packet in vs.encode(av.VideoFrame.from_ndarray(np.asarray(img), format="rgb24")):
            out.mux(packet)
    for packet in vs.encode():
        out.mux(packet)

    if audio is not None:
        step = 1024
        x = audio.astype(np.int16)
        for i in range(0, len(x), step):
            frame = av.AudioFrame.from_ndarray(x[i:i + step][None, :], format="s16", layout="mono")
            frame.sample_rate = sr
            frame.pts = i
            for packet in aus.encode(frame):
                out.mux(packet)
        for packet in aus.encode():
            out.mux(packet)
    out.close()
    print(f"{n_frames} frames ({duration:.2f} s, {W}x{H} @ {args.fps} fps) -> {args.output}")


if __name__ == "__main__":
    main()
