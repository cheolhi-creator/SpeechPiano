"""Recording studio for training a TTS voice on your own speech.

A local web page (http://127.0.0.1:8765) shows each script sentence; you record it in the
browser and the take is saved here. A background thread transcribes every take with
Whisper (medium.en, CPU only, so it never touches the GPU) and compares it with the
script: words it heard differently are shown in red on the review page, where each take
can be played, re-recorded and marked "confirmed" or "re-record". Takes marked
"re-record" can then be recorded in one batch.

python tools/record/prompts.py --voice myvoice      # once: the script
python tools/record/server.py --voice myvoice       # then open http://127.0.0.1:8765
python tools/record/export.py --voice myvoice       # training layout for SP_VOICE=myvoice

Files (data/voices/<voice>/):
  prompts.txt              id|sentence
  recordings/<id>.wav      the current take (16-bit mono, the browser's sample rate)
  recordings/old/          earlier takes, kept when you re-record
  session.json             per take: quality numbers, what Whisper heard, the word diff, your mark
"""
from __future__ import annotations

import argparse
import io
import json
import queue
import re
import sys
import threading
import time
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from speechpiano.normalize import normalize  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MARKS = {"confirmed", "rerecord", None}


# -- text comparison --------------------------------------------------------------------
def norm_words(text: str) -> list[str]:
    """Words as the TTS front end reads them: numbers spelled out, lowercase, no punctuation."""
    out = []
    for phrase in normalize(text.replace("-", " ")):
        out += [w[1:] if w.startswith("#") else w for w in phrase.words]
    return [w.replace("'", "") for w in out]


def align(ref: list[str], hyp: list[str]) -> list[tuple[int | None, int | None]]:
    """Minimum-edit word alignment: pairs (ref index or None, hyp index or None)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    pairs, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    return pairs[::-1]


def compare(script: str, heard: str) -> dict:
    """Word-level diff for display. Script and heard text are split into their original
    tokens; a token is red when any of its normalized words didn't match."""
    def tokens(text):
        toks = text.split()
        return toks, [(k, w) for k, t in enumerate(toks) for w in norm_words(t)]
    s_toks, s_words = tokens(script)
    h_toks, h_words = tokens(heard)
    s_bad, h_bad = set(), set()
    errors = 0
    for a, b in align([w for _, w in s_words], [w for _, w in h_words]):
        if a is None or b is None or s_words[a][1] != h_words[b][1]:
            errors += 1
            if a is not None:
                s_bad.add(s_words[a][0])
            if b is not None:
                h_bad.add(h_words[b][0])
    return {"script": [[t, k in s_bad] for k, t in enumerate(s_toks)],
            "heard": [[t, k in h_bad] for k, t in enumerate(h_toks)],
            "errors": errors, "words": len(s_words), "match": errors == 0}


# -- audio ------------------------------------------------------------------------------
def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(axis=1)
        return x, w.getframerate()


def quality(x: np.ndarray, sr: int) -> dict:
    """Numbers shown next to each take, with warnings for the usual recording problems."""
    frame = max(1, int(0.02 * sr))
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12) if n else np.zeros(1)
    db = 20 * np.log10(rms)
    speech = db > db.max() - 30
    lead = int(np.argmax(speech)) * 0.02 if speech.any() else 0.0
    tail = int(np.argmax(speech[::-1])) * 0.02 if speech.any() else 0.0
    floor = float(np.percentile(db, 10))
    peak = float(20 * np.log10(np.abs(x).max() + 1e-12))
    clipped = float(np.mean(np.abs(x) > 0.985))
    warn = []
    if clipped > 0.0005:
        warn.append("clipping: move back or lower the input gain")
    if peak < -24:
        warn.append("very quiet: move closer or raise the gain")
    if floor > -50:
        warn.append(f"noisy background ({floor:.0f} dB)")
    if lead < 0.1:
        warn.append("speech starts at once: may be cut off")
    if tail < 0.1:
        warn.append("speech runs to the end: may be cut off")
    return {"seconds": round(len(x) / sr, 2), "peak_db": round(peak, 1), "noise_db": round(floor, 1),
            "clipped": round(clipped, 5), "warnings": warn}


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly
    g = np.gcd(16000, sr)
    return resample_poly(x, 16000 // g, sr // g).astype(np.float32)


# -- session state ----------------------------------------------------------------------
class Session:
    def __init__(self, voice_dir: Path):
        self.dir = voice_dir
        self.rec = voice_dir / "recordings"
        (self.rec / "old").mkdir(parents=True, exist_ok=True)
        self.prompts = []
        for line in (voice_dir / "prompts.txt").read_text(encoding="utf-8").splitlines():
            if "|" in line:
                pid, text = line.split("|", 1)
                self.prompts.append({"id": pid.strip(), "text": text.strip()})
        self.text = {p["id"]: p["text"] for p in self.prompts}
        self.path = voice_dir / "session.json"
        self.items = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.lock = threading.Lock()

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items, ensure_ascii=False, indent=0), encoding="utf-8")
        tmp.replace(self.path)

    def update(self, pid: str, **fields):
        with self.lock:
            self.items.setdefault(pid, {}).update(fields)
            self.save()

    def state(self) -> list[dict]:
        with self.lock:
            return [{**p, **self.items.get(p["id"], {})} for p in self.prompts]


class Recognizer(threading.Thread):
    """Transcribes takes one at a time on the CPU, newest request first per take."""

    def __init__(self, session: Session, model: str, threads: int):
        super().__init__(daemon=True)
        self.session, self.model_name, self.threads = session, model, threads
        self.queue: queue.Queue[str] = queue.Queue()
        self.model = None

    def submit(self, pid: str):
        self.session.update(pid, asr="pending")
        self.queue.put(pid)

    def run(self):
        while True:
            pid = self.queue.get()
            path = self.session.rec / f"{pid}.wav"
            if not path.exists():
                continue
            try:
                if self.model is None:
                    from faster_whisper import WhisperModel
                    self.model = WhisperModel(self.model_name, device="cpu", compute_type="int8",
                                              download_root=str(ROOT / "data" / "whisper"),
                                              cpu_threads=self.threads)
                x, sr = read_wav(path.read_bytes())
                version = path.stat().st_mtime_ns
                segs, _ = self.model.transcribe(to_16k(x, sr), beam_size=5, language="en",
                                                condition_on_previous_text=False, temperature=0.0)
                heard = " ".join(s.text.strip() for s in segs).strip()
                if path.stat().st_mtime_ns != version:  # re-recorded meanwhile; its own job follows
                    continue
                self.session.update(pid, asr="done", heard=heard,
                                    diff=compare(self.session.text[pid], heard))
            except Exception as e:  # keep the worker alive; show the problem on the page
                self.session.update(pid, asr="error", heard=f"(recognition failed: {e})", diff=None)


# -- HTTP -------------------------------------------------------------------------------
def make_handler(session: Session, asr: Recognizer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet console
            pass

        def send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj, code=200):
            self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self.send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/state":
                return self.json({"voice": session.dir.name, "items": session.state(),
                                  "queue": asr.queue.qsize()})
            m = re.fullmatch(r"/audio/([\w-]+)\.wav", url.path)
            if m and m.group(1) in session.text:
                path = session.rec / f"{m.group(1)}.wav"
                if path.exists():
                    return self.send(200, path.read_bytes(), "audio/wav")
            self.send(404, b"not found", "text/plain")

        def do_POST(self):
            url = urlparse(self.path)
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            pid = parse_qs(url.query).get("id", [""])[0]
            if pid not in session.text:
                return self.json({"error": "unknown sentence id"}, 400)
            if url.path == "/api/upload":
                try:
                    x, sr = read_wav(body)
                except Exception as e:
                    return self.json({"error": f"bad audio: {e}"}, 400)
                path = session.rec / f"{pid}.wav"
                takes = session.items.get(pid, {}).get("takes", 0)
                if path.exists():  # keep the earlier take
                    path.replace(session.rec / "old" / f"{pid}_{time.strftime('%Y%m%d-%H%M%S')}.wav")
                path.write_bytes(body)
                q = quality(x, sr)
                # A fresh take clears a "re-record" mark; a "confirmed" mark no longer applies either.
                session.update(pid, recorded=time.strftime("%Y-%m-%d %H:%M:%S"), sample_rate=sr,
                               quality=q, takes=takes + 1, mark=None, heard=None, diff=None)
                asr.submit(pid)
                return self.json({"ok": True, "quality": q})
            if url.path == "/api/mark":
                mark = json.loads(body or b"{}").get("mark")
                if mark not in MARKS:
                    return self.json({"error": "mark must be confirmed, rerecord or null"}, 400)
                session.update(pid, mark=mark)
                return self.json({"ok": True})
            self.send(404, b"not found", "text/plain")

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="myvoice")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="medium.en", help="faster-whisper model (data/whisper/)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for recognition")
    args = ap.parse_args()
    voice_dir = ROOT / "data" / "voices" / args.voice
    if not (voice_dir / "prompts.txt").exists():
        raise SystemExit(f"no script yet: python tools/record/prompts.py --voice {args.voice}")
    session = Session(voice_dir)
    asr = Recognizer(session, args.model, args.threads)
    asr.start()
    for pid, item in session.items.items():  # takes left unchecked by an earlier run
        if (session.rec / f"{pid}.wav").exists() and item.get("asr") in (None, "pending"):
            asr.submit(pid)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(session, asr))
    print(f"{len(session.prompts)} sentences, {sum((session.rec / f'{p}.wav').exists() for p in session.text)} recorded."
          f" Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
