"""Build a recording script for your own voice: ~1,100 phonetically varied sentences.

The sentences come from LJSpeech's normalized transcripts (public domain), already on disk.
They're filtered to complete 6-16 word sentences, no abbreviations or spelled-out letters, and every word in
CMUdict. Then they're chosen greedily for diphone coverage: each pick is the sentence that
adds the most phone pairs not yet covered, per word, so an hour of reading covers the sound
combinations of English. A few dozen questions and exclamations are mixed in.

python tools/record/prompts.py --voice myvoice [--count 1100]
    -> data/voices/myvoice/prompts.txt   (id|sentence, one per line)
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LJ_METADATA = ROOT / "data" / "ljspeech" / "LJSpeech-1.1" / "metadata.csv"
CMUDICT = ROOT / "data" / "cmudict" / "cmudict.dict"

EXTRA = [  # questions and exclamations, which LJSpeech (non-fiction) almost lacks
    "Did you remember to lock the back door?", "Where did you put the keys this morning?",
    "Can you hear the rain on the roof?", "What time does the last train leave?",
    "Why would anyone build a house on that hill?", "Have you ever seen the sea in winter?",
    "Is this the road to the old mill?", "Who told you about the meeting?",
    "How long have you lived in this town?", "Would you like a cup of tea?",
    "Are you sure that the shop is still open?", "Which of these coats belongs to you?",
    "Could we leave a little earlier tomorrow?", "Do you think it will snow tonight?",
    "What a beautiful morning it is!", "Look out, the bridge is closing!",
    "That was the best dinner I have ever had!", "Hurry up, we are going to miss it!",
    "Oh no, I left my umbrella on the bus!", "Well done, you finished the whole race!",
    "Stop, do not touch that wire!", "Thank you so much for the lovely flowers!",
    "Happy birthday, and many happy returns!", "Wait for me, I am almost ready!",
]


def load_cmudict(path: Path) -> dict[str, list[str]]:
    pron = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith(";;;"):
            continue
        parts = line.split("#")[0].split()
        word = parts[0].lower()
        if "(" in word:  # alternate pronunciation
            continue
        pron[word] = [re.sub(r"\d", "", p) for p in parts[1:]]
    return pron


def sentence_words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def diphones(words: list[str], pron: dict[str, list[str]]) -> set[tuple[str, str]]:
    phones = ["#"]
    for w in words:
        phones += pron[w] + ["#"]
    return {(a, b) for a, b in zip(phones, phones[1:])}


def candidates(pron):
    seen = set()
    for line in LJ_METADATA.read_text(encoding="utf-8").splitlines():
        uid, _, text = line.split("|", 2)
        text = text.strip().strip('"').strip()
        words = sentence_words(text)
        if not 6 <= len(words) <= 16 or not text[:1].isupper() or text in seen:
            continue
        if re.search(r"[0-9\[\]()\";]|\b[A-Z]\.|--", text) or any(w not in pron for w in words):
            continue
        if text[-1] not in ".?!":  # keep complete sentences, not clause fragments
            continue
        seen.add(text)
        yield text, words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="myvoice")
    ap.add_argument("--count", type=int, default=1100)
    args = ap.parse_args()
    pron = load_cmudict(CMUDICT)
    pool = [(t, w, diphones(w, pron)) for t, w in candidates(pron)]
    covered, chosen = set(), []
    while len(chosen) < args.count - len(EXTRA) and pool:
        best = max(range(len(pool)), key=lambda i: len(pool[i][2] - covered) / len(pool[i][1]))
        text, words, d = pool.pop(best)
        covered |= d
        chosen.append(text)
    # spread the questions and exclamations through the script
    step = max(1, len(chosen) // (len(EXTRA) + 1))
    for k, text in enumerate(EXTRA):
        chosen.insert(min(len(chosen), (k + 1) * step + k), text)
    out = ROOT / "data" / "voices" / args.voice / "prompts.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{i + 1:04d}|{t}\n" for i, t in enumerate(chosen)), encoding="utf-8")
    words = sum(len(sentence_words(t)) for t in chosen)
    print(f"wrote {len(chosen)} sentences ({words} words, about {words / 150:.0f} min of reading, "
          f"{len(covered)} diphones) to {out}")


if __name__ == "__main__":
    main()
