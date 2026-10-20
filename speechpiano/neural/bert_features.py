"""Contextual word features from DistilBERT for the duration and pitch predictors.

The acoustic model sees phonemes only, so it can't tell which word in a sentence
carries the emphasis. Pretrained language-model word embeddings supply that context
(e.g. Kenter et al. 2020; arXiv 2111.07549). DistilBERT
(distilbert/distilbert-base-uncased, Apache-2.0) is run over the sentence's words and
punctuation. Each word's vector is the mean of its sub-word pieces, and every phoneme
token gets its word's vector (punctuation tokens get their mark's, and pauses and
boundaries get zeros).

The word/token correspondence comes from the token sequence itself: phonemes between
``sp``/punctuation/boundary tokens form one word. Training and inference use the same
mapping.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .symbols import BOS, EOS, PUNCT, SP

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BERT = ROOT / "data" / "bert" / "distilbert-base-uncased"
BERT_DIM = 768


def token_items(symbols: list[str], words: list[str]) -> tuple[list[str], np.ndarray]:
    """BERT input items (words and punctuation marks, in order) and, per token, the
    index of its item (-1 for pauses and boundaries). ``words`` are the normalized
    words that produced the tokens (letter words like "#f" are read as "f")."""
    items, index = [], np.full(len(symbols), -1, dtype=np.int64)
    w, inword = 0, False
    for i, s in enumerate(symbols):
        if s in (BOS, EOS, SP):
            inword = False
        elif s in PUNCT:
            inword = False
            items.append(s)
            index[i] = len(items) - 1
        else:
            if not inword:
                if w >= len(words):
                    raise ValueError("more word segments in the tokens than words given")
                items.append(words[w][1:] if words[w].startswith("#") else words[w])
                w += 1
                inword = True
            index[i] = len(items) - 1
    if w != len(words):
        raise ValueError(f"{len(words)} words given but tokens contain {w}")
    return items, index


class BertEmbedder:
    def __init__(self, path: str | Path = DEFAULT_BERT, device="cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()  # silence the (harmless) unused-MLM-head report
        self.torch = torch
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).to(self.device).eval()

    def embed_items(self, batch: list[list[str]]) -> list[np.ndarray]:
        """[n_items, 768] float32 per item list (mean of each item's sub-word vectors)."""
        torch = self.torch
        enc = self.tok(batch, is_split_into_words=True, return_tensors="pt", padding=True,
                       truncation=True, max_length=512)
        with torch.no_grad():
            h = self.model(input_ids=enc["input_ids"].to(self.device),
                           attention_mask=enc["attention_mask"].to(self.device)).last_hidden_state.float().cpu().numpy()
        out = []
        for b, items in enumerate(batch):
            ids = enc.word_ids(b)
            vec = np.zeros((len(items), BERT_DIM), dtype=np.float32)
            cnt = np.zeros(len(items))
            for t, wid in enumerate(ids):
                if wid is not None:
                    vec[wid] += h[b, t]
                    cnt[wid] += 1
            out.append(vec / np.maximum(cnt, 1)[:, None])
        return out

    def token_features(self, symbols: list[str], words: list[str]) -> np.ndarray:
        """[n_tokens, 768] features for one utterance."""
        items, index = token_items(symbols, words)
        vec = self.embed_items([items])[0] if items else np.zeros((0, BERT_DIM), np.float32)
        return expand(vec, index)


def expand(item_vectors: np.ndarray, index: np.ndarray) -> np.ndarray:
    out = np.zeros((len(index), BERT_DIM), dtype=np.float32)
    has = index >= 0
    out[has] = item_vectors[index[has]]
    return out
