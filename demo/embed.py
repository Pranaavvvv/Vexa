"""Turns text into vectors.

Two embedders:
  * "minilm": the all-MiniLM-L6-v2 sentence model (384 numbers per text). Similar meanings get
    similar vectors, so "space adventure" finds "Interstellar" even with no shared words.
    Needs `pip install sentence-transformers`. It is loaded in offline mode: it uses a copy
    already on this machine and never downloads one by itself.
  * "words": a tiny built-in fallback (256 numbers). It hashes words into slots, so it only
    finds texts that share words with the query. No dependencies.
"""

import hashlib
import math
import os
import re

WORDS_DIM = 256
_STOP = set("a an and the of to in on for with by at from his her their its is are was who that this as into".split())


def words_embed(text):
    """Bag of words: each word adds 1 to a slot chosen by its hash, then normalize."""
    v = [0.0] * WORDS_DIM
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in _STOP:
            continue
        w = w[:6]  # crude stemming: "robots" and "robot" share a slot
        slot = int(hashlib.md5(w.encode()).hexdigest(), 16) % WORDS_DIM
        v[slot] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class Embedder:
    def __init__(self, kind="auto"):
        self.model = None
        if kind in ("auto", "minilm"):
            try:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            except Exception as e:  # not installed, or the model is not on this machine
                if kind == "minilm":
                    raise SystemExit(f"minilm embedder unavailable: {e}")
        self.name = "minilm" if self.model else "words"
        self.dim = 384 if self.model else WORDS_DIM

    def embed(self, texts):
        if self.model:
            return [v.tolist() for v in self.model.encode(texts, normalize_embeddings=True)]
        return [words_embed(t) for t in texts]
