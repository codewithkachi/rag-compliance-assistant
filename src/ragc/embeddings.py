"""Embedding providers behind one interface.

`local` is a deterministic hashed bag-of-words embedder: no network, no
model download, identical results everywhere. It exists so the entire
system (ingestion, retrieval, eval, API) runs and is tested in CI without
credentials. `openai` is the production option; swapping is one env var.
"""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np

from . import config

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LocalHashedEmbedder:
    """Hashing-trick term-frequency vectors, L2-normalised."""

    name = "local-hashed-tf"
    dim = config.LOCAL_EMBED_DIM

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
                out[row, bucket] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class OpenAIEmbedder:
    name = "openai"

    def __init__(self) -> None:
        from openai import OpenAI  # lazy: only needed in production mode

        self._client = OpenAI()

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self._client.embeddings.create(
            model=config.OPENAI_EMBED_MODEL, input=texts
        )
        vectors = np.array([d.embedding for d in resp.data], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / norms


def get_embedder():
    if config.EMBEDDING_PROVIDER == "openai":
        return OpenAIEmbedder()
    return LocalHashedEmbedder()
