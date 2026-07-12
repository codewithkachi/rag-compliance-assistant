"""BM25 (Okapi) lexical scoring, implemented directly.

Roughly forty lines, no dependency, and the parameters are visible
instead of buried: k1 controls term-frequency saturation, b controls
length normalisation.
"""

from __future__ import annotations

import math
from collections import Counter

from .chunking import Chunk
from .embeddings import tokenize


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._docs = [tokenize(c.text) for c in chunks]
        self._doc_freq: Counter[str] = Counter()
        for doc in self._docs:
            self._doc_freq.update(set(doc))
        self._avg_len = (sum(len(d) for d in self._docs) / len(self._docs)) if self._docs else 0.0
        self._n = len(self._docs)

    def _idf(self, term: str) -> float:
        df = self._doc_freq.get(term, 0)
        return math.log((self._n - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        terms = tokenize(query)
        scored: list[tuple[Chunk, float]] = []
        for doc, chunk in zip(self._docs, self.chunks):
            counts = Counter(doc)
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * len(doc) / self._avg_len)
                score += self._idf(term) * tf * (self.k1 + 1) / denom
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]
