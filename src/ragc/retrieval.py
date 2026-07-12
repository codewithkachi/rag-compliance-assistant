"""Hybrid retrieval: vector + BM25, fused with reciprocal rank fusion.

RRF instead of score interpolation because cosine and BM25 scores live on
incomparable scales; rank-based fusion needs no per-corpus weight tuning.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import config
from .bm25 import BM25Index
from .chunking import Chunk
from .embeddings import get_embedder
from .store import ChunkStore


@dataclass
class Retrieved:
    chunk: Chunk
    score: float          # fused RRF score
    found_by: list[str]   # ["vector"], ["bm25"] or both


def rrf_fuse(result_lists: dict[str, list[Chunk]], k: int = config.RRF_K) -> list[Retrieved]:
    fused: dict[str, Retrieved] = {}
    for method, chunks in result_lists.items():
        for rank, chunk in enumerate(chunks):
            entry = fused.get(chunk.chunk_id)
            if entry is None:
                entry = fused[chunk.chunk_id] = Retrieved(chunk, 0.0, [])
            entry.score += 1.0 / (k + rank + 1)
            entry.found_by.append(method)
    return sorted(fused.values(), key=lambda r: -r.score)


class HybridRetriever:
    def __init__(self, store: ChunkStore) -> None:
        self.store = store
        self.embedder = get_embedder()
        self._bm25 = BM25Index(store.load()[0])

    def search(self, query: str, k: int = config.TOP_K_FINAL) -> list[Retrieved]:
        query_vec = self.embedder.embed([query])[0]
        vector_hits = [c for c, _ in self.store.vector_search(query_vec, config.TOP_K_VECTOR)]
        bm25_hits = [c for c, _ in self._bm25.search(query, config.TOP_K_BM25)]
        fused = rrf_fuse({"vector": vector_hits, "bm25": bm25_hits})
        return fused[:k]
