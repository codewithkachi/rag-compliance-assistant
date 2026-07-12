"""Chunk store: SQLite for text + metadata, numpy for vector search.

At this corpus size (hundreds of chunks) brute-force cosine over an
in-memory matrix is exact and instant; pgvector becomes worthwhile at
~100k+ chunks and the interface here is deliberately shaped so that swap
is contained to this module.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from .chunking import Chunk


class ChunkStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(path)
        self._con.execute(
            """CREATE TABLE IF NOT EXISTS chunks (
                   chunk_id TEXT PRIMARY KEY,
                   source TEXT NOT NULL,
                   section TEXT NOT NULL,
                   text TEXT NOT NULL,
                   embedding BLOB NOT NULL
               )"""
        )
        self._cache: tuple[list[Chunk], np.ndarray] | None = None

    def replace_all(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self._con:
            self._con.execute("DELETE FROM chunks")
            self._con.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                [
                    (c.chunk_id, c.source, c.section, c.text,
                     vectors[i].astype(np.float32).tobytes())
                    for i, c in enumerate(chunks)
                ],
            )
        self._cache = None

    def load(self) -> tuple[list[Chunk], np.ndarray]:
        if self._cache is None:
            rows = self._con.execute(
                "SELECT chunk_id, source, section, text, embedding FROM chunks"
            ).fetchall()
            chunks = [Chunk(r[0], r[1], r[2], r[3]) for r in rows]
            vectors = (
                np.stack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
                if rows else np.zeros((0, 1), dtype=np.float32)
            )
            self._cache = (chunks, vectors)
        return self._cache

    def vector_search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        chunks, vectors = self.load()
        if not chunks:
            return []
        scores = vectors @ query_vec.astype(np.float32)
        order = np.argsort(-scores)[:k]
        return [(chunks[i], float(scores[i])) for i in order]

    def __len__(self) -> int:
        return len(self.load()[0])
