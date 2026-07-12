"""Build the index from the corpus: chunk -> embed -> store.

Run: python -m ragc.ingest
"""

from __future__ import annotations

from . import config
from .chunking import chunk_document
from .embeddings import get_embedder
from .store import ChunkStore


def ingest(corpus_dir=None, index_file=None) -> ChunkStore:
    corpus_dir = corpus_dir or config.CORPUS_DIR
    store = ChunkStore(index_file or config.INDEX_FILE)

    chunks = []
    for path in sorted(corpus_dir.glob("*.md")):
        chunks.extend(chunk_document(path.name, path.read_text(encoding="utf-8")))
    if not chunks:
        raise SystemExit(f"no .md documents found in {corpus_dir}")

    embedder = get_embedder()
    vectors = embedder.embed([c.text for c in chunks])
    store.replace_all(chunks, vectors)
    print(f"indexed {len(chunks)} chunks from "
          f"{len(set(c.source for c in chunks))} documents "
          f"(embedder: {embedder.name})")
    return store


if __name__ == "__main__":
    ingest()
