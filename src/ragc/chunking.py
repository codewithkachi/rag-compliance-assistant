"""Paragraph-aware chunking with overlap and stable chunk ids."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from . import config


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str          # document filename
    section: str         # nearest preceding heading, for citations
    text: str


def _make_id(source: str, index: int, text: str) -> str:
    digest = hashlib.sha1(f"{source}:{index}:{text[:64]}".encode()).hexdigest()[:12]
    return f"{source}#{index}-{digest}"


def chunk_document(source: str, text: str,
                   size: int = config.CHUNK_SIZE,
                   overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    """Split on paragraphs, packing them into ~size chunks with overlap.

    Markdown headings update the running `section` label so every chunk
    can be cited as "document, section"."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[Chunk] = []
    buffer: list[str] = []
    section = ""
    buffer_len = 0

    def flush() -> None:
        nonlocal buffer, buffer_len
        if not buffer:
            return
        body = "\n\n".join(buffer)
        chunks.append(Chunk(_make_id(source, len(chunks), body), source, section, body))
        # keep the tail as overlap for the next chunk
        tail = body[-overlap:] if overlap else ""
        buffer = [tail] if tail else []
        buffer_len = len(tail)

    for para in paragraphs:
        if para.startswith("#"):
            section = para.lstrip("# ").strip()
        if buffer_len + len(para) > size and buffer:
            flush()
        buffer.append(para)
        buffer_len += len(para)
    flush()
    return chunks
