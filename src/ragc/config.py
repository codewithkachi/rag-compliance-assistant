"""Configuration. Providers are selected by environment variable so the
same code runs fully offline (tests, CI) or against real models."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "corpus"
INDEX_FILE = ROOT / "index" / "chunks.db"
GOLDEN_SET = ROOT / "eval" / "golden_set.jsonl"

# "openai" | "ollama" | "mock"  (mock = extractive, no network, used in CI)
LLM_PROVIDER = os.environ.get("RAGC_LLM", "mock")
# "openai" | "local"  (local = hashed TF-IDF, no network, used in CI)
EMBEDDING_PROVIDER = os.environ.get("RAGC_EMBEDDINGS", "local")

OPENAI_CHAT_MODEL = os.environ.get("RAGC_OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBED_MODEL = "text-embedding-3-small"
OLLAMA_MODEL = os.environ.get("RAGC_OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

CHUNK_SIZE = 900          # characters
CHUNK_OVERLAP = 150
LOCAL_EMBED_DIM = 512

TOP_K_VECTOR = 8
TOP_K_BM25 = 8
TOP_K_FINAL = 4
RRF_K = 60                # reciprocal rank fusion constant
