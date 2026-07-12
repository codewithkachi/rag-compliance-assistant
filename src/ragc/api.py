"""FastAPI serving layer.

    uvicorn ragc.api:app --app-dir src --port 8080
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config
from .pipeline import RagPipeline
from .retrieval import HybridRetriever
from .store import ChunkStore

app = FastAPI(
    title="Compliance RAG Assistant",
    description="Grounded Q&A over UK health and safety guidance, with citations.",
    version="1.0.0",
)

_state: dict = {}


def _pipeline() -> RagPipeline:
    if "pipeline" not in _state:
        store = ChunkStore(config.INDEX_FILE)
        if len(store) == 0:
            raise HTTPException(503, "index empty; run `python -m ragc.ingest`")
        _state["pipeline"] = RagPipeline(HybridRetriever(store))
    return _state["pipeline"]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=8, max_length=500)


@app.get("/health")
def health() -> dict:
    pipeline = _pipeline()
    return {
        "status": "ok",
        "chunks": len(pipeline.retriever.store),
        "llm": pipeline.llm.name,
        "embedder": pipeline.retriever.embedder.name,
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    result = _pipeline().ask(request.question)
    return {
        "answer": result.answer,
        "refused": result.refused,
        "citations": [
            {"marker": c.marker, "source": c.source, "section": c.section}
            for c in result.citations
        ],
        "retrieval": [
            {"chunk_id": r.chunk.chunk_id, "found_by": r.found_by,
             "score": round(r.score, 4)}
            for r in result.retrieved
        ],
        "provider": result.provider,
    }
