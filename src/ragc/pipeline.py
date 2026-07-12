"""The RAG pipeline: retrieve -> prompt -> generate -> verify citations.

Two guardrails a compliance context cannot skip:
  1. If retrieval confidence is too low, refuse rather than guess.
  2. Every citation marker in the answer must map to a retrieved source;
     markers pointing nowhere invalidate the answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import config
from .llm import get_llm
from .retrieval import HybridRetriever, Retrieved

SYSTEM_PROMPT = """You are a compliance assistant answering questions about UK \
health and safety guidance. Answer ONLY from the numbered sources provided. \
Cite every factual statement with its source marker like [1]. If the sources \
do not contain the answer, say exactly: "I cannot answer that from the \
provided sources." Never invent a citation."""

# Below this fused-retrieval score the corpus almost certainly lacks the
# answer; refusing beats hallucinating in a compliance setting.
MIN_RETRIEVAL_SCORE = 0.02

REFUSAL = "I cannot answer that from the provided sources."


@dataclass
class Citation:
    marker: int
    source: str
    section: str


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    invalid_markers: list[int] = field(default_factory=list)
    retrieved: list[Retrieved] = field(default_factory=list)
    provider: str = ""


def build_prompt(question: str, retrieved: list[Retrieved]) -> str:
    blocks = [
        f"[{i + 1}] ({r.chunk.source}, {r.chunk.section})\n{r.chunk.text}"
        for i, r in enumerate(retrieved)
    ]
    return "SOURCES:\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def extract_markers(text: str) -> list[int]:
    import re

    return sorted({int(m) for m in re.findall(r"\[(\d+)\]", text)})


class RagPipeline:
    def __init__(self, retriever: HybridRetriever, llm=None) -> None:
        self.retriever = retriever
        self.llm = llm or get_llm()

    def ask(self, question: str) -> Answer:
        retrieved = self.retriever.search(question, k=config.TOP_K_FINAL)

        if not retrieved or retrieved[0].score < MIN_RETRIEVAL_SCORE:
            return Answer(question, REFUSAL, refused=True,
                          retrieved=retrieved, provider=self.llm.name)

        raw = self.llm.complete(SYSTEM_PROMPT, build_prompt(question, retrieved))

        if REFUSAL.rstrip(".") in raw:
            return Answer(question, REFUSAL, refused=True,
                          retrieved=retrieved, provider=self.llm.name)

        markers = extract_markers(raw)
        valid = [m for m in markers if 1 <= m <= len(retrieved)]
        invalid = [m for m in markers if m not in valid]

        if not valid:
            # an uncited compliance answer is worthless: refuse instead
            return Answer(question, REFUSAL, refused=True,
                          invalid_markers=invalid, retrieved=retrieved,
                          provider=self.llm.name)

        citations = [
            Citation(m, retrieved[m - 1].chunk.source, retrieved[m - 1].chunk.section)
            for m in valid
        ]
        return Answer(question, raw.strip(), citations=citations,
                      invalid_markers=invalid, retrieved=retrieved,
                      provider=self.llm.name)
