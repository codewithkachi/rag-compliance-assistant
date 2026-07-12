"""Retrieval and answer evaluation against the golden set.

Run: python -m ragc.run_eval

Metrics:
    hit@4            expected source document appears in the retrieved set
    mrr              mean reciprocal rank of the expected source
    citation rate    answers that carry at least one valid citation
    phrase rate      answers containing the golden expected phrase
                     (an exact-match floor; with a real LLM this understates
                     quality, with the extractive mock it is a fair check)

Compares three retrieval configurations so the hybrid choice is evidenced,
not asserted: vector only, BM25 only, hybrid RRF.
"""

from __future__ import annotations

import json

from . import config
from .pipeline import RagPipeline
from .retrieval import HybridRetriever, rrf_fuse
from .store import ChunkStore


def load_golden() -> list[dict]:
    lines = config.GOLDEN_SET.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines]


def eval_retrieval(retriever: HybridRetriever, golden: list[dict]) -> dict[str, dict]:
    """hit@k and MRR for vector-only, bm25-only and hybrid."""
    modes = {"vector": [], "bm25": [], "hybrid": []}
    k = config.TOP_K_FINAL
    for item in golden:
        query_vec = retriever.embedder.embed([item["question"]])[0]
        vec = [c for c, _ in retriever.store.vector_search(query_vec, k)]
        lex = [c for c, _ in retriever._bm25.search(item["question"], k)]
        hyb = [r.chunk for r in rrf_fuse({"vector": vec, "bm25": lex})[:k]]
        for mode, chunks in [("vector", vec), ("bm25", lex), ("hybrid", hyb)]:
            sources = [c.source for c in chunks]
            rank = sources.index(item["expected_source"]) + 1 if item["expected_source"] in sources else 0
            modes[mode].append(rank)

    def summarise(ranks: list[int]) -> dict:
        hits = [r for r in ranks if r]
        return {
            f"hit@{k}": round(len(hits) / len(ranks), 3),
            "mrr": round(sum(1 / r for r in hits) / len(ranks), 3),
        }

    return {mode: summarise(ranks) for mode, ranks in modes.items()}


def eval_answers(pipeline: RagPipeline, golden: list[dict]) -> dict:
    cited = phrased = refused = 0
    for item in golden:
        result = pipeline.ask(item["question"])
        if result.refused:
            refused += 1
            continue
        if result.citations and not result.invalid_markers:
            cited += 1
        if item["expected_phrase"].lower() in result.answer.lower():
            phrased += 1
    n = len(golden)
    return {
        "valid_citation_rate": round(cited / n, 3),
        "expected_phrase_rate": round(phrased / n, 3),
        "refusal_rate": round(refused / n, 3),
        "llm": pipeline.llm.name,
    }


def main() -> None:
    store = ChunkStore(config.INDEX_FILE)
    if len(store) == 0:
        raise SystemExit("index empty; run `python -m ragc.ingest` first")
    retriever = HybridRetriever(store)
    golden = load_golden()

    retrieval = eval_retrieval(retriever, golden)
    answers = eval_answers(RagPipeline(retriever), golden)

    results = {"n_questions": len(golden), "retrieval": retrieval, "answers": answers}
    out = config.ROOT / "eval" / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nwrote {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
