from ragc.bm25 import BM25Index
from ragc.chunking import Chunk
from ragc.retrieval import rrf_fuse


def make_chunks():
    return [
        Chunk("a", "doc1.md", "s", "fire risk assessment must be reviewed regularly"),
        Chunk("b", "doc2.md", "s", "first aid box and appointed person are the minimum"),
        Chunk("c", "doc3.md", "s", "work equipment must be maintained and inspected"),
    ]


def test_bm25_ranks_matching_doc_first():
    index = BM25Index(make_chunks())
    results = index.search("fire risk assessment review", k=3)
    assert results and results[0][0].chunk_id == "a"


def test_bm25_no_match_returns_empty():
    index = BM25Index(make_chunks())
    assert index.search("zzzz qqqq", k=3) == []


def test_rrf_rewards_agreement():
    a, b, c = make_chunks()
    fused = rrf_fuse({"vector": [a, b], "bm25": [a, c]})
    assert fused[0].chunk.chunk_id == "a"
    assert sorted(fused[0].found_by) == ["bm25", "vector"]


def test_hybrid_finds_expected_source(store):
    from ragc.retrieval import HybridRetriever

    retriever = HybridRetriever(store)
    results = retriever.search("How long is a first aid certificate valid?")
    assert results
    assert any(r.chunk.source == "first-aid-1981.md" for r in results)
