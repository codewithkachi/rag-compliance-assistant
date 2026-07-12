# RAG Compliance Assistant

![CI](https://github.com/codewithkachi/rag-compliance-assistant/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Grounded question answering over UK health and safety guidance with a
**citation on every factual statement**, hybrid retrieval, and an
evaluation harness that runs as a CI quality gate. In a compliance
setting an unsourced answer is worse than no answer, so the pipeline is
built around one rule: **cite or refuse**.

```jsonc
// POST /ask {"question": "Within how many days must an over-seven-day injury be reported?"}
{
  "answer": "If a worker is incapacitated for more than seven consecutive days ...
             the incident must be reported within 15 days of the accident. [1]",
  "refused": false,
  "citations": [{"marker": 1, "source": "riddor-2013-reporting.md",
                 "section": "Over-seven-day incapacitation"}],
  "retrieval": [{"chunk_id": "riddor-2013-reporting.md#2-...", "found_by": ["vector", "bm25"], "score": 0.0325}]
}
```

## Evaluated, not vibes

`python -m ragc.run_eval` scores retrieval and answers against a
16-question golden set, and CI fails if quality regresses. Current
results with the offline providers:

| Configuration | hit@4 | MRR |
|---|---:|---:|
| Vector only | 0.938 | 0.906 |
| BM25 only | 1.000 | 1.000 |
| **Hybrid (RRF)** | **1.000** | 0.938 |

| Answer metric | Value |
|---|---:|
| Valid citation rate | 1.00 |
| Refusal on out-of-corpus questions | works (tested) |

BM25 wins on this corpus because compliance questions share exact
vocabulary with the regulations ("specified injuries", "prohibition
notice"). That is itself a finding: hybrid search matters most when user
phrasing drifts from document phrasing, and the harness exists precisely
to check the trade-off on *your* corpus instead of assuming.

## Guardrails

1. **Low retrieval confidence -> refuse.** Below a fused-score floor the
   assistant answers "I cannot answer that from the provided sources."
2. **Citation verification.** Every `[n]` marker in the generated answer
   is checked against the retrieved set; a marker pointing nowhere, or an
   answer with no citations at all, is replaced by a refusal. Tested with
   deliberately misbehaving LLM stubs.

## Provider architecture (why this repo works offline)

Everything sits behind two one-method interfaces:

| | Offline (default, CI) | Production |
|---|---|---|
| Embeddings | deterministic hashed TF (`RAGC_EMBEDDINGS=local`) | OpenAI `text-embedding-3-small` |
| LLM | extractive mock (`RAGC_LLM=mock`) | OpenAI `gpt-4o-mini` or Ollama |
| Vector store | SQLite + exact numpy cosine | same interface; pgvector swap is one module |

The mock LLM answers by extracting the most relevant sentences from the
retrieved context and citing them, which keeps the *entire* system
(prompting, citation checking, eval, API) executable and CI-testable with
zero credentials. Set two env vars and the same code runs real models.

BM25 and PSI-style plumbing are implemented directly
([bm25.py](src/ragc/bm25.py) is ~40 lines) rather than imported, because
retrieval scoring is the core of the system and should be understood, not
wrapped.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m ragc.ingest       # chunk + embed the corpus
PYTHONPATH=src python -m ragc.run_eval     # evaluation harness
python -m pytest tests -q                  # 16 tests, fully offline
uvicorn ragc.api:app --app-dir src --port 8080

# with real models:
RAGC_LLM=openai RAGC_EMBEDDINGS=openai OPENAI_API_KEY=... python -m ragc.ingest
```

## Corpus

Five plain-language summaries of core UK health and safety law (HSWA
1974, RIDDOR 2013, PUWER 1998, Fire Safety Order 2005, First-Aid
Regulations 1981), written for this project. The pipeline is
corpus-agnostic: drop any `.md` files into `corpus/` and re-ingest.

## Repo tour

```
src/ragc/
  chunking.py     paragraph-aware chunks with section labels for citations
  embeddings.py   provider interface: local hashed TF / OpenAI
  bm25.py         BM25 Okapi from scratch
  store.py        SQLite + numpy exact vector search
  retrieval.py    hybrid search with reciprocal rank fusion
  llm.py          mock / OpenAI / Ollama providers
  pipeline.py     retrieve -> generate -> verify citations or refuse
  run_eval.py     golden-set harness (the CI quality gate)
  api.py          FastAPI: /ask, /health
eval/golden_set.jsonl   16 questions with expected sources and phrases
corpus/                 the documents
tests/                  16 tests incl. misbehaving-LLM guardrail tests
```

---

Built by [Onyeka Ogbonna](https://onyekaogbonna.com) · MSc Applied Data
Science · [LinkedIn](https://linkedin.com/in/onyekaogbonna)
