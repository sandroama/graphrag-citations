# Usage — graphrag-citations

Practical cookbook. For *what is this* see [`README.md`](../README.md); for *how is it built* see [`architecture.md`](architecture.md); for *what was measured* see [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md).

## Setup (one-time)

```bash
git clone https://github.com/sandroama/graphrag-citations.git && cd graphrag-citations
python3.12 -m venv .venv && source .venv/bin/activate
make install-dev
```

The default verifier is **heuristic content-token-overlap** — fast, deterministic, no model download. The DeBERTa-v3-MNLI verifier is opt-in via `GRAPHRAG_VERIFIER=deberta` (no extra install — `transformers`/`torch`/`sentence-transformers` are core deps; the `cross-encoder/nli-deberta-v3-base` weights download ~440 MB on first use). Phase 5 measured it as **22,555× slower for a 2.3pp delta**, so heuristic is the recommended triage.

## Common workflows

### 1. Run the smoke test (≤30s, CPU only)

```bash
make smoke
```

End-to-end on the bundled 8-document semiconductor corpus (Apple, NVIDIA, AMD, TSMC, ASML, Samsung, Intel, Qualcomm, Meta): regex entity extraction → 21 entities · 18 triples · 3 relations → graph store → BM25 + GraphRAG retrieval → mock LLM with citation tags → heuristic verifier → multi-hop QA + citation-precision metrics.

### 2. Live demo

```bash
make api      # FastAPI on http://localhost:8000   /docs for Swagger UI
make ui       # Streamlit on http://localhost:8501
```

The dashboard has 4 tabs: **Demo · vs. flat RAG · Methodology · About**. The "vs. flat RAG" tab toggles GraphRAG on/off and shows the **+26pp citation-precision lift** from Phase 4 (flat 0.23 → graphrag 0.49, n=20).

### 3. Load a corpus

```bash
curl -X POST http://localhost:8000/v1/load \
  -H "Content-Type: application/json" \
  -d '{
    "docs": [
      {"doc_id": "AAPL-2024-Q1", "text": "Apple acquired Pixelmator in 2024 to strengthen its iPad creative suite."},
      {"doc_id": "NVDA-2024-Q1", "text": "NVIDIA depends on TSMC for advanced node fabrication."}
    ]
  }'
```

Returns counts: `{n_docs, n_entities, n_edges}`. The regex extractor recognizes **3 relation types**: `depends_on`, `supplies`, `acquired`.

### 4. Ask a multi-hop question

```bash
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who supplies the company that NVIDIA depends on?", "top_k": 5}'
```

Returns:
- `answer` — generated text with `[doc_id]` citation tags inline
- `claims` — per-claim verification: `{text, evidence_doc_ids, supported, coverage_ratio}`
- `unsupported_rate` — fraction of claims that failed the heuristic verifier

This is the **Phase 4 multi-hop pattern**: GraphRAG anchors retrieval by entity edges; flat dense retrieval can't follow the chain.

### 5. Inspect the graph

```bash
curl http://localhost:8000/v1/graph
```

Returns `{triples: [{head, relation, tail, doc_id, …}]}`. Useful for debugging when an answer cites the wrong evidence — you can verify the entity edges that anchored retrieval.

### 6. Run the eval harness

```bash
curl -X POST http://localhost:8000/v1/eval \
  -H "Content-Type: application/json" \
  -d '[
    {"question": "Who supplies NVIDIA?", "gold_answers": ["TSMC"], "gold_doc_ids": ["NVDA-2024-Q1"]}
  ]'
```

Returns aggregate metrics: substring-accuracy, citation-precision@k, recall@k, unsupported-rate. Used by Phase 4 to compare flat vs. GraphRAG retrievers.

### 7. Reproduce the verifier comparison

```bash
python scripts/run_phase5_verifier_compare.py   # DeBERTa weights download (~440 MB) on first use
# writes docs/results/phase5_verifier.{json,md}
```

Phase 5 finding: **DeBERTa-MNLI agrees with the heuristic within 2.3pp at 22,000× the latency cost** — published as a deliberate cost-quality trade-off, not buried.

## Tips

- **Start with the bundled `SEMICONDUCTOR_CORPUS` preset** (`from graphrag.ingestion.presets import SEMICONDUCTOR_CORPUS, SAMPLE_QUESTIONS`) — it has hand-picked multi-hop questions designed to break flat retrieval.
- **The regex extractor is intentionally simple** — Phase 2's planned upgrade swaps it for a small fine-tuned NER + relation-classification model. The contract (`Triple{head, relation, tail, doc_id}`) doesn't change.
- **Citation tags survive answer generation**. `generate_from_graph_hits` always emits `[doc_id]` markers; the verifier matches them against retrieved evidence.
- **The graph is in-memory NetworkX**. Production deployment: swap `networkx_store.py` for Neo4j or DuckDB-with-graph-extensions.
- **`unsupported_rate` is the calibration knob**. A high value at high quality means the verifier is too strict; a low value at low quality means it's rubber-stamping. Phase 1 baseline: 0.250 unsupported at 0.750 accuracy.
