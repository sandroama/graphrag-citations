# API Reference — graphrag-citations

OpenAPI 3.1 spec at [`openapi.json`](openapi.json) and live at `http://localhost:8000/openapi.json`. Swagger UI: `http://localhost:8000/docs`.

**Base URL**: `http://localhost:8000`.
**Auth**: none in dev.
**State**: process-local `_state = {"docs": [...], "store": GraphStore}`. Restarting the server drops the loaded corpus.

---

## `GET /health` · meta

Liveness probe + corpus / graph cardinality.

**Response 200** — `HealthResponse`
```json
{
  "status": "ok",
  "version": "0.1.0",
  "n_docs": 8,
  "n_entities": 21,
  "n_edges": 18
}
```

---

## `POST /v1/load` · index

Load documents, run regex-based triple extraction, build the in-memory graph store. Replaces any previously loaded corpus.

**Request** — `LoadRequest`
| Field | Type | Required | Notes |
|---|---|---|---|
| `docs` | `LoadDoc[]` | ✓ | At least one document. |
| `docs[].doc_id` | string | ✓ | Stable identifier; used as the citation tag. |
| `docs[].text` | string | ✓ | Raw text. `min_length=1`. |

**Response 200**
```json
{"n_docs": 8, "n_entities": 21, "n_edges": 18, "relations": ["depends_on", "supplies", "acquired"]}
```

---

## `GET /v1/graph` · index

Return the current graph as a flat list of triples. Useful for client-side visualization (the Streamlit dashboard renders this with `streamlit-agraph`).

**Response 200**
```json
{
  "triples": [
    {"head": "NVIDIA", "relation": "depends_on", "tail": "TSMC", "doc_id": "NVDA-2024-Q1"},
    {"head": "TSMC", "relation": "supplies", "tail": "Apple",  "doc_id": "AAPL-2024-Q1"}
  ]
}
```

---

## `POST /v1/ask` · qa

Multi-hop question answering with verified citations. Pipeline: graph-anchored retrieval → mock-LLM generation with citation tags → heuristic verifier on each claim.

**Request** — `AskRequest`
| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | string | ✓ | `min_length=1`. |
| `top_k` | int | — | Retrieval pool size. Default `5`. |

**Response 200** — `AskResponse`
| Field | Type | Notes |
|---|---|---|
| `answer` | string | Generated text with inline `[doc_id]` citations. |
| `claims` | `ClaimOut[]` | Per-claim verification (see below). |
| `unsupported_rate` | float | Fraction of claims that failed the verifier in `[0, 1]`. |

**`ClaimOut`**
| Field | Type | Notes |
|---|---|---|
| `text` | string | The claim sentence. |
| `evidence_doc_ids` | string[] | Cited docs from retrieval. |
| `supported` | bool | True if `coverage_ratio ≥ threshold`. |
| `coverage_ratio` | float | Content-token overlap with cited evidence in `[0, 1]`. |

---

## `POST /v1/eval` · eval

Run the multi-hop benchmark on a list of QA examples; return aggregate metrics.

**Request body** — `list[QAExample]` (loose dict)
```json
[
  {
    "question": "Who supplies the company NVIDIA depends on?",
    "gold_answers": ["TSMC"],
    "gold_doc_ids": ["NVDA-2024-Q1", "TSMC-2024-Q4"]
  }
]
```

**Response 200**
```json
{
  "n_questions": 1,
  "substring_accuracy": 1.0,
  "citation_precision_at_5": 0.49,
  "citation_recall_at_5": 1.0,
  "unsupported_rate": 0.25
}
```

The Phase 4 finding: **GraphRAG retrieval lifts citation-precision from 0.23 → 0.49 (+26pp)** vs. flat dense (n=20, 95% CI [+9.0pp, +45.6pp]; see [`docs/results/phase4_multi_hop.json`](results/phase4_multi_hop.json)); flat wins on substring accuracy because dense retrievers find lexically-similar but unrelated passages that contain the gold span.

---

## Error model

```json
{"detail": "no documents loaded — POST /v1/load first"}
```

| Status | Meaning |
|---|---|
| `200` | Success |
| `400` | No corpus loaded yet |
| `422` | Pydantic validation failure |
| `500` | Internal pipeline error |

---

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `GRAPHRAG_VERIFIER` | `heuristic` | `heuristic` or `deberta` (no extra install — downloads `cross-encoder/nli-deberta-v3-base` weights on first use). |
| `GRAPHRAG_RETRIEVER` | `graphrag` | `graphrag` (entity-anchored) or `flat` (BM25 baseline). |
| `GRAPHRAG_THRESHOLD` | `0.5` | Verifier coverage threshold for `supported=true`. |
| `GRAPHRAG_LOG_LEVEL` | `INFO` | Loguru level. |

---

## Regenerating this file

```bash
# from projects/
make openapi   # writes openapi.json for all FastAPI services
```
