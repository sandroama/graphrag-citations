# Architecture

## Layered design

```
                ┌──────────────────────┐
                │   FastAPI service    │  /v1/load  /v1/ask  /v1/graph  /v1/eval
                └──────────┬───────────┘
                           │
        ┌──────────────────┼─────────────────────┐
        ▼                  ▼                     ▼
   ┌──────────┐      ┌────────────┐        ┌────────────┐
   │ Question │      │  Generator │        │ Verifier   │
   │ Router   │      │  (LLM)     │        │ (NLI)      │
   └────┬─────┘      └──────┬─────┘        └────┬───────┘
        │                   │                   │
        └───────────┬───────┴─────────┬─────────┘
                    ▼                 ▼
            ┌────────────────────────────┐
            │      Retrieval Layer       │
            │  Flat (BM25 + dense)       │
            │  GraphRAG (entity-anchored)│
            │  + cross-encoder reranker  │
            └─────────────┬──────────────┘
                          │
                ┌─────────┴─────────┐
                ▼                   ▼
         ┌──────────┐        ┌─────────────┐
         │  Graph   │        │ Vector idx  │
         │ Networkx │        │ Qdrant /    │
         │  (dev) / │        │ FAISS       │
         │  Neo4j   │        │             │
         │  (prod)  │        │             │
         └─────┬────┘        └──────┬──────┘
               │                    │
               └─────┬──────────────┘
                     ▼
            ┌───────────────────┐
            │ Entity Extractor  │  Regex baseline / LLM-based / coref
            └─────────┬─────────┘
                      │
                      ▼
            ┌────────────────────┐
            │   Document loader  │  txt / md / jsonl / SEC EDGAR
            └────────────────────┘
```

## Why this layout

- **Each box is independently swappable.** Flat retrieval ↔ hybrid ↔ GraphRAG;
  regex extractor ↔ LLM-based extractor; heuristic verifier ↔ DeBERTa-MNLI.
  Each Phase replaces *one* box and reports the lift attributable to that
  swap.
- **Each box is individually evaluable.** Extraction has precision/recall;
  retrieval has recall@k / MRR; QA has EM/F1; citation has precision/recall.
- **The graph and the vector index are siblings.** A question router decides
  which to hit (or both). For multi-hop questions the graph dominates; for
  single-hop, the flat index does.
- **The smoke contract.** Every phase ends with `make smoke` running
  end-to-end on a synthetic corpus — no model can break the smoke without
  breaking CI.

## Data flow per question

```
question
   │
   ▼
question_router  ─►  {single-hop, multi-hop} ─►  picks flat or graph retrieval
   │
   ▼
retrieval        ─►  candidate evidence (chunks or graph edges)
   │
   ▼
reranker         ─►  re-orders by cross-encoder score
   │
   ▼
generator (LLM)  ─►  produces answer with claim-level citation tags
   │
   ▼
claim_decomposer ─►  splits answer into atomic claims
   │
   ▼
nli_verifier     ─►  per-claim entailment check against cited evidence
   │
   ▼
answer + verified citations + unsupported-claim flags
```

## Module ownership of the RQs

| Module | Owns |
|---|---|
| `extraction/` | extraction precision/recall (Phase 3) |
| `graph/` | graph quality (Phase 1–2) |
| `retrieval/` | RQ-H1 (multi-hop), RQ-H4 (reranker) |
| `verification/` | RQ-H2 (citation faithfulness) |
| `evaluation/` | every RQ — runs the benchmarks |

This separation means a regression in any one module is *visible* —
its eval numbers move, while everything downstream stays steady.

---

## Visual diagrams (Mermaid)

These render natively on GitHub. The ASCII pipeline above is the portable equivalent for plain-text viewers.

### Index build flow

```mermaid
flowchart LR
    DOCS[Documents<br/>txt / md / jsonl] --> LOAD[ingestion/loader]
    LOAD --> EXT[extraction/regex_extractor<br/>3 relations: depends_on, supplies, acquired]
    EXT --> TRIPLES[(Triples<br/>head, relation, tail, doc_id)]
    TRIPLES --> GS[graph/networkx_store]
    GS --> JSON[(graph.json<br/>persistable)]

    classDef store fill:#fef3c7,stroke:#a16207
    class TRIPLES,JSON store
```

### Multi-hop ask flow (GraphRAG vs flat baseline)

```mermaid
flowchart TD
    Q[Question] --> ROUTE{retriever}
    ROUTE -->|graphrag| GR[graph_retrieve<br/>entity-anchored walk]
    ROUTE -->|flat| FL[flat_dense<br/>BM25 / dense baseline]

    GR --> HITS[(Hits with anchored_entities)]
    FL --> HITS

    HITS --> GEN[generate_from_graph_hits<br/>citation tags inline]
    GEN --> ANS[Answer with doc_id markers]
    ANS --> VER[verifier<br/>heuristic OR DeBERTa-MNLI]
    VER --> CLAIMS[(per-claim verification:<br/>supported, coverage_ratio)]

    classDef win fill:#dcfce7,stroke:#15803d,stroke-width:2px
    class GR win

    GR -. +26pp citation precision .-> METRIC[(Phase 4 metric)]
```

### Verifier cost-quality trade-off (Phase 5)

```mermaid
flowchart LR
    CLAIM[Generated claim] --> H[heuristic verifier<br/>token overlap]
    CLAIM --> D[DeBERTa-v3-MNLI<br/>22555× slower]
    H -. 0.659 support .-> DELTA[(2.3pp delta)]
    D -. 0.636 support .-> DELTA
    DELTA --> CONC[Recommendation:<br/>heuristic for triage<br/>DeBERTa for spot-checks]

    classDef fast fill:#dcfce7,stroke:#15803d
    classDef slow fill:#fee2e2,stroke:#b91c1c
    class H fast
    class D slow
```

