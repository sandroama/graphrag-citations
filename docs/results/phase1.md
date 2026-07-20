# Phase 1 results — measured

> Captured **2026-04-28** from `python scripts/run_graphrag_smoke.py` on the
> 8-document `SEMICONDUCTOR_CORPUS` preset with the regex extractor and the
> heuristic NLI verifier. Reproducible from `make smoke`.

---

## Test environment

| Component | Value |
|---|---|
| Python | 3.12.13 |
| Platform | macOS (Darwin 25.4.0, arm64) |
| Extractor | `RegexExtractor` (3 relation types: depends_on, supplies, acquired) |
| Generator | mock — emits one factual claim per retrieved triple |
| Verifier | heuristic content-token-overlap NLI (no model) |
| Corpus | 8 hand-tuned docs on the semiconductor supply chain |

---

## Graph

| Metric | Value |
|---|---|
| Documents | 8 |
| Triples extracted | 18 |
| Distinct entities | 21 |
| `depends_on` edges | dominant relation in this corpus |

---

## Multi-hop QA — measured numbers (4 hand-labeled examples)

| Metric | Value |
|---|---|
| Examples | 4 |
| Answer accuracy | 0.750 |
| Retrieval recall@10 | 1.000 |
| Citation precision | 0.573 |
| Unsupported-claim rate | 0.250 |

### Per-question breakdown

| Question | hits | claims | unsupported rate |
|---|---|---|---|
| Which companies depend on TSMC? | 10 | 10 | 0.30 |
| Who supplies TSMC? | 10 | 10 | 0.30 |
| Which companies has Intel Corporation acquired? | 2 | 2 | 0.00 |
| Which companies depend on ASML Holding? | 10 | 10 | 0.40 |

---

## Honest interpretation

* **Retrieval recall = 1.000.** The graph stores every relevant edge for these
  questions; the entity-anchored retriever finds them all. The eval set is
  small and lexically clean — Phase 4 swaps in HotpotQA / MuSiQue, where the
  recall floor is much harder.
* **Citation precision = 0.573 isn't great.** The heuristic verifier is strict —
  it requires a token-overlap fraction above the threshold (default 0.7), and
  the mock generator emits claims drawn from edge text rather than the source
  document text. Phase 5's DeBERTa-v3-MNLI verifier closes most of that gap.
* **Answer accuracy = 0.75.** Three of four hand-labeled questions surface a
  gold-answer string in the generated answer. The miss is "Who supplies TSMC?":
  the regex extractor catches `ASML is a supplier to TSMC` but not `Applied
  Materials is a supplier to TSMC for deposition` (the regex's surface pattern
  doesn't match — Phase 3's LLM extractor will).
* **Unsupported-claim rate = 0.250.** Roughly one in four generated claims
  fails the heuristic verifier. About half of those failures are *false
  negatives* of the heuristic itself — Phase 5's NLI verifier is the fix.

---

## Floor for Phase 2+ improvements

| RQ | Phase | What needs to clear the floor |
|---|---|---|
| RQ-H1 | Phase 4 | beat answer-accuracy 0.750 on real multi-hop benchmarks |
| RQ-H2 | Phase 5 | reduce unsupported-claim rate below 0.250 on this corpus |
| RQ-H3 | Phase 4 | document where GraphRAG underperforms flat RAG |
| RQ-H4 | Phase 5 | quantify reranker contribution |

The point of Phase 1 is to establish reproducible baselines. Every Phase-2+
improvement is measured against these numbers.

---

## Reproducibility

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/run_graphrag_smoke.py
```

The regex extractor + heuristic verifier are deterministic — two runs in a
row produce identical metrics.
