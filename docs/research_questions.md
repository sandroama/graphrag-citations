# Research Questions — graphrag-citations

This file is the *contract* for what the project must answer. Every ablation
table in `docs/results/` exists to address one of these. If a piece of work
doesn't help answer one of these RQs, it's scope creep.

---

## RQ-H1. Does GraphRAG outperform flat dense RAG on multi-hop QA?

**Hypothesis:** GraphRAG (entity-anchored neighborhood retrieval over a
knowledge graph) outperforms flat dense retrieval on multi-hop QA by ≥10
absolute points exact-match averaged across HotpotQA / 2WikiMultiHop /
MuSiQue.

**Method:**
- Wire HotpotQA, 2WikiMultiHop, MuSiQue dev splits.
- Compare 4 systems: flat dense baseline; hybrid BM25+dense; GraphRAG;
  GraphRAG + cross-encoder reranker.
- Statistical-significance testing (paired bootstrap, p < 0.05).

**Pass criterion:** ≥10 absolute-pt EM lift, averaged across the three
benchmarks, for *at least one* of {GraphRAG, GraphRAG + reranker}.

---

## RQ-H2. What fraction of LLM-generated claims are unsupported?

**Hypothesis:** A real DeBERTa-v3-MNLI verifier reduces unsupported-claim
rate by ≥50% relative vs. naive citation generation, without ≥5pp
helpfulness drop.

**Method:**
- Decompose every generated answer into atomic claims.
- For each claim, run NLI against the cited evidence span.
- Report: claim support rate, unsupported-claim rate, citation precision,
  helpfulness (LLM-as-judge).

**Pass criterion:** ≥50% relative drop in unsupported-claim rate; helpfulness
within 5pp of pre-verification baseline.

---

## RQ-H3. When does GraphRAG underperform?

**Hypothesis:** On single-hop questions, graph traversal adds noise — flat
RAG is as good or better.

**Method:**
- Bucket the test set by question hop-count (1 / 2 / 3 / 4+).
- Report per-bucket EM for flat vs. GraphRAG.
- Build a question-routing layer that picks flat vs. graph by predicted
  hop-count; measure whether routing recovers single-hop loss without
  giving up multi-hop gains.

**Pass criterion:** report a number, no matter what it is. Honest
characterization of the failure mode is the goal.

---

## RQ-H4. Does a cross-encoder reranker improve citation precision?

**Hypothesis:** A BGE cross-encoder reranker on top of GraphRAG retrieval
removes red-herring evidence and lifts citation precision by ≥5pp without
degrading retrieval recall.

**Method:**
- Compare GraphRAG vs. GraphRAG + reranker.
- Report: retrieval recall, citation precision, EM on multi-hop QA.

**Pass criterion:** ≥5pp citation precision lift; recall within 2pp of
pre-rerank baseline.

---

## How RQs map to deliverables

| RQ | Phase | Deliverable file |
|---|---|---|
| RQ-H1 | Phase 4 | `docs/results/phase4_rqh1.md` |
| RQ-H2 | Phase 5 | `docs/results/phase5_rqh2.md` |
| RQ-H3 | Phase 4 | `docs/results/phase4_rqh3.md` |
| RQ-H4 | Phase 4 | `docs/results/phase4_rqh4.md` |

The final consolidated report — `docs/EVALUATION_REPORT.md` — assembles all
four into a single 8-10 page narrative.

---

## A note on rigor

Every result must be:

1. **Reproducible.** Every experiment runs from a `python scripts/...`
   invocation pinned to a config file. No "I made it work in a notebook once."
2. **Statistically honest.** Paired bootstrap + confidence intervals on every
   reported delta. Don't claim a 1-pt EM lift on a 200-example eval set as a
   real effect.
3. **Failure-tolerant.** A result of "GraphRAG is worse on single-hop" is a
   *finding*, not a failure. The paper is stronger when the trade-off is
   honest.
