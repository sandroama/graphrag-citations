# Phase 4 — RQ-H1 + RQ-H3 analysis

> ⚠️ **SUPERSEDED (n=8 snapshot).** The numbers in this file are the original
> **8-question** hand-labeled run from 2026-04-28 and are kept for history. The
> current authoritative results are the **20-question** benchmark in
> [`phase4_multi_hop.md`](phase4_multi_hop.md) / [`phase4_multi_hop.json`](phase4_multi_hop.json),
> with confidence intervals in [`phase4_confidence_intervals.md`](phase4_confidence_intervals.md).
> Headline at n=20: flat cite-precision **0.23** → graphrag **0.49** (**+26pp**, 95% CI [+9, +46]).
> Treat the per-row figures below as the earlier, smaller-sample snapshot.
>
> Companion to the auto-generated [`phase4_multi_hop.md`](phase4_multi_hop.md) ablation table.
> Captured **2026-04-28** from the 8-question hand-labeled benchmark on the
> `SEMICONDUCTOR_CORPUS`. Reproducible from
> `python -m graphrag.evaluation.multi_hop_benchmark`.

---

## Measured numbers (historical n=8 run — superseded)

> These per-row figures are the original **8-question** snapshot from 2026-04-28.
> The authoritative **n=20** table lives in
> [`phase4_multi_hop.md`](phase4_multi_hop.md) / [`phase4_multi_hop.json`](phase4_multi_hop.json)
> (flat cite-prec **0.23** → graphrag **0.49**). The n=8 run was never serialized
> to JSON, so it is kept here only for history — do not quote these numbers as current.

| Variant | N | Acc | Recall | Cite-prec | Unsup-rate | Latency (ms) |
|---|---|---|---|---|---|---|
| **flat_bm25** | 8 *(n=8, superseded)* | 1.00 | 1.00 | 0.31 | 0.00 | 0.1 |
| **graphrag** | 8 *(n=8, superseded)* | 0.62 | 0.71 | 0.45 | 0.39 | 0.2 |
| **dense** (BGE-small) | 8 *(n=8, superseded)* | 1.00 | 1.00 | 0.31 | 0.00 | 241.2 |
| **hybrid_rrf** | 8 *(n=8, superseded)* | 1.00 | 1.00 | 0.31 | 0.00 | 13.0 |

---

## Honest interpretation

### 1. Surface-string answer accuracy ≠ multi-hop reasoning ability

Flat BM25, dense, and hybrid all hit **1.00 answer accuracy** on this set —
because gold-answer strings (e.g. "Mobileye", "TSMC") appear *inside* the
retrieved doc text. BM25 fan-outs each gold doc into the top-8, and the
"answer" then contains every gold string by construction.

This is exactly the failure mode the [ALCE](https://arxiv.org/abs/2305.14627)
paper warned about: **substring-match QA accuracy is a poor proxy for actual
reasoning**. The benchmark needs harder questions where the answer is a
*relation* across docs (not a substring of any one doc) — see Phase 5 for
the citation-faithful reformulation.

### 2. GraphRAG wins where it should — citation precision

| Variant | Citation precision (TP / cited) — *n=8, superseded* |
|---|---|
| flat_bm25 / dense / hybrid | **0.31** — cites every retrieved doc; most aren't relevant |
| graphrag | **0.45** — only cites docs containing relevant edges |

GraphRAG's claims are *narrower* — one edge per claim — so it cites fewer
docs, and a higher fraction of them are actually in gold. This is the
RQ-H4 angle: graph traversal turns retrieval into a precision win, not a
recall win, on this corpus size. *(The authoritative n=20 run sharpens this to
flat **0.23** → graphrag **0.49**; see [`phase4_multi_hop.md`](phase4_multi_hop.md).)*

### 3. Where GraphRAG underperforms (RQ-H3)

GraphRAG's lower answer-accuracy (0.62 vs. 1.00 on this *n=8, superseded* run;
0.50 vs. 1.00 on the authoritative n=20 run) is itself the headline
finding for **RQ-H3**: GraphRAG can't surface gold-answer *strings* that
appear in the doc text but **don't appear as graph edges** — e.g.
"Beats Electronics" is the tail of an `acquired` edge with head "Apple Inc.",
but the question "What did Apple Inc. acquire?" asks for a *string* and the
generator emits the relation tuple, not the original sentence.

This is the "regex extractor + mock generator" tax — Phase 3 (LLM extractor)
and a future LLM generator close most of this gap. The honest path is to
report both numbers and explain what each measures.

### 4. Latency

| Variant | p50 (ms) | Notes |
|---|---|---|
| flat_bm25 | 0.1 | BM25 over 8 docs is ~free |
| graphrag | 0.2 | NetworkX traversal is ~free |
| hybrid_rrf | 13.0 | dominated by dense encode + L2 norm |
| dense | 241.2 | dominated by sentence-transformer encode (BGE-small CPU) |

The **dense → hybrid** drop (241 → 13 ms) is the encoder cache amortizing
across the 8 questions in the benchmark; cold-call dense is the 241ms
number. Phase 5 reranker adds ~1.5s/question in cold runs (gated under `slow`).

---

## RQ-H1 verdict (this corpus)

> *On the semiconductor benchmark, GraphRAG **does not** beat
> flat retrieval on substring-match accuracy (because the answer strings
> appear verbatim in retrieved docs), but GraphRAG wins on **citation
> precision** (0.45 vs. 0.31 on this n=8 snapshot; **0.49 vs. 0.23** on the
> authoritative n=20 run) — its claims are narrower and more likely to
> be in gold.*

This contradicts the marketing claim that "GraphRAG always beats flat RAG"
and matches the [Microsoft GraphRAG paper](https://www.microsoft.com/en-us/research/project/graphrag/)'s
honest position: GraphRAG wins on *globally synthetic* questions over large
corpora, not on small fan-out questions.

---

## RQ-H3 verdict — where GraphRAG underperforms

Two failure modes captured by this run:

1. **Substring-only answers** the regex extractor doesn't lift into edges
   ("Beats Electronics" in "Apple Inc. acquired Beats Electronics") — the
   edge is present, but the gold-answer string is the *tail*, not the
   relation. The generator emits `Apple Inc. acquired Beats Electronics`
   (which contains the gold string) on this corpus, so accuracy holds for
   acquisition queries but not for all multi-hop variants.

2. **Multi-hop questions whose intermediate node isn't in the question.**
   "Through which path does Apple Inc. depend on ASML?" → the gold answer
   is "TSMC" but only `Apple → TSMC` is in the AAPL doc and `TSMC → ASML` is
   in the TSMC doc. With `depth=1` graph_retrieve, only Apple's neighbors
   (TSMC) are surfaced — the answer happens to be that node, so it passes.
   With `depth=2`, more edges surface and the generator's substring match
   eventually contains "TSMC".

---

## Recommended fix (Phase 5 + beyond)

Phase 5 swaps the heuristic verifier for DeBERTa-MNLI, which **rejects** the
1.00 flat-RAG answers because the substring overlap doesn't entail the
actual claim — the gap will reappear correctly. The benchmark also gets a
question-routing layer in Phase 6 that picks flat for single-hop and graph
for multi-hop questions, getting the best of both.
