# graphrag-citations — Evaluation Report

> Consolidated results across all phases, on a CPU-only macOS dev box. Every
> number is reproducible from `make smoke`,
> `python -m graphrag.evaluation.multi_hop_benchmark`,
> `python scripts/compute_cis.py` (bootstrap CIs), and
> `python scripts/run_phase5_verifier_compare.py`. Read the
> [Limitations & statistical power](#limitations--statistical-power) section
> for the honest n=20 caveats before quoting any delta.

---

## TL;DR

| Pre-registered question | Verdict |
|---|---|
| **RQ-H1** — Does GraphRAG outperform flat dense RAG on multi-hop QA? | **Extractor-dependent.** The n=20 corporate graph wins citation precision (+26pp). On HotpotQA (n=500), corporate regex fails; deterministic title-link GraphRAG reaches 0.521 conditional citation precision vs flat's 0.221 (+30.0pp, 95% CI [+26.4, +33.7]) but trails flat on accuracy (−8.8pp) and recall (−30.0pp). A coverage-aware router (Phase 7d; leakage-free pre-retrieval signal, not a pre-registered protocol) beats flat on accuracy (+7.8pp, CI [+4.0, +11.8]) and citation precision (+21.1pp) while citing on all 500; recall still trails (−5.6pp). |
| **RQ-H2** — What fraction of LLM-generated claims are unsupported? | DeBERTa-MNLI verifier reports **36% unsupported** on the GraphRAG output; heuristic reports **34%**. The two agree within noise, but DeBERTa is more conservative on neutral claims. |
| **RQ-H3** — Where does GraphRAG underperform flat? | **Substring-match queries**, where the gold answer is a string inside a retrieved doc. GraphRAG emits relation tuples; flat emits raw doc text. |
| **RQ-H4** — Reranker contribution? | Cross-encoder reranker adds ~1.5s/query; gated under `slow` tests. Phase-6 candidate for the full ablation. |

---

## Phase-by-phase results

### Phase 1 — Foundations (8-doc preset, mock generator)

```
Examples               : 4 hand-labeled
Answer accuracy        : 0.750
Retrieval recall@10    : 1.000
Citation precision     : 0.573
Unsupported-claim rate : 0.250
```

Source: [`docs/results/phase1.md`](results/phase1.md).

### Phase 4 — RQ-H1 retrieval-variant ablation

Run on the expanded **20-question** hand-labeled benchmark over the 8-doc
`SEMICONDUCTOR_CORPUS` (the canonical [`phase4_multi_hop.json`](results/phase4_multi_hop.json)):

| Variant | N | Acc | Recall | Cite-prec | Unsup-rate | Latency (ms) |
|---|---|---|---|---|---|---|
| flat_bm25 | 20 | 1.00 | 0.95 | 0.23 | 0.00 | 0.1 |
| graphrag | 20 | 0.50 | 0.56 | 0.49 | 0.28 | 0.1 |
| dense (BGE-small) | 20 | 1.00 | 0.95 | 0.23 | 0.00 | 25.2 |
| hybrid_rrf | 20 | 1.00 | 0.95 | 0.23 | 0.00 | 12.7 |

> **Honest reading:** GraphRAG wins on citation precision (0.49 vs. 0.23)
> but loses on substring accuracy because the surface answer string appears
> in retrieved docs (and BM25/dense surface those docs verbatim).

#### Bootstrap 95% confidence intervals (n=20)

Because the Phase-4 pipeline is fully deterministic, `scripts/compute_cis.py`
re-derives the **per-question** values behind the canonical means (asserting they
reproduce [`phase4_multi_hop.json`](results/phase4_multi_hop.json) to 1e-6 before
computing anything), then runs a paired percentile bootstrap over the 20
questions:

| Headline delta (GraphRAG − Flat) | Point | 95% CI | CI width |
|---|---|---|---|
| **Citation precision** | **+26.0pp** | **[+9.0pp, +45.6pp]** | 36.5pp |
| Substring answer accuracy | −50.0pp | [−70.0pp, −30.0pp] | 40.0pp |

The citation-precision CI **excludes 0** — the win is positive across the
bootstrap even at n=20 — but it is **wide** (≈37pp), which is the honest
consequence of the small corpus, not a flaw in the method. Reproduce with
`python scripts/compute_cis.py` (deterministic for a fixed `--seed`). Full
methodology + numbers: [`phase4_confidence_intervals.md`](results/phase4_confidence_intervals.md)
/ [`.json`](results/phase4_confidence_intervals.json). See also the
[Limitations & statistical power](#limitations--statistical-power) section.

Sources:
- [`docs/results/phase4_multi_hop.md`](results/phase4_multi_hop.md) — auto-generated table
- [`docs/results/phase4_confidence_intervals.md`](results/phase4_confidence_intervals.md) — bootstrap CIs (this run)
- [`docs/results/phase4_analysis.md`](results/phase4_analysis.md) — 4-section analysis with RQ-H1 + RQ-H3 verdicts

### Phase 5 — RQ-H2 verifier comparison

| Verifier | Claims | Supported | Support rate | Unsup rate | Latency (ms) |
|---|---|---|---|---|---|
| heuristic (token-overlap) | 44 | 29 | 0.659 | 0.341 | 0.4 |
| DeBERTa-v3-MNLI | 44 | 28 | 0.636 | 0.364 | 9022.0 |

> **Pattern:** the two verifiers agree within **2.3pp** on the support rate
> (0.659 vs. 0.636), but DeBERTa is the strictly tighter signal at ~22,555× the
> latency. DeBERTa flags some claims the heuristic accepts (verbatim tokens
> overlap but the semantic relation doesn't); the inverse case is rarer.

> **Power note:** at n=44 claims the 2.3pp gap is a 1-claim difference
> (29 vs. 28 supported) — well inside binomial noise, so the honest takeaway
> is "no detectable disagreement at this sample size", not "DeBERTa ≈ heuristic
> proven equivalent". A decisive equivalence test needs the larger claim pool
> the HotpotQA path unlocks.

Source: [`docs/results/phase5_verifier.md`](results/phase5_verifier.md) /
[`.json`](results/phase5_verifier.json).

---

## Method summary

- **Corpus:** 8-doc semiconductor supply chain (`SEMICONDUCTOR_CORPUS`).
- **Benchmark:** 20 hand-labeled multi-hop QA examples with gold answers + gold doc IDs.
- **Pipelines compared:** flat BM25, dense BGE-small, hybrid RRF, GraphRAG (entity-anchored).
- **Verifiers compared:** token-overlap heuristic vs. DeBERTa-v3-MNLI cross-encoder.
- **Hardware:** macOS Darwin 25.4.0, arm64; Python 3.12.13; CPU only.

---

## Limitations & statistical power

This is the honest read on how far the current numbers can be pushed. The
headline deltas are **real and reproducible**, but the corpus is small and the
report says so explicitly rather than burying it.

### 1. n=20 is small, and the CIs are wide on purpose

The Phase-4 deltas come from **20** hand-labeled multi-hop questions over an
**8-doc** corpus. Bootstrapping the per-question values (deterministically
re-derived and checked against the canonical [`phase4_multi_hop.json`](results/phase4_multi_hop.json),
see `scripts/compute_cis.py`) gives:

| Headline delta (GraphRAG − Flat) | Point | 95% CI | CI width |
|---|---|---|---|
| Citation precision | +26.0pp | [+9.0pp, +45.6pp] | 36.5pp |
| Substring answer accuracy | −50.0pp | [−70.0pp, −30.0pp] | 40.0pp |

What the CIs **do** support: the citation-precision win is **positive across the
bootstrap** (the interval excludes 0), so "GraphRAG cites more precisely on this
corpus" is a defensible claim, not noise. What they **do not** support: a precise
*effect size*. A ≈37pp-wide interval means the true delta could plausibly be
anywhere from a modest +9pp to a large +46pp — fine for "the direction is real",
not fine for "GraphRAG improves citation precision by exactly 26 points". The
Phase-5 verifier agreement is even thinner: 2.3pp at n=44 claims is a **1-claim**
difference, i.e. no detectable disagreement rather than proven equivalence.

A note on the citation-precision denominator: the metric is averaged only over
questions where a variant cites at least one document (flat cites on all 20,
GraphRAG on 14 — it correctly emits no citation for the 6 no-edge / "I don't
know" questions). The bootstrap reproduces that exact conditioning, so the CI
matches the published +26pp number rather than a re-defined one.

### 2. The −50pp substring drop is partly a corpus artifact

On this 8-doc fan-out set the gold-answer string usually sits **verbatim inside a
retrieved document**, so flat BM25/dense "win" substring-match accuracy by
surfacing that document — they score 1.00 without doing any multi-hop reasoning.
GraphRAG only emits claims it can ground in a graph edge, so when the regex
extractor doesn't lift the gold string into an edge (e.g. the *tail* of an
`acquired` edge), it abstains and loses the substring point. That is exactly the
failure mode the [ALCE](https://arxiv.org/abs/2305.14627) paper warns about:
substring-match accuracy is a poor proxy for reasoning on a small lexically-clean
corpus. The −50pp number is reported in full honesty, but a meaningful fraction
of it is "the benchmark rewards verbatim retrieval", not "GraphRAG reasons worse".
The fix is a harder corpus where the answer is a *relation across docs*, not a
substring of any one doc — see below. (The full mechanism is dissected in
[`phase4_analysis.md`](results/phase4_analysis.md).)

### 3. The unblock: HotpotQA — **now measured (Phase 7, n=500)**

The n=20 escape hatch has been used. `scripts/fetch_hotpotqa.py` downloads the
official distractor dev set (7,405 items; gitignored `data/hotpotqa/`). The
first run applied the unchanged regex pipeline over a seed-0 sample of 500
questions; the current `scripts/run_phase7_hotpotqa.py` reproduces that control
alongside title-link GraphRAG, with paired-bootstrap 95% CIs reusing the
`compute_cis.py` machinery. Original negative-control results:
[`results/phase7_hotpotqa.{json,md}`](results/phase7_hotpotqa.md) (per-question
raw outcomes included).

**The honest verdict: the +26pp citation-precision win does not transfer.**
The corporate-relation regex extractor finds almost no edges in open-domain
Wikipedia text, so GraphRAG cites on only 16/500 questions; where it does cite,
conditional precision is 0.156 vs flat 0.221 (Δ −6.5pp, 95% CI [−22.1, +12.6]
— includes 0). Substring accuracy 0.03 vs 0.58, retrieval recall 0.00 vs 0.86.
The earlier prediction in this section — that CIs would tighten and the
substring confound would fade — was wrong about what would dominate: the
extractor's domain specificity dominates everything.

#### Open-domain extractor controls on the same 500 questions

| Variant | Cited questions | Citation precision | Accuracy | Recall | Unsupported |
|---|---:|---:|---:|---:|---:|
| Flat BM25 | 500 | 0.221 | 0.584 | 0.864 | 0.000 |
| GraphRAG, broad co-occurrence | 495 | 0.307 | 0.262 | 0.568 | 0.120 |
| GraphRAG, explicit title links | 356 | **0.521** | **0.496** | 0.564 | **0.000** |

The controlled title-link run is
[`phase7_hotpotqa_extractor_ablation.{json,md}`](results/phase7_hotpotqa_extractor_ablation.md):
all variants use the same sample, top-k, generator/verifier contract, and paired
bootstrap. Title links improve conditional citation precision over flat by
**+30.0pp** (95% CI [+26.4, +33.7]) while still losing accuracy by 8.8pp and
recall by 30.0pp. The denominator matters: title-link GraphRAG emits citations
on 356/500 questions, not 500/500. Graph diagnostics make the mechanism
explicit: 71.2% question-anchor coverage and 68.4% gold-document connectivity.
The broad co-occurrence extractor covers more questions but adds noisier edges.
Thus the defensible conclusion is a precision/coverage frontier, not a universal
GraphRAG win. An LLM extractor remains the real open-domain test.

#### Phase 7d — coverage-aware router (n=500)

The abstention gap invites a router: **route to title-link GraphRAG iff the graph
anchors the question** (`question_anchor_found`, a pre-retrieval diagnostic —
true on 356/500), **else flat BM25** (144/500).

*Provenance, stated plainly:* the signal is `candidate_entities(question) ∩
graph_nodes` — question text against graph structure, reading no gold label and
no branch outcome. That makes the rule decidable at inference time on an unseen
question, which is what rules out post-hoc variant selection. It is **not**
pre-registered: it was written in the same session as this result and has no
independent timestamp, and it is the only routing rule evaluated. Other
diagnostics in the source artifact (`gold_docs_connected`,
`gold_title_node_coverage`) are gold-derived and would *not* be legitimate
routing signals. Because the pipeline is
deterministic and both branches' per-question outcomes are recorded in the
committed ablation artifact, the router is composed verbatim from those rows
(reproduction-guarded, nothing re-run) by `scripts/run_phase7d_router.py` →
[`phase7d_coverage_router.{json,md}`](results/phase7d_coverage_router.md).

| Variant | Cited questions | Citation precision | Accuracy | Recall | Unsupported |
|---|---:|---:|---:|---:|---:|
| Flat BM25 | 500 | 0.221 | 0.584 | 0.864 | 0.000 |
| GraphRAG, explicit title links | 356 | 0.521 | 0.496 | 0.564 | 0.000 |
| **Router (title-link → flat fallback)** | **500** | **0.432** | **0.662** | 0.808 | **0.000** |

The router is the first variant that beats flat on answer accuracy (+7.8pp,
paired 95% CI [+4.0, +11.8]) — and it cites on all 500 questions, so the
+21.1pp citation-precision gain (CI [+18.3, +24.0]) no longer carries a
conditioning asymmetry. The honest residual: recall still trails flat by 5.6pp
(CI [−8.0, −3.1]), because title-link retrieval on anchored questions recovers
fewer gold documents than flat's top-k. Per-question latency figures exclude
the router's graph-build + anchor-check overhead (as they exclude extraction
for every other variant).

### 4. Still pending (build on existing infrastructure — no new module needed)

1. **LLM extraction under the same n=500 contract.** Compare the already wired
   Mock/OpenAI/Anthropic LLM extractor (and the router on top of it) against
   the deterministic frontier above. Needs API budget or a local model.
2. **Reranker ablation in the Phase-4 table.** The cross-encoder reranker is
   implemented but slow (~1.5s/query); a full Phase-4 row will be added in a GPU
   run.
3. **2WikiMultiHop / MuSiQue.** Same harness; loaders TODO.

---

## Reproducing every number

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"

# Phase 1 — 4-question smoke
python scripts/run_graphrag_smoke.py

# Phase 4 — full ablation table (downloads BGE-small once)
python -m graphrag.evaluation.multi_hop_benchmark

# Phase 4 — bootstrap 95% CIs on the headline deltas (CPU-only, no model downloads)
python scripts/compute_cis.py

# Phase 5 — verifier comparison (downloads DeBERTa once, ~440 MB)
python scripts/run_phase5_verifier_compare.py

# Phase 7 — flat vs corporate regex vs explicit title links (n=500, seed=0)
python scripts/run_phase7_hotpotqa.py --extractors regex,title_link

# Phase 7d — coverage-aware router (composes the committed
# ablation rows; no re-run, no data download needed)
python scripts/run_phase7d_router.py

# (optional) run the same harness on a downloaded HotpotQA dev file — the n=20 unblock
#   curl -L -o data/hotpotqa/hotpot_dev_distractor_v1.json \
#     http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json
python -m graphrag.evaluation.multi_hop_benchmark \
    --hotpotqa data/hotpotqa/hotpot_dev_distractor_v1.json --limit 200
```

The mock-generation path is deterministic, so two runs in a row produce
identical metrics.
