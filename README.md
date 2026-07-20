<div align="center">

# graphrag-citations

### Reliable multi-hop RAG — entity-graph retrieval + citation verification that refuses to fake its sources.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Phases 1–5 complete](https://img.shields.io/badge/status-phases%201–5%20complete-success)](BUILD_PLAN.md)
[![CI](https://github.com/sandroama/graphrag-citations/actions/workflows/ci.yml/badge.svg)](https://github.com/sandroama/graphrag-citations/actions/workflows/ci.yml)
[![Eval Report](https://img.shields.io/badge/eval-RQ--H1–H4%20measured-blue)](docs/EVALUATION_REPORT.md)
[![Demo: deployable](https://img.shields.io/badge/🤗%20demo-deployable-FF9D00)](DEPLOYMENT.md)

[**Headline results**](#headline-results) · [**Quickstart**](#quickstart) · [**Architecture**](#architecture) · [**Eval report**](docs/EVALUATION_REPORT.md) · [**Demo**](DEPLOYMENT.md) · [**Research questions**](docs/research_questions.md)

</div>

---

## Headline results

> **The point of this project:** flat RAG answers multi-hop questions but cites the wrong documents. GraphRAG cites the *right* ones — and a per-claim verifier rejects anything the evidence doesn't support.

| Metric | Flat RAG | GraphRAG | Δ (95% CI, n=20) | Source |
|---|---|---|---|---|
| **Citation precision** | 0.23 | **0.49** | **+26pp** · CI [+9.0, +45.6] | [`phase4_multi_hop.json`](docs/results/phase4_multi_hop.json) |
| Substring answer accuracy | 1.00 | 0.50 | **−50pp** · CI [−70, −30] (honest trade-off) | [`phase4_multi_hop.json`](docs/results/phase4_multi_hop.json) |

*95% CIs are a paired bootstrap over the 20 questions (`scripts/compute_cis.py`, deterministic; per-question values re-derived and checked against the canonical results JSON). The citation-precision CI excludes 0 — the win is real — but it is **wide (≈37pp) because n=20 is small**. See [Limitations & statistical power](docs/EVALUATION_REPORT.md#limitations--statistical-power).*

### Real-data check: HotpotQA distractor dev (n=500) — the win does *not* transfer

The n=20 corpus was the blocker; it's now unblocked. Same deterministic pipeline (regex extractor, BM25/graph retrieval, heuristic verifier — no LLM, no API), run on 500 questions sampled with a fixed seed from the official 7,405-item HotpotQA distractor dev set:

| Metric | Flat RAG | GraphRAG | Δ (95% CI, n=500) | Source |
|---|---|---|---|---|
| Citation precision | 0.22 (cites on 500/500) | 0.16 (cites on **16/500**) | −6.5pp · CI [−22.1, +12.6] — **includes 0** | [`phase7_hotpotqa.json`](docs/results/phase7_hotpotqa.json) |
| Substring answer accuracy | 0.58 | 0.03 | −55.2pp · CI [−59.6, −50.8] | [`phase7_hotpotqa.json`](docs/results/phase7_hotpotqa.json) |
| Retrieval recall | 0.86 | 0.00 | −86.1pp · CI [−88.1, −84.0] | [`phase7_hotpotqa.json`](docs/results/phase7_hotpotqa.json) |

**Why:** the graph is built by a corporate-relation *regex* extractor (`depends_on`/`supplies`/`acquired`). On general Wikipedia text it extracts almost nothing, so GraphRAG answers "I don't know" and cites nothing on 484/500 questions. That is thesis-grade honesty, not a bug report: the n=20 citation-precision win is a **domain-specific result of the extractor**. The legacy negative-control artifact is [`phase7_hotpotqa.json`](docs/results/phase7_hotpotqa.json); the current Phase-7 runner reproduces that regex row alongside the title-link control in the extractor-ablation artifact below.

**Phase 7b — swap only the extractor:** a domain-general heuristic extractor (`GeneralExtractor`: capitalized-span entities + same-sentence co-occurrence edges, pure stdlib — still no LLM) on the *same* 500 questions:

| Metric | Flat RAG | GraphRAG (general extractor) | Δ vs flat (95% CI, n=500) | Source |
|---|---|---|---|---|
| Citation precision | 0.22 (cites on 500/500) | **0.31** (cites on **495/500**) | **+8.6pp · CI [+6.4, +10.9] — excludes 0** | [`phase7b_general_extractor.json`](docs/results/phase7b_general_extractor.json) |
| Substring answer accuracy | 0.58 | 0.26 | −32.2pp · CI [−36.8, −27.6] | [`phase7b_general_extractor.json`](docs/results/phase7b_general_extractor.json) |
| Retrieval recall | 0.86 | 0.57 | −29.6pp · CI [−33.0, −26.2] | [`phase7b_general_extractor.json`](docs/results/phase7b_general_extractor.json) |

The coverage gap was the mechanism, and it closes: edges built across the 500 items go from **105 → 45,295**, and GraphRAG now cites on 495/500 questions instead of 16/500 — with conditional citation precision *above* flat BM25, echoing the n=20 direction on real data. But answer accuracy and retrieval recall still trail flat by ~30pp and the unsupported-claim rate rises to 0.12, so the honest verdict for a heuristic extractor is "better citations, worse answers": graph *quality*, not graph coverage, is now the binding constraint, and the LLM-extractor rerun remains the real test. Details: [`phase7b_general_extractor.md`](docs/results/phase7b_general_extractor.md) · reproduce: `python scripts/run_phase7b_general_extractor.py` (same question ids as Phase 7; baseline rows loaded verbatim from the committed Phase-7 JSON).

**Controlled extractor ablation — precision/coverage trade-off:** the Phase-7 runner now accepts `--extractors regex,title_link`. `TitleLinkExtractor` creates one provenance anchor per HotpotQA paragraph and only adds a cross-document edge when one paragraph explicitly names another paragraph title. On the same 500 questions it reaches **0.521 conditional citation precision** on 356 cited questions versus flat BM25's 0.221 on 500 (**+30.0pp, paired 95% CI [+26.4, +33.7]**), with 0.496 substring accuracy, 0.564 recall, and 0.000 unsupported-claim rate. It still trails flat by 8.8pp accuracy and 30.0pp recall. Coverage diagnostics explain the remaining gap: a question title anchors into the graph on 71.2% of questions and both gold documents are graph-connected on 68.4%. This is a stricter, higher-precision graph than the broad co-occurrence extractor, but it abstains more often; conditional citation precision must not be read as 0.521 performance over all 500 questions. Raw per-question outputs, graph diagnostics, and paired CIs: [`phase7_hotpotqa_extractor_ablation.{json,md}`](docs/results/phase7_hotpotqa_extractor_ablation.md).

**Phase 7d — coverage-aware router:** the abstention gap above suggests a router: answer with title-link GraphRAG when the graph anchors the question (`question_anchor_found`, a pre-retrieval diagnostic — 356/500 questions), and fall back to flat BM25 otherwise (144/500). The routing signal is `candidate_entities(question) ∩ graph_nodes` — it reads no gold label and no branch outcome, so the rule is decidable at inference time on an unseen question rather than post-hoc selection. (It is *not* a pre-registered protocol: it was written in the same session as the result. The claim it supports is leakage-freedom, which is checkable in the code, not precedence.) Because the pipeline is deterministic the router's per-question outcomes are composed verbatim from the committed ablation rows (reproduction-guarded; nothing re-run). Result on the same 500 questions: the router is the **first variant to beat flat on answer accuracy** — 0.662 vs 0.584 (**+7.8pp, paired 95% CI [+4.0, +11.8]**) — while citing on all 500 questions with 0.432 citation precision vs flat's 0.221 (**+21.1pp, CI [+18.3, +24.0]**, no conditioning asymmetry left) and 0.000 unsupported claims. The honest residual: retrieval recall still trails flat by 5.6pp (CI [−8.0, −3.1]). Source: [`phase7d_coverage_router.{json,md}`](docs/results/phase7d_coverage_router.md) · reproduce: `python scripts/run_phase7d_router.py`.

**Verifier cost study (RQ-H2):** a DeBERTa-v3-MNLI verifier and the cheap token-overlap heuristic **agree within 2.3pp** on the support rate (0.636 vs. 0.659) — at **~22,555× the latency** (9,022 ms vs. 0.4 ms per batch). Source: [`phase5_verifier.json`](docs/results/phase5_verifier.json), n=44 claims (a 1-claim difference — read as "no detectable disagreement at this sample size").

*The −50pp accuracy drop is real and reported on purpose: on this small fan-out corpus the gold answer string sits verbatim inside retrieved docs, so flat retrieval "wins" substring-match accuracy while GraphRAG only emits claims it can ground in a graph edge. See the [honest interpretation](docs/results/phase4_analysis.md).*

*The reranker ablation (RQ-H4) is still pending a GPU run — see [NEXT_STEPS.md](NEXT_STEPS.md). The larger-benchmark blocker is resolved (HotpotQA, above).*

---

## Quickstart

```bash
git clone https://github.com/sandroama/graphrag-citations.git && cd graphrag-citations

# 1. Environment (CPU-only — no GPU or API key needed for the smoke)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"

# 2. Verify end-to-end: corpus → graph → multi-hop QA → claim verification
make smoke      # builds a 21-entity graph, runs hand-labeled QA, verifies citations
make test       # test count is locked to this README badge by CI

# 3. Reproduce the headline numbers
python -m graphrag.evaluation.multi_hop_benchmark   # the +26pp citation-precision table
python scripts/compute_cis.py                       # bootstrap 95% CIs on the deltas (CPU-only)
python scripts/run_phase7_hotpotqa.py                # flat vs regex vs title-link, n=500

# 4. (optional) Live API + interactive demo
make api        # FastAPI → http://localhost:8000/docs
make ui         # Streamlit dashboard → http://localhost:8501
```

The mock-generation path is deterministic — two runs produce identical metrics. Phase-5's DeBERTa verifier downloads ~440 MB on first use; everything else runs offline.

---

## Architecture

GraphRAG retrieval and citation verification in one evaluable pipeline. Every box is independently swappable and individually scored — a regression in any module shows up as a moved eval number.

```mermaid
flowchart TD
    subgraph INGEST["① Index build (offline)"]
        direction LR
        DOCS[/"Corpus<br/>txt · md · jsonl<br/>(SEC + transcripts + news)"/] --> LOAD["ingestion/loader"]
        LOAD --> EXT["extraction/entity_extractor<br/>regex OR LLM-based<br/>(depends_on · supplies · acquired)"]
        EXT --> KG[("Knowledge graph<br/>NetworkX MultiDiGraph<br/>→ graph.json")]
        LOAD --> IDX[("Dense / BM25 index")]
    end

    Q([User question]) --> SEL{"retriever<br/>(flat · dense · hybrid · graphrag)"}
    SEL -->|multi-hop| GRAPH["graphrag<br/>entity-anchored walk"]
    SEL -->|single-hop| FLAT["flat / dense / hybrid_rrf"]
    KG --> GRAPH
    IDX --> FLAT

    GRAPH --> RERANK["cross-encoder reranker<br/>(BGE, optional)"]
    FLAT --> RERANK
    RERANK --> GEN["generator<br/>answer + inline citation tags"]
    GEN --> DECOMP["claim decomposer<br/>→ atomic claims"]
    DECOMP --> NLI["verifier<br/>heuristic OR DeBERTa-v3-MNLI"]
    NLI --> OUT([Answer + verified citations<br/>+ unsupported-claim flags])

    classDef ml fill:#e1f5ff,stroke:#0288d1;
    classDef store fill:#fce4ec,stroke:#c2185b;
    classDef io fill:#fff3e0,stroke:#f57c00;
    class EXT,GRAPH,FLAT,RERANK,GEN,DECOMP,NLI ml;
    class KG,IDX store;
    class Q,OUT,DOCS io;
```

The graph and the vector index are **siblings**: a retriever selector picks which to hit. For multi-hop questions the graph dominates (higher citation precision); for single-hop, the flat index does. Full layered diagram + module-ownership table in [docs/architecture.md](docs/architecture.md).

---

## See it run

```
┌─────────────────────────────────────────────────────────────────┐
│  graphrag-citations — multi-hop QA + per-claim verification       │
│  ────────────────────────────────────────────────────             │
│  Knowledge graph                                                  │
│         (Apple Inc.)                                              │
│              │ depends_on                                         │
│              ▼                                                    │
│           (TSMC) ◄── supplies ── (ASML Holding)                   │
│              ▲                                                    │
│              │ depends_on                                         │
│         (NVIDIA Corp.)                                            │
│                                                                   │
│  Question: "Which companies depend on TSMC?"                      │
│                                                                   │
│  Answer: Apple Inc. depends on TSMC. NVIDIA Corp. depends on...   │
│                                                                   │
│  Per-claim verification                                           │
│   ✅ Apple Inc. depends on TSMC.       coverage = 1.00            │
│        cited: aapl_10k_2024                                       │
│   ✅ NVIDIA Corp. depends on TSMC.     coverage = 1.00            │
│        cited: nvda_q3_call                                       │
│   ❌ Apple acquired Beats Electronics. coverage = 0.50            │
│        cited: amd_10k_2024  (← wrong doc — flagged unsupported)   │
│                                                                   │
│  Unsupported-claim rate flagged per answer                        │
└─────────────────────────────────────────────────────────────────┘
```

Run `make ui` for the interactive Streamlit version (graph viz + side-by-side GraphRAG vs. flat-RAG cards). **Deploy it free** (CPU is enough through Phase 5) — see [DEPLOYMENT.md](DEPLOYMENT.md).

---

## What flat RAG can't do (and this can)

> *"Which suppliers connect Nvidia, TSMC, Apple, and ASML?"*

Flat dense retrieval can't answer this — no single document contains the path. GraphRAG extracts entities + relationships into a graph, then traverses it for multi-hop reasoning. A per-claim citation verifier then checks the model isn't making things up:

```
Question: Which companies have supply-chain dependence on TSMC stated in
          their 10-Ks AND appear in earnings calls discussing margin pressure?

Answer:   Apple Inc., NVIDIA Corp., AMD.
          [+ each cited claim verified against the source document]

Evidence:
  Apple — 10-K 2024, p. 14: "we depend on TSMC for advanced silicon..."
                 ✅ verified by NLI (entailment)
  NVIDIA — Q3 earnings call: "TSMC capacity constraints..."
                 ✅ verified by NLI (entailment)
  AMD   — 10-K 2024, p. 22: "advanced packaging through TSMC..."
                 ❌ unsupported claim flagged
```

Two real, hot, underbuilt problems in one evaluable system:

1. **Multi-hop reasoning failure of flat RAG.** Microsoft's [GraphRAG](https://www.microsoft.com/en-us/research/project/graphrag/) showed entity + community summaries beat snippet retrieval on multi-hop questions. We benchmark this directly.
2. **Citation hallucination.** LLMs routinely cite sources that don't support their claims. Our system verifies every cited claim with NLI and reports the unsupported-claim rate.

---

## The 4 research questions

| RQ | Question | Verdict (this corpus) |
|---|---|---|
| **RQ-H1** | Does GraphRAG beat flat dense RAG on multi-hop QA? | **Extractor-dependent.** Corporate regex fails on HotpotQA; title-link GraphRAG restores conditional citation precision (+30.0pp vs flat, CI excludes 0) but still trails flat on accuracy (−8.8pp) and recall (−30.0pp). A coverage-aware router (title-link when the graph anchors the question, flat otherwise — a leakage-free pre-retrieval signal) beats flat on accuracy (+7.8pp) and citation precision (+21.1pp) on all 500 questions; recall still trails (−5.6pp). |
| **RQ-H2** | What fraction of LLM claims are unsupported? | Heuristic and DeBERTa-MNLI agree within **2.3pp** (~34–36% unsupported), at ~22,555× the latency. |
| **RQ-H3** | Where *does* GraphRAG underperform? | Substring-match queries where the gold answer is a string inside a retrieved doc — characterized in the [analysis](docs/results/phase4_analysis.md). |
| **RQ-H4** | Reranker contribution? | Cross-encoder reranker wired; full ablation row is a GPU-run candidate — see [NEXT_STEPS.md](NEXT_STEPS.md). |

Pass criteria + full method: [docs/research_questions.md](docs/research_questions.md). Consolidated tables: [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md).

---

## What's built (Phases 1–5 complete)

| Module | What it does |
|---|---|
| `ingestion/loader.py` · `presets.py` | txt/md/jsonl loader + 8-doc `SEMICONDUCTOR_CORPUS` + sample questions |
| `extraction/entity_extractor.py` · `general_extractor.py` · `llm_extractor.py` | corporate regex, deterministic title-link, broad co-occurrence, and LLM-prompted extractors behind the same triple interface |
| `graph/networkx_store.py` | NetworkX MultiDiGraph with JSON persistence |
| `retrieval/flat_dense.py` · `dense.py` · `hybrid.py` | BM25, sentence-transformer (BGE-small), RRF hybrid, + cross-encoder reranker |
| `retrieval/graphrag.py` | entity-anchored + neighborhood retrieval with depth control |
| `generation/answer_generator.py` | generator emitting one factual claim per retrieved triple, citation tags inline |
| `verification/nli_verifier.py` · `deberta_verifier.py` | heuristic token-overlap + real `cross-encoder/nli-deberta-v3-base` (CPU-runnable) |
| `evaluation/multi_hop_benchmark.py` | 4-variant runner (flat / dense / hybrid / graphrag) → the Phase-4 ablation table |
| `api/main.py` | FastAPI: `/v1/load`, `/v1/ask`, `/v1/graph`, `/v1/eval`, `/health` |
| `dashboard/app.py` | 4-tab Streamlit (Demo · vs. flat RAG · Methodology · About) with graph viz |
| `tests/` | **63 collected tests** across 11 modules; CI on Python 3.11 + 3.12 |

Reproduce: `make smoke` (Phase-1 baseline) · `python -m graphrag.evaluation.multi_hop_benchmark` (Phase-4 table) · `python scripts/run_phase5_verifier_compare.py` (Phase-5 verifier study).

---

## Repository layout

```
graphrag-citations/
├── README.md, BUILD_PLAN.md, NEXT_STEPS.md, EVALUATION_REPORT (docs/)
├── LICENSE, Makefile, pyproject.toml, DEPLOYMENT.md, CITATION.cff
├── configs/base.yaml
├── tests/, scripts/, dashboard/, hf_space/
├── docs/                      # architecture, results/*.{md,json}, USAGE, API, DEVELOPMENT
├── .github/workflows/ci.yml
└── src/graphrag/
    ├── ingestion/             # corpus loader + presets
    ├── extraction/            # regex + LLM entity/relation extraction
    ├── graph/                 # NetworkX store (Neo4j-ready abstraction)
    ├── retrieval/             # flat / dense / hybrid / graphrag + reranker
    ├── generation/            # generator with citation tags
    ├── verification/          # claim decomposer + heuristic & DeBERTa verifiers
    ├── evaluation/            # multi-hop benchmark + citation-precision
    └── api/                   # FastAPI service
```

---

## Online demo deployment

**Deployable for free** to Hugging Face Spaces or Streamlit Community Cloud — CPU is sufficient through Phase 5 (no GPU, no API key for the default demo). The `hf_space/app.py` entrypoint is ready; see [DEPLOYMENT.md](DEPLOYMENT.md) for one-command setup.

```bash
make deploy-hf       # prints the HF Spaces deployment steps
```

---

## Datasets

- **HotpotQA** — multi-hop QA benchmark; loader shipped at [`src/graphrag/data/hotpotqa_loader.py`](src/graphrag/data/hotpotqa_loader.py) and **measured** (n=500, [`phase7_hotpotqa.json`](docs/results/phase7_hotpotqa.json)). Data is gitignored; fetch + reproduce:

  ```bash
  python scripts/fetch_hotpotqa.py        # official CMU mirror, HF fallback (~47 MB)
  python scripts/run_phase7_hotpotqa.py   # controlled flat/regex/title-link n=500 run
  # or the pooled-aggregate CLI:
  python -m graphrag.evaluation.multi_hop_benchmark \
    --hotpotqa data/hotpotqa/hotpot_dev_distractor_v1.json --limit 200
  ```

- **2WikiMultiHop · MuSiQue** — further multi-hop targets (same harness, loader TODO — see [NEXT_STEPS.md](NEXT_STEPS.md))
- **ALCE · ExpertQA** — citation-faithfulness benchmarks
- **SEC EDGAR** — finance-domain corpus (companion to finops-agent)
- `SEMICONDUCTOR_CORPUS` — 8-doc hand-tuned supply-chain preset used for the current measured numbers (n=20 questions)

---

## License & references

MIT (this repo). **Third-party licenses:** dependencies are pip-installed under their own Apache/MIT/BSD terms; the HotpotQA dataset (downloaded separately, never committed) is CC BY-SA 4.0.

- [GraphRAG — Microsoft Research, 2024](https://www.microsoft.com/en-us/research/project/graphrag/)
- [ALCE — Gao et al., 2023](https://arxiv.org/abs/2305.14627) — citation-faithfulness benchmarking
- [HotpotQA — Yang et al., 2018](https://hotpotqa.github.io/)
