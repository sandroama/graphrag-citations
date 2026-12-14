<div align="center">

# graphrag-citations

### When does graph retrieval help citation-grounded QA? A controlled graph vs. flat retrieval study on 500 HotpotQA questions.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/sandroama/graphrag-citations/actions/workflows/ci.yml/badge.svg)](https://github.com/sandroama/graphrag-citations/actions/workflows/ci.yml)

[**Results**](#results) · [**Quickstart**](#quickstart) · [**Architecture**](#architecture) · [**Eval report**](docs/EVALUATION_REPORT.md) · [**Research questions**](docs/research_questions.md)

</div>

---

This repo is a study of one question: when does retrieving over a graph of documents help citation-grounded question answering, and when does it only look better because the baseline is weak? Retrieval is deterministic for a fixed sample and uses no LLM. Timings vary by machine. It runs on a seed-0 sample of 500 questions from the 7,405-item HotpotQA distractor dev set (about 10 paragraphs per question) and compares flat BM25 retrieval with entity-anchored graph expansion built by three different extractors. The main finding is negative: a 30-point citation-precision gain for the title-link graph came from comparing against a flat baseline that cited its top 8 hits when only 2 paragraphs are relevant. Against a flat baseline that cites its top 2, graph retrieval matched it (−0.8 points, paired 95% CI includes zero) rather than beat it. It is an experiment harness, not a question-answering product, and it is not Microsoft's GraphRAG.

## Results

All numbers are on the same 500 HotpotQA questions, from a deterministic pipeline with a heuristic verifier. Intervals are paired percentile bootstrap over questions (20,000 resamples, seed 0).

**1. Citation precision against a matched flat baseline (the headline).** With two gold paragraphs per question, a flat baseline that cites 8 documents is capped at 0.25 precision. Truncating the same BM25 ranking to its top k citations:

| Flat BM25 cites top k | Flat citation precision | Title-link graph (0.521, cites on 356/500) minus flat |
|---|---|---|
| k = 1 | 0.712 | −19.1 points |
| k = 2 | 0.529 | **−0.8 points** (95% CI −5.0 to +3.4, includes 0) |
| k = 3 | 0.409 | +11.2 points |
| k = 8 | 0.221 | +30.0 points (the earlier headline) |

The title-link graph's 0.521 is conditional on the 356 questions where it cited anything; it is not performance over all 500. The [top-k baseline table](docs/results/phase8_flat_topk_baseline.md) links to the [raw results](docs/results/phase8_flat_topk_baseline.json). The k = 8 citation precision and retrieval recall match [`phase7_hotpotqa_extractor_ablation.json`](docs/results/phase7_hotpotqa_extractor_ablation.json).

**2. The regex extractor does not transfer.** The corporate-relation regex extractor (`depends_on` / `supplies` / `acquired`) built 105 edges across about 5,000 paragraphs, anchored a question entity on 3.2% of questions, connected both gold documents on 0%, and cited on only 16 of 500 questions ([`phase7_hotpotqa.json`](docs/results/phase7_hotpotqa.json)). This undid an earlier 20-question result (citation precision 0.23 → 0.49) measured on an 8-document corpus and questions written by the author; see [the 20-question pilot](#20-question-pilot-synthetic-corpus).

**3. Coverage versus graph quality.** A domain-general co-occurrence extractor closed the coverage gap (45,295 edges, cites on 495 of 500) but lowered retrieval recall (0.568 vs. 0.864 for flat) and raised the unsupported-claim rate to 0.123 ([`phase7b_general_extractor.json`](docs/results/phase7b_general_extractor.json)). The strict title-link extractor cited on 356 of 500 with no unsupported claims; a question title anchors into its graph on 71.2% of questions and both gold documents are graph-connected on 68.4%.

**4. Coverage-aware router.** Title-link graph retrieval when a question entity is in the graph (356/500), flat BM25 otherwise (144/500). The routing signal is computed before retrieval and reads no gold label. It cites on all 500 questions. Against the top-8 flat baseline it scores higher on citation precision (0.432 vs. 0.221) with a 5.6-point recall deficit; against a flat top-2 fallback its citation precision is level (−0.5 points). Source: [`phase7d_coverage_router.md`](docs/results/phase7d_coverage_router.md).

**5. Answer accuracy is not established.** The result files also report a substring answer-presence proxy. On 2026-09-20 an audit found it contaminated: the generator prepends the question to its text, so the gold answer already appears in the question for 52 of 500 rows, and the graph variant marks 47 of those correct, 18 of them where flat top-2 is wrong. The answer-presence gaps in the result files (including the router's +7.8 points) are therefore not demonstrated accuracy. A scorer with the official HotpotQA exact-match and F1 rules has been added; no corrected rerun exists yet.

**6. Verifier cost (8-document synthetic corpus, 44 claims).** The bag-of-words heuristic marked 29 claims supported and DeBERTa-v3-MNLI marked 28, at 0.4 ms vs. 9,022 ms total latency (about 22,555×) ([`phase5_verifier.json`](docs/results/phase5_verifier.json)). A separate red-team set of 10 hand-written cases showed the heuristic endorses 5 of 6 unsupported claims (role swaps, negations), so its unsupported-claim rate is a floor, not a faithfulness measure.

**Not run:** the LLM extractor (tested only against a mock backend), dense BGE-small retrieval, the RRF hybrid, and the cross-encoder reranker are implemented but have no measured result. There is no leaderboard result and no deployed demo.

### 20-question pilot (synthetic corpus)

The first measurement used `SEMICONDUCTOR_CORPUS`: 8 hand-written documents and 20 questions written by the author. On it, graph retrieval raised citation precision from 0.23 to 0.49 (paired 95% CI [+9.0, +45.6]) while substring answer presence fell from 1.00 to 0.50 ([`phase4_multi_hop.json`](docs/results/phase4_multi_hop.json), [analysis](docs/results/phase4_analysis.md)). That result did not transfer to HotpotQA (finding 2) and is kept here as the starting point of the study, not as a headline.

*Next steps: rerun the frozen 500 questions with a real answer generator and official exact-match/F1 scoring, test the router on question IDs it has never seen, and run the LLM extractor. See [NEXT_STEPS.md](NEXT_STEPS.md).*

---

## Quickstart

```bash
git clone https://github.com/sandroama/graphrag-citations.git && cd graphrag-citations

# 1. Environment (CPU-only — no GPU or API key needed for the smoke)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"

# 2. Verify end-to-end: corpus → graph → multi-hop QA → claim verification
make smoke      # builds a 21-entity graph, runs hand-labeled QA, verifies citations
make test

# 3. Reproduce the measured numbers
python -m graphrag.evaluation.multi_hop_benchmark   # the 20-question synthetic pilot table
python scripts/compute_cis.py                       # bootstrap 95% CIs on the deltas (CPU-only)
python scripts/run_phase7_hotpotqa.py                # flat vs regex vs title-link, n=500

# 4. (optional) Live API + interactive demo
make api        # FastAPI → http://localhost:8000/docs
make ui         # Streamlit dashboard → http://localhost:8501
```

The mock-generation path is deterministic — two runs produce identical metrics. Phase-5's DeBERTa verifier downloads ~440 MB on first use; everything else runs offline.

---

## Architecture

Graph retrieval and citation verification in one evaluable pipeline. Every box is independently swappable and individually scored — a regression in any module shows up as a moved eval number.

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

The graph and the flat index are **siblings**: a retriever selector picks which to hit. Only flat BM25 and graph retrieval have measured results; the dense, hybrid and reranker paths are wired but unmeasured. On HotpotQA, graph retrieval did not beat a matched flat top-2 baseline on citation precision (see [Results](#results)). Full layered diagram + module-ownership table in [docs/architecture.md](docs/architecture.md).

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

This is an illustration of the output format on the 8-document synthetic corpus. Run `make ui` for the local Streamlit version (graph viz + side-by-side graph vs. flat cards). No public demo is deployed; [DEPLOYMENT.md](DEPLOYMENT.md) describes how to host one.

---

## Motivation

> *"Which suppliers connect Nvidia, TSMC, Apple, and ASML?"*

No single document answers a question like this; the answer is a path across documents. The idea under test is that retrieving along entity links can collect the right evidence for multi-hop questions, and that a per-claim verifier can flag citations that do not support their claim. The example uses the companies in the 8-document synthetic corpus. Whether the idea holds on real multi-hop data is what the [Results](#results) measure: on 500 HotpotQA questions it did not beat a matched flat baseline on citation precision.

Background: Microsoft's [GraphRAG](https://www.microsoft.com/en-us/research/project/graphrag/) uses entity and community summaries for retrieval. This repo does not implement or benchmark Microsoft's GraphRAG; it tests simpler entity-anchored graph expansion against BM25.

---

## The 4 research questions

| RQ | Question | Verdict (this corpus) |
|---|---|---|
| **RQ-H1** | Does graph retrieval beat flat retrieval on multi-hop QA? | **No, not on citation precision against a fair baseline.** The regex graph is nearly empty on HotpotQA (cites on 16/500). The title-link graph (0.521, conditional on 356 cited) is +30.0 points over flat top-8 but −0.8 points against flat top-2 (CI includes 0). The router is level with a flat top-2 fallback (−0.5 points). Answer accuracy is not established (the substring proxy is contaminated by question echo). |
| **RQ-H2** | How often does the verifier mark claims unsupported, and does NLI change that? | On 44 synthetic-corpus claims, heuristic and DeBERTa-MNLI differ by one claim (29 vs. 28 supported), at ~22,555× the latency. The heuristic endorsed 5 of 6 unsupported claims in a separate red-team set, so its rate is a floor. |
| **RQ-H3** | Where *does* graph retrieval underperform? | Coverage (regex extractor) and graph quality (co-occurrence extractor: lower recall, more unsupported claims); see [Results](#results) and the [pilot analysis](docs/results/phase4_analysis.md). |
| **RQ-H4** | Reranker contribution? | Not measured. The cross-encoder reranker is wired; see [NEXT_STEPS.md](NEXT_STEPS.md). |

Pass criteria + full method: [docs/research_questions.md](docs/research_questions.md). Consolidated tables: [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md).

---

## What's built (Phases 1–5 complete)

| Module | What it does |
|---|---|
| `ingestion/loader.py` · `presets.py` | txt/md/jsonl loader + 8-doc `SEMICONDUCTOR_CORPUS` + sample questions |
| `extraction/entity_extractor.py` · `general_extractor.py` · `llm_extractor.py` | corporate regex, deterministic title-link, broad co-occurrence, and LLM-prompted extractors behind the same triple interface (the LLM extractor is tested only against a mock backend) |
| `graph/networkx_store.py` | NetworkX MultiDiGraph with JSON persistence |
| `retrieval/flat_dense.py` · `dense.py` · `hybrid.py` | BM25, sentence-transformer (BGE-small), RRF hybrid, + cross-encoder reranker (only BM25 has measured results) |
| `retrieval/graphrag.py` | entity-anchored + neighborhood retrieval with depth control |
| `generation/answer_generator.py` | generator emitting one factual claim per retrieved triple, citation tags inline |
| `verification/nli_verifier.py` · `deberta_verifier.py` | heuristic token-overlap + real `cross-encoder/nli-deberta-v3-base` (CPU-runnable) |
| `evaluation/multi_hop_benchmark.py` | 4-variant runner (flat / dense / hybrid / graphrag) → the Phase-4 ablation table |
| `api/main.py` | FastAPI: `/v1/load`, `/v1/ask`, `/v1/graph`, `/v1/eval`, `/health` |
| `dashboard/app.py` | 4-tab Streamlit (Demo · vs. flat RAG · Methodology · About) with graph viz |
| `tests/` | pytest suite across 11 modules, including drift-guard tests that fail when result files and written numbers disagree; CI on Python 3.11 + 3.12 |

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

No demo is currently deployed. The app can be hosted on Hugging Face Spaces or Streamlit Community Cloud on CPU (no GPU, no API key for the default demo) using the `hf_space/app.py` entrypoint; see [DEPLOYMENT.md](DEPLOYMENT.md).

```bash
make deploy-hf       # prints the HF Spaces deployment steps
```

---

## Datasets

- **HotpotQA** — multi-hop QA benchmark; loader shipped at [`src/graphrag/data/hotpotqa_loader.py`](src/graphrag/data/hotpotqa_loader.py) and measured (n=500, [`phase7_hotpotqa.json`](docs/results/phase7_hotpotqa.json), [`phase7_hotpotqa_extractor_ablation.json`](docs/results/phase7_hotpotqa_extractor_ablation.json)). Data is gitignored; fetch + reproduce:

  ```bash
  python scripts/fetch_hotpotqa.py        # official CMU mirror, HF fallback (~47 MB)
  python scripts/run_phase7_hotpotqa.py   # controlled flat/regex/title-link n=500 run
  # or the pooled-aggregate CLI:
  python -m graphrag.evaluation.multi_hop_benchmark \
    --hotpotqa data/hotpotqa/hotpot_dev_distractor_v1.json --limit 200
  ```

- `SEMICONDUCTOR_CORPUS` — 8-doc hand-written supply-chain preset used for the 20-question pilot and the verifier cost study
- **Not run yet:** 2WikiMultiHop and MuSiQue (loader TODO), ALCE and ExpertQA (citation-faithfulness benchmarks), SEC EDGAR — see [NEXT_STEPS.md](NEXT_STEPS.md)

---

## License & references

MIT (this repo). **Third-party licenses:** dependencies are pip-installed under their own Apache/MIT/BSD terms; the HotpotQA dataset (downloaded separately, never committed) is CC BY-SA 4.0.

- [GraphRAG — Microsoft Research, 2024](https://www.microsoft.com/en-us/research/project/graphrag/)
- [ALCE — Gao et al., 2023](https://arxiv.org/abs/2305.14627) — citation-faithfulness benchmarking
- [HotpotQA — Yang et al., 2018](https://hotpotqa.github.io/)
