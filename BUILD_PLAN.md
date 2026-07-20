# Build Plan — graphrag-citations (Project H)

A 5-phase build plan. This project is the smallest of the triad — it can integrate as a module inside finops-agent (A+) or stand alone, depending on which is more useful for the immediate target role.

---

## Phase 0 — Scaffolding ✅ COMPLETE

- [x] Repo skeleton (this directory)
- [x] `pyproject.toml`, Makefile, CI, README, BUILD_PLAN, RQs
- [x] Test scaffold (imports green)

---

## Phase 1 — Foundations + Mini-Pipeline ✅ COMPLETE

**Goal:** an end-to-end pipeline on a curated corpus — extract entities → build graph → retrieve → generate → verify citations. Mock backend so it runs offline. **Done as of 2026-04-28 with 16 tests passing.**

- [x] `ingestion/loader.py` — load documents from a directory
- [x] `ingestion/presets.py` — 8-doc `SEMICONDUCTOR_CORPUS` + 6 `SAMPLE_QUESTIONS`
- [x] `extraction/entity_extractor.py` — regex baseline (`depends_on` / `supplies` / `acquired`)
- [x] `graph/networkx_store.py` — NetworkX MultiDiGraph w/ JSON persistence
- [x] `retrieval/flat_dense.py` — BM25 baseline
- [x] `retrieval/graphrag.py` — entity-anchored + neighborhood retrieval
- [x] `generation/answer_generator.py` — mock generator with citation tags
- [x] `verification/nli_verifier.py` — heuristic content-token-overlap verifier
- [x] `evaluation/multi_hop_qa.py` — answer accuracy + retrieval recall + citation precision + unsupported-claim rate
- [x] `api/main.py` — `/v1/load`, `/v1/ask`, `/v1/graph`, `/v1/eval`, `/health`
- [x] `dashboard/app.py` — 4-tab Streamlit (Demo · vs. flat RAG · Methodology · About) w/ `streamlit-agraph` graph viz
- [x] `scripts/run_graphrag_smoke.py` — preset corpus + 4 hand-labeled QA examples
- [x] **16 passing tests** across 5 modules; CI on Python 3.11 + 3.12
- [x] `docs/results/phase1.md` — measured baseline numbers

**Phase 1 deliverable:** ✅ `make smoke` produces a 21-entity / 18-edge graph, runs 4 hand-labeled QA examples, and reports retrieval-recall = 1.000, answer-accuracy = 0.750, citation-precision = 0.573, unsupported-claim-rate = 0.250 — the floor every Phase-2+ improvement must clear.

---

## Phase 2 — Real Embeddings + Retrieval ✅ COMPLETE

- [x] `retrieval/dense.py` — sentence-transformer (BGE-small) + NumPy in-memory index
- [x] `retrieval/hybrid.py` — Reciprocal Rank Fusion of BM25 + dense
- [x] `retrieval/hybrid.py:CrossEncoderReranker` — BGE cross-encoder reranker
- [x] Variants benchmarked in Phase 4 (flat / dense / hybrid)

**Deliverable:** ✅ Phase-2 modules ship and produce real numbers in the Phase-4 ablation table.

---

## Phase 3 — Real LLM-Based Entity Extraction ✅ WIRED

- [x] `extraction/llm_backend.py` — `MockLLMBackend` (deterministic) + `OpenAIBackend` + `AnthropicBackend`
- [x] `extraction/llm_extractor.py` — replaces regex with LLM-prompted extraction; same `EntityExtractor` interface
- [x] Real-relation filtering: only `depends_on` / `supplies` / `acquired` accepted
- [x] Tests: 4 fast tests covering mock backend extraction + rogue-relation filtering
- [ ] Real OpenAI/Anthropic comparison vs. regex on labeled docs — pending API budget

**Deliverable:** ✅ LLM extractor module ships with three backends; tests prove the interface holds.

---

## Phase 4 — Multi-Hop QA Benchmark ✅ COMPLETE

- [x] `evaluation/multi_hop_benchmark.py` — 4-variant runner (flat / dense / hybrid / GraphRAG)
- [x] `SEMICONDUCTOR_BENCHMARK` — 20 hand-labeled QA examples with gold answers + gold doc IDs
- [x] **Real measured numbers** in [`docs/results/phase4_multi_hop.md`](docs/results/phase4_multi_hop.md)
- [x] **Honest analysis** in [`docs/results/phase4_analysis.md`](docs/results/phase4_analysis.md) — RQ-H1 + RQ-H3 verdicts

**Deliverable:** ✅ flat=1.00 acc / 0.23 cite-prec; **GraphRAG=0.50 acc / 0.49 cite-prec** — GraphRAG wins citation precision (+26pp, the deeper signal), loses substring accuracy (−50pp) on this small fan-out benchmark (n=20; see [`docs/results/phase4_multi_hop.json`](docs/results/phase4_multi_hop.json)).

---

## Phase 5 — Real Citation Verification + Production Polish ✅ COMPLETE

- [x] `verification/deberta_verifier.py` — real `cross-encoder/nli-deberta-v3-base`, CPU-runnable
- [x] `scripts/run_phase5_verifier_compare.py` — heuristic vs. DeBERTa head-to-head
- [x] **Real measured numbers** in [`docs/results/phase5_verifier.md`](docs/results/phase5_verifier.md)
- [x] Dashboard: 4-tab Streamlit (Demo · vs. flat RAG · Methodology · About) with `streamlit-agraph` graph viz
- [x] `docs/EVALUATION_REPORT.md` — consolidates all 4 RQ tables

**Deliverable:** ✅ heuristic 34% unsupported · DeBERTa 36% unsupported (within noise; DeBERTa stricter at ~22,000× the latency).

---

## Continuous tasks

- [ ] Tests added as you implement each module
- [ ] W&B for experiments
- [ ] Push to GitHub at every phase boundary
- [ ] Keep `EVALUATION_REPORT.md` updated phase-by-phase
- [ ] Deploy to HF Spaces or Streamlit Cloud when Phase 1 lands so recruiters can click

---

## When you're stuck

- **Entity extraction recall is low:** add a few-shot example block specific to your domain (finance vs. legal vs. medical produces wildly different extraction quality from generic prompts).
- **GraphRAG is *slower* than flat RAG without being more accurate:** community-summary generation is the bottleneck. Cache aggressively; only regenerate when the graph changes.
- **NLI verifier flags everything as unsupported:** likely a tokenization mismatch — make sure your "claim" and "evidence" strings are normalized identically.

---

## What "done" looks like

A `EVALUATION_REPORT.md` with 4 ablation tables (one per RQ-H), a hosted demo on HF Spaces, an honest failure analysis showing where GraphRAG *does* and *doesn't* help, and a simple architecture diagram. That's the artifact recruiters click on.
