# Changelog

All notable changes to **graphrag-citations** will be documented here.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Phase 7d — coverage-aware router (2026-07-15)

- `scripts/run_phase7d_router.py` — executes the router rule: answer with
  title-link GraphRAG when the graph anchors the question
  (`graph_diagnostics.title_link.question_anchor_found` =
  `candidate_entities(question) ∩ graph_nodes`, a pre-retrieval diagnostic that
  reads no gold label and no branch outcome — 356/500 questions), else fall back
  to flat BM25 (144/500). The rule is leakage-free and decidable at inference
  time, but was written in the same session as the result: it carries **no
  independent pre-registration timestamp** and is not a pre-registered protocol.
  Because the pipeline is deterministic and both branches' per-question
  outcomes are recorded in the committed extractor-ablation artifact, the
  router rows are composed verbatim from that artifact (a reproduction guard
  re-derives every committed aggregate first and aborts on mismatch — nothing
  is re-run, nothing invented). Paired bootstrap CIs via the `compute_cis.py`
  machinery → `docs/results/phase7d_coverage_router.{json,md}`.
- **n=500 result:** the router is the first variant to beat flat BM25 on
  answer accuracy — 0.662 vs 0.584 (+7.8pp, 95% CI [+4.0, +11.8]) — while
  citing on 500/500 questions at 0.432 citation precision vs flat's 0.221
  (+21.1pp, CI [+18.3, +24.0]) with a 0.000 unsupported-claim rate. Honest
  residual: retrieval recall 0.808 vs 0.864 (−5.6pp, CI [−8.0, −3.1]).
  Deterministic: reruns are bit-identical (same md5); wall time ~18 s CPU.
- Added two drift-guard tests: one locks the published router headline and CI
  signs; one asserts every router row equals the routed-to branch's committed
  row (composition-is-exact contract) and that aggregates recompute from the
  rows. 63 tests pass; README badge, README/EVALUATION_REPORT narratives, and
  NEXT_STEPS updated from the generated artifacts.
- **Correction (verification pass, 2026-07-15):** the Phase-7d write-up
  originally described the router rule as "pre-registered in NEXT_STEPS.md
  before any router number existed". No such registration exists in the repo
  history, so the claim was withdrawn from README, NEXT_STEPS, CHANGELOG,
  EVALUATION_REPORT, the runner, and the artifact (`meta.pre_registered_rule` →
  `meta.routing_rule` + `meta.routing_signal_provenance`). The defensible claim
  — verified and kept — is that the routing signal
  (`candidate_entities(question) ∩ graph_nodes`) reads no gold label and no
  branch outcome, so the rule is leakage-free and decidable at inference time.
  All router numbers are unchanged (independently recomputed from the source
  ablation rows, and reproduced by an independent bootstrap: acc 0.662 vs flat
  0.584, +7.8pp CI [+4.0, +11.8]; cite-prec 0.432 vs 0.221; recall −5.6pp).

### Phase 7c — controlled title-link extractor ablation (2026-07-15)

- Added deterministic `TitleLinkExtractor`: every HotpotQA paragraph gets a
  provenance anchor; cross-document edges are added only for explicit mentions
  of another context title (including conservative parenthetical aliases).
- Reworked `scripts/run_phase7_hotpotqa.py` to select extractors with
  `--extractors`, compare flat BM25 / corporate regex / title-link GraphRAG on
  identical questions, and emit per-question graph coverage/connectivity plus
  paired-bootstrap uncertainty in
  `phase7_hotpotqa_extractor_ablation.{json,md}`.
- **n=500 result:** title-link GraphRAG reaches 0.521 conditional citation
  precision on 356 cited questions vs flat's 0.221 (+30.0pp, 95% CI
  [+26.4, +33.7]), 0.496 vs 0.584 accuracy, and 0.564 vs 0.864 recall.
  Question-anchor coverage is 71.2% and both gold docs are connected on 68.4%.
  The report treats this as a precision/coverage frontier, not a universal win.
- Provenance edges now generate their actual evidence spans instead of
  fabricated metadata sentences, reducing title-link unsupported-claim rate to
  0.000 without changing corporate semantic-triple generation.
- Repaired the installed `graphrag-smoke` entry point by moving its target into
  `src/graphrag/cli/smoke.py`; the repository script is now a thin wrapper.
- Added extraction, CLI, artifact-reproduction, graph-diagnostic, and
  unsupported-claim regression tests; 60 tests pass and `ruff check` is clean.

### Phase 7b — domain-general extractor on HotpotQA (2026-07-15)

Follow-up to the Phase-7 finding that the corporate-relation regex extractor
builds almost no graph on Wikipedia text. All numbers computed this session;
per-question raws in the results JSON.

- `src/graphrag/extraction/general_extractor.py` — `GeneralExtractor`, a
  domain-general heuristic extractor beside (not replacing) `RegexExtractor`:
  capitalized-span / title-cased-n-gram entity candidates (lowercase connectors
  like "of"/"van" kept inside spans; sentence-initial function words filtered),
  and one directed edge per adjacent same-sentence entity pair labeled with the
  connecting phrase (≤6 words; empty gap → `co_occurs_with`). Pure stdlib —
  no spaCy (not in the venv), no LLM. 9 unit tests on fixture sentences.
- `scripts/run_phase7b_general_extractor.py` — runs graphrag+GeneralExtractor
  as a third system on the **exact same 500 question ids** recorded in the
  recorded Phase-7 JSON; `flat_bm25` and `graphrag` (regex) per-question rows
  are loaded verbatim from that artifact (reproduction-guarded), not re-run.
  Paired bootstrap 95% CIs (compute_cis machinery) vs both baselines + graph
  coverage diagnostics → `docs/results/phase7b_general_extractor.{json,md}`.
- **Result (honest):** coverage closes — 105 → 45,295 edges over the 500 items,
  cites on 495/500 vs 16/500 — and conditional citation precision now **beats**
  flat BM25 (0.307 vs 0.221, Δ +8.6pp, CI [+6.4, +10.9], excludes 0). But
  substring accuracy (0.26 vs 0.58) and retrieval recall (0.57 vs 0.86) still
  trail flat by ~30pp, and the unsupported-claim rate rises to 0.123. Verdict:
  better citations, worse answers — graph quality, not coverage, is now the
  binding constraint; the LLM-extractor rerun stays the primary next step.
- Fixed nondeterministic tie-breaking in `graph_retrieve`
  (`retrieval/graphrag.py`): `store.neighbors()` returns a set, so string-hash
  randomization reordered equal-score hits between runs on dense graphs; the
  neighbor set is now sorted. Verified the committed Phase-4 aggregates
  reproduce unchanged (`scripts/compute_cis.py` guard passes bit-identically).
- Tests: +11 (9 extractor unit tests on fixture sentences + 2 phase7b drift
  guards, incl. recomputing aggregates from the shipped per-question rows);
  README badge synced to the collected count.

### Phase 7 — HotpotQA real-data evaluation (2026-07-12)

The n=20 data blocker is resolved. All numbers below are computed, not estimated;
per-question raw outcomes ship in the results JSON.

- `scripts/fetch_hotpotqa.py` — one-shot fetch of the official distractor dev
  set (7,405 items, ~47 MB, CC BY-SA 4.0) into gitignored `data/hotpotqa/`.
  Tries the official CMU mirror first; that host was unreachable at run time, so
  it falls back to the HotpotQA authors' HuggingFace dataset
  (`hotpotqa/hotpot_qa`, distractor/validation parquet) and converts it back to
  the original JSON schema so the loader consumes it unchanged.
- `scripts/run_phase7_hotpotqa.py` — graph-RAG vs flat-RAG on a deterministic
  n=500 sample (seed=0) using the exact deterministic n=20 pipeline (regex
  extractor + BM25/graph retrieval + heuristic verifier; no LLM, no API calls).
  Reuses the `compute_cis.py` paired-bootstrap machinery for 95% CIs. Writes
  `docs/results/phase7_hotpotqa.{json,md}` with per-question outcomes for both
  variants + sampled question ids.
- **Result (honest):** the n=20 +26pp citation-precision win **does not
  transfer**. GraphRAG cites on only 16/500 HotpotQA questions (the
  corporate-relation regex extractor finds almost no edges in Wikipedia text);
  conditional citation precision 0.156 vs flat 0.221, Δ −6.5pp with
  CI [−22.1, +12.6] (includes 0). Substring accuracy 0.03 vs 0.58; retrieval
  recall 0.00 vs 0.86. The n=20 result stands as the prior domain-specific
  point estimate; a real HotpotQA claim requires the LLM extractor.
- Tests: real-file loader smoke test (skipped when the dataset is absent) +
  two phase7 drift guards, incl. recomputing aggregates from the shipped
  per-question rows. 38 → 41 tests; README badge updated.
- README headline section now shows the HotpotQA n=500 table beside the n=20
  result; `NEXT_STEPS.md` blocker marked resolved.

### Documentation (2026-05-05)

- `docs/USAGE.md` — practical cookbook with curl examples for `/v1/load`, `/v1/ask`, `/v1/graph`, `/v1/eval`.
- `docs/API.md` — human-readable companion to `openapi.json`; covers `LoadRequest`, `AskResponse`, `ClaimOut` schemas.
- `docs/DEVELOPMENT.md` — repo layout, extractor / retriever / verifier swap contracts, debug paths.

### Phase-2 prep (RQ-H1 — real embeddings + reranker)

- Embedding-model wrapper around `sentence-transformers` for the dense
  retriever (currently a BM25 baseline).
- Cross-encoder reranker (BGE) wired in front of the answer generator.
- Multi-hop QA benchmark (HotpotQA / 2WikiMultiHop / MuSiQue) integrated
  into the eval harness.

---

## [0.1.0] — 2026-04-28 — Phase 1 complete

### Added — corpus + presets

- `ingestion/presets.py` — 8-document `SEMICONDUCTOR_CORPUS` (Apple, NVIDIA,
  AMD, TSMC, ASML, Samsung, Intel, Qualcomm, Meta) + 6 `SAMPLE_QUESTIONS`.
- Smoke script rewritten to run on the preset with 4 hand-labeled QA examples.

### Added — pipeline

- `ingestion/loader.py` — txt / md / jsonl loader.
- `extraction/entity_extractor.py` — regex baseline finding `depends_on`,
  `supplies`, `acquired` relations.
- `graph/networkx_store.py` — NetworkX-backed graph with JSON persistence.
- `retrieval/flat_dense.py` — BM25 baseline retriever.
- `retrieval/graphrag.py` — entity-anchored + neighborhood retrieval.
- `generation/answer_generator.py` — mock generator emitting one claim per
  retrieved triple, with citation tags pre-filled.
- `verification/nli_verifier.py` — heuristic content-token-overlap verifier.

### Added — eval

- `evaluation/multi_hop_qa.py` — answer accuracy + retrieval recall +
  citation precision + unsupported-claim rate, as a single QAMetrics dataclass.

### Added — API + dashboard

- FastAPI: `/v1/load`, `/v1/ask`, `/v1/graph`, `/v1/eval`, `/health`.
- Streamlit dashboard with 4 tabs (Demo · vs. flat RAG · Methodology · About):
  - interactive graph viz via `streamlit-agraph`
  - per-claim verification cards (✅ supported · ❌ unsupported)
  - side-by-side GraphRAG vs. flat-BM25 comparison
  - illustrative methodology tables for RQ-H1 / RQ-H2 / RQ-H3

### Added — docs + tooling

- `docs/results/phase1.md` — measured Phase-1 baseline numbers from the smoke.
- `CITATION.cff`, this CHANGELOG.
- 16 passing tests across 5 test modules; sub-second full sweep.

---

## [0.0.0] — 2026-04-28 — Scaffold

Initial repo skeleton: BUILD_PLAN, README, LICENSE, Makefile, pyproject.toml,
configs/base.yaml, .github/workflows/ci.yml, hf_space/.
