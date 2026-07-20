# Next steps — graphrag-citations

> The pipeline is code-complete through Phase 5 (63 tests collected, RQ-H1/H2/H3 measured),
> and the former DATA blocker is **resolved**: Phase 7 ran the same deterministic
> pipeline on n=500 real HotpotQA dev questions. The honest outcome: the n=20
> citation-precision win does not transfer with the regex extractor, while
> deterministic open-domain extractors expose a precision/coverage frontier.

---

## Current blocker — RESOLVED (2026-07-12)

**DATA — resolved.** The HotpotQA distractor dev set (7,405 items) is fetched by
`scripts/fetch_hotpotqa.py` (gitignored `data/hotpotqa/`), and
the Phase-7 artifacts record graph-RAG vs flat-RAG on a deterministic n=500
sample. The legacy regex-only result is
[`phase7_hotpotqa.{json,md}`](docs/results/phase7_hotpotqa.md); the current runner
writes the controlled regex/title-link extractor ablation.

**What the real data says:** the +26pp citation-precision win from the n=20
semiconductor corpus (which stands as the prior, domain-specific point
estimate) **does not transfer**: the corporate-relation regex extractor finds
almost no edges in Wikipedia text, so GraphRAG cites on only 16/500 questions;
conditional citation precision is 0.156 vs flat 0.221 (Δ −6.5pp, 95% CI
[−22.1, +12.6], includes 0). See the README headline section.

**Update (2026-07-15) — Phase 7b ran the free half of this task.** A
domain-general heuristic extractor
(`src/graphrag/extraction/general_extractor.py`: capitalized-span entities +
same-sentence co-occurrence edges, pure stdlib, no spaCy/LLM) was run on the
same 500 question ids (`scripts/run_phase7b_general_extractor.py` →
[`docs/results/phase7b_general_extractor.{json,md}`](docs/results/phase7b_general_extractor.md)).
Coverage closes (edges 105 → 45,295; cites on 495/500 vs 16/500) and
conditional citation precision now **beats** flat BM25 (0.307 vs 0.221,
Δ +8.6pp, 95% CI [+6.4, +10.9], excludes 0) — but substring accuracy (0.26 vs
0.58) and retrieval recall (0.57 vs 0.86) still trail flat by ~30pp and the
unsupported-claim rate rises to 0.12. Graph *quality* is now the binding
constraint, not graph coverage.

**Controlled title-link result.** The main Phase-7 runner now compares the
regex graph with a conservative `TitleLinkExtractor` on the identical seed-0
sample. It builds only document anchors and explicit paragraph-title mentions:
conditional citation precision is 0.521 on 356/500 cited questions (+30.0pp vs
flat, paired 95% CI [+26.4, +33.7]), while accuracy is 0.496 vs 0.584 and recall
is 0.564 vs 0.864. Question-anchor coverage is 71.2%; both gold documents are
connected on 68.4%. Broad co-occurrence covers almost every question but is
noisier; explicit title links are more precise but abstain on 144 questions.
Source: [`phase7_hotpotqa_extractor_ablation.{json,md}`](docs/results/phase7_hotpotqa_extractor_ablation.md).

**Update (2026-07-15) — Phase 7d ran the coverage-aware router.** The rule —
title-link GraphRAG iff `question_anchor_found`, else flat BM25 — routes on
`candidate_entities(question) ∩ graph_nodes`, which reads no gold label and no
branch outcome, so it is decidable at inference time (leakage-free). It carries
**no independent pre-registration timestamp**: it was written in the same
session as the result below, so read it as a leakage-free deployable rule, not
as a pre-registered protocol. It was composed verbatim
from the committed ablation rows by `scripts/run_phase7d_router.py`
(deterministic pipeline, identical inputs, reproduction-guarded → composition
is exact; [`docs/results/phase7d_coverage_router.{json,md}`](docs/results/phase7d_coverage_router.md)).
Result: the router is the **first variant to beat flat on accuracy** — 0.662 vs
0.584 (+7.8pp, paired 95% CI [+4.0, +11.8]) — while citing on all 500 questions
at 0.432 precision vs flat 0.221 (+21.1pp, CI [+18.3, +24.0]) with zero
unsupported claims. Honest residual: recall 0.808 vs 0.864 (−5.6pp,
CI [−8.0, −3.1]).

**Remaining primary task:** re-run Phase 7 with the **LLM extractor**
(`extraction/llm_extractor.py`, already wired with Mock/OpenAI/Anthropic
backends) so the graph has *clean* edges on open-domain text — the heuristic
extractor shows coverage alone lifts citations but not answers. That needs an
API budget or a local model — it is the real test of the graph-RAG thesis.
The reranker ablation (RQ-H4) remains a **secondary, GPU-accelerated** task.

---

## Unblock plan

> Steps 1–2 are **done** (see `scripts/fetch_hotpotqa.py`,
> `scripts/run_phase7_hotpotqa.py`, `docs/results/phase7_hotpotqa.{json,md}`).
> Kept below for context. Note: the CMU mirror was unreachable when Phase 7 ran;
> the fetch script falls back to the HotpotQA authors' HuggingFace dataset and
> converts it to the original schema.

### Step 1 — Acquire a real multi-hop benchmark (DATA, free, ~1 hour) ✅ DONE

HotpotQA is the lightest to start with (no license gate, ~47 MB distractor dev set).

```bash
cd graphrag-citations
source .venv/bin/activate
mkdir -p data/hotpotqa

# HotpotQA distractor dev set (7,405 questions, each with 10 paragraphs)
curl -L -o data/hotpotqa/hotpot_dev_distractor_v1.json \
  http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json

# (optional, harder) MuSiQue — requires a HF login / dataset accept
#   https://huggingface.co/datasets/dgslibisey/MuSiQue
# (optional) 2WikiMultiHopQA
#   https://github.com/Alab-NII/2wikimultihop
```

Each HotpotQA item already ships the gold supporting facts (title + sentence
index), so it maps directly onto this repo's eval contract: gold answer string
+ gold doc IDs → `citation_precision`, `retrieval_recall`,
`unsupported_claim_rate`.

### Step 2 — Wire a HotpotQA loader into the existing harness (DATA, ~half day) ✅ DONE

The eval harness already consumes a list of `(question, gold_answer,
gold_doc_ids, corpus)` examples — see
[`src/graphrag/evaluation/multi_hop_benchmark.py`](src/graphrag/evaluation/multi_hop_benchmark.py)
and the `SEMICONDUCTOR_BENCHMARK` it currently runs on. No new module is
required; add a loader that:

1. reads `hotpot_dev_distractor_v1.json`,
2. for each question, treats its 10 paragraphs as the per-question corpus,
3. uses the `supporting_facts` titles as `gold_doc_ids`,
4. emits the same example shape the benchmark already expects.

Start with a **200-question slice** for a fast, citable run; scale to the full
dev set once the slice looks right.

```bash
# After adding the loader (e.g. evaluation/hotpot_loader.py),
# point the existing runner at it:
python -m graphrag.evaluation.multi_hop_benchmark --dataset hotpotqa --limit 200
```

### Step 3 — (Optional, GPU) Reranker ablation + dense at scale (RQ-H4)

The cross-encoder reranker (`retrieval/hybrid.py:CrossEncoderReranker`) and the
DeBERTa verifier are CPU-runnable but slow. Renting a GPU for a few hours makes
the full HotpotQA dense + reranker + DeBERTa sweep practical.

**Rent:** RunPod or Vast.ai, a single **RTX 4090** (~$0.40–0.70/hr) is plenty
— an A100 is overkill for BGE-small + DeBERTa-base inference.

```bash
# On the GPU box (RunPod "PyTorch 2.x" template):
git clone <your-fork>/graphrag-citations && cd graphrag-citations
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui,real-models]"

# Full ablation incl. reranker row, on the HotpotQA slice:
python -m graphrag.evaluation.multi_hop_benchmark --dataset hotpotqa --limit 200 --reranker

# Verifier cost study at scale (DeBERTa downloads ~440 MB once):
python scripts/run_phase5_verifier_compare.py
```

**Cost / wall-clock estimate:** RTX 4090 at ~$0.50/hr; the 200-question dense +
reranker + DeBERTa sweep is roughly **2–4 GPU-hours** → **≈ $1–3 total**. The
full 7.4k-question dev set is ~$10–20.

---

## Expected outputs

| Generated file | Fills in (README / report) |
|---|---|
| `docs/results/phase4_hotpotqa.json` + `.md` | A real-benchmark row beside the current `SEMICONDUCTOR_CORPUS` table; replaces the n=20 caveat on the **Headline results** citation-precision row. |
| `docs/results/phase4_hotpotqa_analysis.md` | Updated RQ-H1 / RQ-H3 verdict on whether the +26pp citation-precision win **holds at scale** and whether the −50pp substring gap shrinks on questions where the answer is *not* a substring of any single doc. |
| `docs/results/phase4_reranker.json` (GPU) | The missing **RQ-H4** reranker row in the Phase-4 ablation — quantifies reranker contribution to citation precision / unsupported-claim rate. |
| Refreshed `docs/results/phase5_verifier.json` (GPU) | Larger-n confirmation of the heuristic-vs-DeBERTa 2.3pp agreement / 22,555× latency finding. |
| Updated `docs/EVALUATION_REPORT.md` + README badges | Swap "n=20" framing for "HotpotQA dev (N=…)"; drop the *"pending GPU run"* italic line. |

---

## Definition of done

- [x] HotpotQA dev set downloaded into `data/hotpotqa/` (via `scripts/fetch_hotpotqa.py`) and loader shipped at `src/graphrag/data/hotpotqa_loader.py`.
- [x] The legacy regex-only Phase-7 artifact records per-question raw outcomes; the current runner reproduces that control beside title links in ~45 s CPU. (The pooled CLI `--hotpotqa` path also works.)
- [x] Phase-7 exposes extractor selection (`--extractors regex,title_link`) and writes a controlled n=500 artifact with raw outputs, graph coverage/connectivity, and paired uncertainty.
- [x] **Headline results** in `README.md` show citation precision on HotpotQA (n=500) beside the n=20 semiconductor corpus — the win does **not** transfer with the regex extractor, and the README says so.
- [x] RQ-H1 / RQ-H3 verdict in `EVALUATION_REPORT.md` updated with regex failure and open-domain precision/coverage trade-offs.
- [ ] **(GPU, optional)** RQ-H4 reranker row added to the Phase-4 ablation table; *"pending GPU run"* line removed from the README.
- [x] New result `.json` files written with per-question evidence; numbers reproduce from a single documented command (`fetch_hotpotqa.py` + `run_phase7_hotpotqa.py`, seed=0).
- [x] Tests stay green (`make test`; suite includes phase7/7b/7d drift guards + real-file loader smoke — badge carries the current count).
- [x] **NEW (done 2026-07-15, Phase 7b):** offline domain-general extractor re-run on the same 500 questions — coverage gap closed, cite-precision now beats flat (+8.6pp, CI excludes 0), accuracy/recall still trail by ~30pp.
- [x] **NEW (controlled ablation):** explicit title links reach 0.521 conditional citation precision with zero unsupported claims, while documenting their 356/500 citation coverage and remaining accuracy/recall gaps.
- [x] **NEW (done 2026-07-15, Phase 7d):** coverage-aware router (title-link iff question anchor, else flat; leakage-free pre-retrieval signal, not pre-registered) — beats flat on accuracy (+7.8pp, CI excludes 0) and citation precision (+21.1pp) on all 500 questions; recall still trails by 5.6pp.
- [ ] **NEW:** Phase 7 rerun with the LLM extractor (API budget or local model) — the real open-domain test of the graph-RAG thesis; Phase 7b shows coverage alone is not enough.

---

*Hand-off note: nothing here needs a new architecture — the harness, retrievers,
verifiers, and metrics already exist. This is a data-plumbing + run task, then a
docs/README refresh. The free DATA path (Steps 1–2) is enough to remove the
headline caveat; the GPU path (Step 3) only adds the reranker row and a
larger-n verifier confirmation.*
