# Development — graphrag-citations

Targeted at: a contributor reading the repo cold, or future-me coming back after a month.

## Repository layout

```
graphrag-citations/
├── src/graphrag/
│   ├── ingestion/           # loader (txt/md/jsonl) · presets (SEMICONDUCTOR_CORPUS)
│   ├── extraction/          # regex_extractor (3 relations) — Phase 2 swap target
│   ├── graph/               # networkx_store (JSON-persistable)
│   ├── retrieval/           # flat_dense · dense · graphrag (entity-anchored) · hybrid
│   ├── verification/        # nli_verifier (heuristic) · deberta_verifier (opt-in)
│   ├── api/                 # FastAPI service (main.py)
│   └── evaluation/          # multi_hop_qa · multi_hop_benchmark
├── dashboard/app.py         # Streamlit demo (4 tabs)
├── scripts/                 # smoke + verifier benchmark runners
├── tests/                   # pytest (37 fast tests + 1 slow, 8 modules)
├── configs/                 # Hydra YAMLs
└── docs/                    # this folder
```

The pipeline:

```
docs → regex_extractor → triples → GraphStore
                                       │
question ────► graph_retrieve ─────────┴───► generate_from_graph_hits → verifier → AskResponse
```

`GraphStore` is a thin wrapper over NetworkX with JSON persistence so the entire graph round-trips on disk.

## Running tests

```bash
make test                       # full suite (~10s on CPU)
pytest tests/ -m "not slow"     # fast-only
pytest tests/test_pipeline.py -v
```

Markers (declared in `pyproject.toml`):
- `slow` — the DeBERTa verifier test (`test_phases_2_to_5.py::test_deberta_verifier_runs_on_one_claim`); downloads `cross-encoder/nli-deberta-v3-base` weights and takes ~9s of model load, so it is deselected by default. No pip extra is required — `transformers`/`torch`/`sentence-transformers` are core deps.

## Swapping the entity extractor

The contract: any extractor must implement `extract_many(docs: list[Document]) -> list[Triple]` where `Triple = {head, relation, tail, doc_id}`. Currently:

- `RegexExtractor` (default) — 3 relation patterns: `depends_on`, `supplies`, `acquired`.
- Phase 2 plan: small fine-tuned NER + relation classifier; the API contract stays identical.

To add a new extractor:
1. Implement `extract_many` in `extraction/<name>.py`.
2. Wire it as an env-var-resolvable default in `api/main.py`.
3. Unit-test on a fixture corpus that has known gold triples.

## Swapping the retriever

`retrieval/graphrag.py:graph_retrieve()` is entity-anchored — it walks edges from question-mentioned entities. The flat baseline (`flat_dense.py`) is what GraphRAG is benchmarked against; **it wins +26pp citation precision** (flat 0.23 → graphrag 0.49, n=20) at the cost of substring accuracy.

To add a new retriever:
1. Match the `(question: str, store: GraphStore | DocStore, top_k: int) -> list[Hit]` signature.
2. Each `Hit` carries `{doc_id, text, score, anchored_entities[]}` so the verifier and the citation generator can both use it.
3. Add benchmark hook to `evaluation/multi_hop_benchmark.py`.

## Swapping the verifier

`verification/nli_verifier.py:verify(answer, docs)` returns `VerifiedAnswer`. The heuristic implementation uses content-token overlap; the DeBERTa implementation drops in via `GRAPHRAG_VERIFIER=deberta`.

The Phase-5 cost-quality finding (heuristic ≈ DeBERTa ± 2.3pp at 22,000× speedup) means production should default to heuristic and only escalate to DeBERTa for spot-checks.

## Common debug paths

| Symptom | Likely cause | Fix |
|---|---|---|
| `/v1/ask` returns 400 "no documents loaded" | Server restarted, in-memory state is gone | POST `/v1/load` first |
| Citations all `[unknown]` | Generator can't find `doc_id` in retrieval hits | Check `/v1/graph` — did extraction find anything? |
| `unsupported_rate` is 1.0 | Threshold too strict, or claim/evidence mismatch | Lower `GRAPHRAG_THRESHOLD`, inspect `coverage_ratio` per claim |
| Multi-hop queries return single-hop answers | Question lacks bridge entity | Check `graph_retrieve` debug logs — `anchored_entities` should have ≥2 |
| `acquired` regex misses cases like "in 2014" | Fixed in current code (loosened lookahead) — verify regex matches your text | Add a unit test in `tests/test_pipeline.py` (see `test_regex_extractor_finds_depends_on`) |
| DeBERTa verifier hangs on first call | Model download from HF Hub | Pre-download with `huggingface-cli download cross-encoder/nli-deberta-v3-base` |
| `streamlit-agraph` viz blank | Empty graph (no triples extracted) | Re-load with a corpus that has the regex-matched relations |

## Adding a new evaluation metric

`evaluation/multi_hop_qa.py` defines the metric set. To add a metric:
1. Add a function `metric_name(predictions, gold) -> float`.
2. Register in `evaluate_qa_examples()`.
3. Surface in `/v1/eval` response.

## Coding standards

- `ruff format` + `ruff check`
- `mypy --strict` on `src/`
- All cross-stage data uses Pydantic / `@dataclass(frozen=True)` for immutability.
- Citation tags are `[doc_id]`-bracketed inline — do not use other formats.

## Where to look first when debugging a regression

1. `/v1/graph` — does the extracted graph look sensible?
2. `claims[].coverage_ratio` for the failing answer — is the verifier the bug, or the retriever?
3. `docs/results/phase5_verifier.json` — has the heuristic-vs-DeBERTa delta moved?
4. `tests/test_pipeline.py::test_graph_retrieve_finds_relevant_edges` — the canonical multi-hop golden test.
