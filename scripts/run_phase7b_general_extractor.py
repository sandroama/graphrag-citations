"""Phase 7b — does a domain-general extractor close the HotpotQA gap?

WHAT THIS RUNS
--------------
Phase 7 (``docs/results/phase7_hotpotqa.json``) showed the corporate-relation
``RegexExtractor`` builds almost no graph on Wikipedia text (retrieval recall
0.003, cites on 16/500). This script runs a THIRD system —
``graphrag_general`` = the same deterministic graph pipeline with
``GeneralExtractor`` (capitalized-span entities + same-sentence co-occurrence
edges, pure stdlib) — on the EXACT same 500 questions, identified by the
``sample_hotpot_ids`` recorded in the committed Phase-7 JSON.

The two baselines (``flat_bm25``, ``graphrag`` = graphrag+regex) are NOT
re-run: their per-question raw outcomes are loaded verbatim from the committed
Phase-7 artifact, so the paired bootstrap CIs (general − flat, general −
regex) are computed against exactly the published numbers. A cheap
reproduction guard re-derives the committed aggregates from those per-question
rows and aborts on mismatch.

Also reports graph-size / coverage diagnostics per extractor (edges built,
items with a nonempty graph, questions with nonempty retrieval, cites-on
count) so the *mechanism* of any metric change is visible, not just the delta.

Outputs ``docs/results/phase7b_general_extractor.{json,md}``.

USAGE
-----
    python scripts/run_phase7b_general_extractor.py            # 20k resamples
    python scripts/run_phase7b_general_extractor.py --n-boot 5000

Deterministic: same committed question ids, deterministic pipeline, fixed
bootstrap seed. Nothing is downloaded; both the HotpotQA dev file and the
committed Phase-7 JSON must already exist.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))  # ponytail: scripts/ isn't a package; reuse compute_cis directly

from compute_cis import PerQuestion, _bootstrap_delta  # noqa: E402

from graphrag.data.hotpotqa_loader import HotpotExample, load_hotpotqa_dev  # noqa: E402
from graphrag.evaluation.multi_hop_benchmark import _graphrag_answer  # noqa: E402
from graphrag.evaluation.multi_hop_qa import evaluate  # noqa: E402
from graphrag.extraction.entity_extractor import RegexExtractor  # noqa: E402
from graphrag.extraction.general_extractor import GeneralExtractor  # noqa: E402
from graphrag.graph.networkx_store import GraphStore  # noqa: E402
from graphrag.verification.nli_verifier import verify  # noqa: E402

_ROOT = _HERE.parent
_DEFAULT_DATA = _ROOT / "data" / "hotpotqa" / "hotpot_dev_distractor_v1.json"
_PHASE7_JSON = _ROOT / "docs" / "results" / "phase7_hotpotqa.json"
_OUT_JSON = _ROOT / "docs" / "results" / "phase7b_general_extractor.json"
_OUT_MD = _ROOT / "docs" / "results" / "phase7b_general_extractor.md"

_BASELINES = ("flat_bm25", "graphrag")
_REPRO_TOL = 1e-3  # committed aggregates are rounded to 4 decimals


def _assert_committed_reproduces(phase7: dict) -> None:
    """Anti-fabrication guard: committed aggregates must be re-derivable from
    the committed per-question rows before we bootstrap against them."""
    rows = phase7["per_question"]
    for v in _BASELINES:
        acc = sum(1 for q in rows if q[v]["answer_correct"]) / len(rows)
        recall = sum(q[v]["retrieval_recall"] for q in rows) / len(rows)
        cited = [q[v]["citation_precision"] for q in rows if q[v]["citation_precision"] is not None]
        agg = phase7["aggregates"][v]
        ok = (
            abs(acc - agg["answer_accuracy"]) < _REPRO_TOL
            and abs(recall - agg["retrieval_recall"]) < _REPRO_TOL
            and abs(sum(cited) / len(cited) - agg["citation_precision"]) < _REPRO_TOL
            and len(cited) == agg["n_questions_cited"]
        )
        if not ok:
            raise SystemExit(
                f"ABORT: committed Phase-7 aggregates for {v!r} do not reproduce "
                "from the committed per-question rows; refusing to compare."
            )


def _run_general(item: HotpotExample, top_k: int) -> dict:
    """Run graphrag+GeneralExtractor on one item; same per-question quantities
    as scripts/run_phase7_hotpotqa.py plus graph diagnostics."""
    docs = item.documents
    triples = GeneralExtractor().extract_many(docs)
    store = GraphStore.from_triples(triples)

    t0 = time.perf_counter()
    ans = _graphrag_answer(item.qa.question, store, top_k)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    pred = verify(ans, docs)

    text_l = pred.answer.text.lower()
    answer_correct = any(g.lower() in text_l for g in item.qa.gold_answers)
    cited = sorted({d for c in pred.claims for d in c.claim.evidence_doc_ids})
    gold = set(item.qa.gold_doc_ids)
    recall = (len(set(cited) & gold) / len(gold)) if gold else 0.0
    cite_prec = (len(set(cited) & gold) / len(cited)) if cited else None

    return {
        "answer_correct": answer_correct,
        "retrieval_recall": round(recall, 4),
        "citation_precision": None if cite_prec is None else round(cite_prec, 4),
        "unsupported_claim_rate": round(pred.unsupported_rate, 4),
        "n_claims": len(pred.claims),
        "cited_doc_ids": cited,
        "latency_ms": round(latency_ms, 2),
        "n_edges_built": len(triples),
        "_verified": pred,
    }


def _delta_block(
    base_pq: PerQuestion,
    gen_pq: PerQuestion,
    base_recall: list[float],
    gen_recall: list[float],
    n_boot: int,
    seed: int,
    n_cited_base: int,
    n_cited_gen: int,
    n: int,
    base_name: str,
) -> dict:
    """Paired bootstrap CIs for (general − baseline), same machinery/gating as Phase 7."""
    rng = random.Random(seed)
    if min(n_cited_base, n_cited_gen) >= 5:
        cite_ci: dict = _bootstrap_delta(
            base_pq, gen_pq, "citation_precision", n_boot, rng
        ).as_dict()
    else:
        cite_ci = {
            "point_estimate": None,
            "ci95_low": None,
            "ci95_high": None,
            "undefined_because": (
                f"{base_name} cited >=1 doc on {n_cited_base}/{n} questions, "
                f"graphrag_general on {n_cited_gen}/{n}; the conditional "
                "citation-precision delta has no meaningful support"
            ),
        }
    acc_ci = _bootstrap_delta(base_pq, gen_pq, "accuracy", n_boot, rng).as_dict()
    recall_ci = _bootstrap_delta(
        PerQuestion(base_recall, [None] * n),
        PerQuestion(gen_recall, [None] * n),
        "accuracy",
        n_boot,
        rng,
    ).as_dict()
    return {
        "citation_precision": cite_ci,
        "substring_accuracy": acc_ci,
        "retrieval_recall": recall_ci,
    }


def run(data_path: Path, top_k: int, n_boot: int, seed: int) -> dict:
    phase7 = json.loads(_PHASE7_JSON.read_text())
    _assert_committed_reproduces(phase7)
    ids: list[str] = phase7["meta"]["sample_hotpot_ids"]
    n = len(ids)
    committed_rows = {q["hotpot_id"]: q for q in phase7["per_question"]}

    by_id = {ex.hotpot_id: ex for ex in load_hotpotqa_dev(data_path)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"ABORT: {len(missing)} Phase-7 question ids missing from {data_path}")
    items = [by_id[i] for i in ids]  # committed Phase-7 order

    per_question: list[dict] = []
    verified_gen = []
    regex_edges_total = 0
    regex_items_with_edges = 0
    for item in items:
        row = _run_general(item, top_k)
        verified_gen.append(row.pop("_verified"))
        # Regex-extractor graph size, recomputed here (deterministic, cheap) —
        # the committed Phase-7 JSON did not record edge counts.
        n_regex_edges = len(RegexExtractor().extract_many(item.documents))
        regex_edges_total += n_regex_edges
        regex_items_with_edges += 1 if n_regex_edges else 0
        c = committed_rows[item.hotpot_id]
        per_question.append(
            {
                "hotpot_id": item.hotpot_id,
                "type": item.qa_type,
                "level": item.level,
                "question": item.qa.question,
                "gold_answer": item.qa.gold_answers[0],
                "gold_doc_ids": item.qa.gold_doc_ids,
                "graphrag_general": row,
                "n_regex_edges_built": n_regex_edges,
                # Committed baseline raw outcomes, copied verbatim for pairing.
                "flat_bm25": c["flat_bm25"],
                "graphrag": c["graphrag"],
            }
        )

    # Aggregate the new variant through the SAME evaluate() as Phase 7.
    m = evaluate([it.qa for it in items], verified_gen)
    agg_gen = m.as_dict()
    lat = [q["graphrag_general"]["latency_ms"] for q in per_question]
    agg_gen["latency_avg_ms"] = round(sum(lat) / len(lat), 2)
    agg_gen["n_questions_cited"] = sum(
        1 for q in per_question if q["graphrag_general"]["cited_doc_ids"]
    )

    gen_edges_total = sum(q["graphrag_general"]["n_edges_built"] for q in per_question)
    diagnostics = {
        "regex_extractor": {
            "edges_built_total": regex_edges_total,
            "items_with_nonempty_graph": regex_items_with_edges,
            "questions_with_nonempty_retrieval": sum(
                1 for q in per_question if q["graphrag"]["n_claims"] > 0
            ),
            "n_questions_cited": phase7["aggregates"]["graphrag"]["n_questions_cited"],
        },
        "general_extractor": {
            "edges_built_total": gen_edges_total,
            "edges_built_mean_per_item": round(gen_edges_total / n, 2),
            "items_with_nonempty_graph": sum(
                1 for q in per_question if q["graphrag_general"]["n_edges_built"] > 0
            ),
            "questions_with_nonempty_retrieval": sum(
                1 for q in per_question if q["graphrag_general"]["n_claims"] > 0
            ),
            "n_questions_cited": agg_gen["n_questions_cited"],
        },
    }

    def _pq(rows_key: str) -> tuple[PerQuestion, list[float]]:
        pq = PerQuestion(
            answer_correct=[1.0 if q[rows_key]["answer_correct"] else 0.0 for q in per_question],
            citation_precision=[q[rows_key]["citation_precision"] for q in per_question],
        )
        recall = [q[rows_key]["retrieval_recall"] for q in per_question]
        return pq, recall

    flat_pq, flat_recall = _pq("flat_bm25")
    regex_pq, regex_recall = _pq("graphrag")
    gen_pq, gen_recall = _pq("graphrag_general")

    deltas = {
        "general_minus_flat": _delta_block(
            flat_pq,
            gen_pq,
            flat_recall,
            gen_recall,
            n_boot,
            seed,
            phase7["aggregates"]["flat_bm25"]["n_questions_cited"],
            agg_gen["n_questions_cited"],
            n,
            "flat_bm25",
        ),
        "general_minus_regex_graphrag": _delta_block(
            regex_pq,
            gen_pq,
            regex_recall,
            gen_recall,
            n_boot,
            seed,
            phase7["aggregates"]["graphrag"]["n_questions_cited"],
            agg_gen["n_questions_cited"],
            n,
            "graphrag (regex)",
        ),
    }

    return {
        "meta": {
            "dataset": phase7["meta"]["dataset"],
            "dataset_license": phase7["meta"]["dataset_license"],
            "n_questions": n,
            "question_ids_from": "docs/results/phase7_hotpotqa.json meta.sample_hotpot_ids (same 500 questions, same order)",
            "top_k": top_k,
            "n_bootstrap": n_boot,
            "bootstrap_seed": seed,
            "pipeline": (
                "Same deterministic Phase-4/7 pipeline; the ONLY change is the "
                "extractor: GeneralExtractor (capitalized-span entities + "
                "same-sentence co-occurrence edges, pure stdlib) instead of the "
                "corporate-relation RegexExtractor. flat_bm25 and graphrag "
                "(regex) rows are copied verbatim from the committed Phase-7 "
                "per-question outcomes, not re-run."
            ),
            "ci_method": (
                "Paired percentile bootstrap over questions (scripts/compute_cis.py "
                "machinery), citation precision conditioned on cited questions — "
                "identical to Phase 7."
            ),
        },
        "aggregates": {
            "flat_bm25": phase7["aggregates"]["flat_bm25"],
            "graphrag": phase7["aggregates"]["graphrag"],
            "graphrag_general": agg_gen,
        },
        "graph_diagnostics": diagnostics,
        "deltas": deltas,
        "per_question": per_question,
    }


def _pp(x: float | None) -> str:
    return "undefined" if x is None else f"{x * 100:+.1f}pp"


def _ci_str(ci: dict) -> str:
    if ci.get("point_estimate") is None:
        return "undefined (see JSON `undefined_because`)"
    return f"[{_pp(ci['ci95_low'])}, {_pp(ci['ci95_high'])}]"


def write_outputs(result: dict) -> None:
    _OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    _OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")

    meta = result["meta"]
    agg = result["aggregates"]
    diag = result["graph_diagnostics"]
    rows = "\n".join(
        f"| **{v}** | {a['n_examples']} | {a['answer_accuracy']:.2f} | "
        f"{a['retrieval_recall']:.2f} | {a['citation_precision']:.2f} "
        f"(over {a['n_questions_cited']} cited) | {a['unsupported_claim_rate']:.2f} | "
        f"{a['latency_avg_ms']:.1f} |"
        for v, a in agg.items()
    )

    def _delta_rows(block: dict) -> str:
        return "\n".join(
            f"| {name} | {_pp(ci['point_estimate'])} | {_ci_str(ci)} |"
            for name, ci in (
                ("Citation precision", block["citation_precision"]),
                ("Substring answer accuracy", block["substring_accuracy"]),
                ("Retrieval recall", block["retrieval_recall"]),
            )
        )

    g = diag["general_extractor"]
    r = diag["regex_extractor"]
    n = meta["n_questions"]
    md = (
        "# Phase 7b — HotpotQA: does a domain-general extractor close the gap?\n\n"
        f"> Same **n={n}** questions as Phase 7 (ids taken from the committed "
        "[`phase7_hotpotqa.json`](phase7_hotpotqa.json) meta), same deterministic "
        "pipeline; the only change in the new row is the extractor: "
        "`GeneralExtractor` (capitalized-span entities + same-sentence "
        "co-occurrence edges, pure stdlib — no spaCy, no LLM). The `flat_bm25` "
        "and `graphrag` (regex) rows are the committed Phase-7 outcomes, copied "
        "verbatim for pairing, not re-run. Generated by "
        "`scripts/run_phase7b_general_extractor.py`.\n\n"
        "| Variant | N | Acc | Recall | Cite-prec | Unsup-rate | Latency (ms) |\n"
        "|---|---|---|---|---|---|---|\n"
        f"{rows}\n\n"
        "## Graph-size / coverage diagnostics (the mechanism)\n\n"
        "| Diagnostic | regex extractor | general extractor |\n"
        "|---|---|---|\n"
        f"| Edges built (all {n} items) | {r['edges_built_total']} | "
        f"{g['edges_built_total']} ({g['edges_built_mean_per_item']}/item) |\n"
        f"| Items with a nonempty graph | {r['items_with_nonempty_graph']}/{n} | "
        f"{g['items_with_nonempty_graph']}/{n} |\n"
        f"| Questions with nonempty retrieval | "
        f"{r['questions_with_nonempty_retrieval']}/{n} | "
        f"{g['questions_with_nonempty_retrieval']}/{n} |\n"
        f"| Questions citing >=1 doc | {r['n_questions_cited']}/{n} | "
        f"{g['n_questions_cited']}/{n} |\n\n"
        "## Paired bootstrap 95% CIs — GraphRAG(general) − Flat BM25\n\n"
        "| Delta | Point | 95% CI |\n"
        "|---|---|---|\n"
        f"{_delta_rows(result['deltas']['general_minus_flat'])}\n\n"
        "## Paired bootstrap 95% CIs — GraphRAG(general) − GraphRAG(regex)\n\n"
        "| Delta | Point | 95% CI |\n"
        "|---|---|---|\n"
        f"{_delta_rows(result['deltas']['general_minus_regex_graphrag'])}\n\n"
        "## Honest read\n\n"
        "See the numbers above — this file is generated; the narrative lives in "
        "the README's Real-data check section and NEXT_STEPS.md.\n"
    )
    _OUT_MD.write_text(md)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(_DEFAULT_DATA), help="HotpotQA dev JSON path")
    p.add_argument("--top-k", type=int, default=8, help="retrieval top_k (matches Phase 7)")
    p.add_argument("--n-boot", type=int, default=20_000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = p.parse_args()

    t0 = time.perf_counter()
    result = run(Path(args.data), args.top_k, args.n_boot, args.seed)
    write_outputs(result)
    wall = time.perf_counter() - t0

    print(f"wrote {_OUT_JSON}")
    print(f"wrote {_OUT_MD}")
    for v, a in result["aggregates"].items():
        print(
            f"  {v:<16} n={a['n_examples']}  acc={a['answer_accuracy']:.3f}  "
            f"recall={a['retrieval_recall']:.3f}  cite-prec={a['citation_precision']:.3f} "
            f"(cited on {a['n_questions_cited']})  unsup={a['unsupported_claim_rate']:.3f}"
        )
    for base, block in result["deltas"].items():
        for name, ci in block.items():
            print(f"  Δ {base} / {name:<20} {_pp(ci['point_estimate'])}  CI {_ci_str(ci)}")
    print(f"  wall time {wall:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
