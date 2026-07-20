"""Phase 7d — coverage-aware router on HotpotQA.

THE RULE (pre-retrieval signal, no outcome leakage)
---------------------------------------------------
Answer with **GraphRAG(title_link)** when the title-link graph contains at
least one question anchor
(``graph_diagnostics.title_link.question_anchor_found`` in the committed
Phase-7 extractor-ablation artifact); otherwise fall back to **flat BM25**.

``question_anchor_found`` is computed as ``candidate_entities(question) ∩
graph_nodes`` — question text against graph structure only. It reads no gold
label and no branch outcome, so the router is decidable at inference time on
an unseen question: this is a deployable rule, not post-hoc selection.

Provenance, stated honestly: the rule was written in the same working session
as this result, so it carries **no independent pre-registration timestamp** —
do not read it as a pre-registered protocol. Its defensibility rests on the
verifiable leakage-free property above, not on the order it was written in.
It is the only routing rule this script evaluates; other graph diagnostics
recorded in the source artifact (e.g. ``gold_docs_connected``) are gold-derived
and would NOT be legitimate routing signals.

WHY COMPOSITION IS EXACT (no re-run)
------------------------------------
The Phase-7 pipeline is deterministic and both branches' per-question outcomes
are already recorded in ``phase7_hotpotqa_extractor_ablation.json`` for the
identical questions and contexts. The router's per-question outcome is
therefore *exactly* the recorded outcome of whichever branch the rule selects
— composing recorded rows is bit-identical to re-running, and invents nothing.
A reproduction guard first re-derives every committed aggregate from the
committed per-question rows and aborts on mismatch (same anti-fabrication
contract as ``run_phase7b_general_extractor.py``).

Latency caveat: per-question ``latency_ms`` covers retrieval + generation +
verification only (as in the source artifact); the router additionally needs
the title-link graph build + anchor check before deciding, which is not
included in either branch's recorded latency.

Outputs ``docs/results/phase7d_coverage_router.{json,md}``.

USAGE
-----
    python scripts/run_phase7d_router.py             # 20k resamples, seed=0
    python scripts/run_phase7d_router.py --n-boot 5000

Deterministic: fixed inputs, fixed bootstrap seed.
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

_ROOT = _HERE.parent
_ABLATION_JSON = _ROOT / "docs" / "results" / "phase7_hotpotqa_extractor_ablation.json"
_OUT_JSON = _ROOT / "docs" / "results" / "phase7d_coverage_router.json"
_OUT_MD = _ROOT / "docs" / "results" / "phase7d_coverage_router.md"

_ROUTE_ON = "graphrag_title_link"
_FALLBACK = "flat_bm25"
_ROUTER = "router_title_link_flat"
_RULE = (
    "route to graphrag_title_link iff "
    "graph_diagnostics.title_link.question_anchor_found else flat_bm25"
)
_REPRO_TOL = 1e-3  # committed aggregates are rounded to 4 decimals

_OUTCOME_FIELDS = (
    "answer_correct",
    "retrieval_recall",
    "citation_precision",
    "unsupported_claim_rate",
    "n_claims",
    "cited_doc_ids",
    "latency_ms",
)


def _aggregate(rows: list[dict]) -> dict:
    """Same aggregate definitions (and key names) as the source artifact."""
    n = len(rows)
    cited = [r["citation_precision"] for r in rows if r["citation_precision"] is not None]
    return {
        "n_examples": n,
        "answer_accuracy": round(sum(1 for r in rows if r["answer_correct"]) / n, 4),
        "retrieval_recall": round(sum(r["retrieval_recall"] for r in rows) / n, 4),
        "citation_precision": round(sum(cited) / len(cited), 4) if cited else 0.0,
        "unsupported_claim_rate": round(
            sum(r["unsupported_claim_rate"] for r in rows) / n, 4
        ),
        "latency_avg_ms": round(sum(r["latency_ms"] for r in rows) / n, 2),
        "n_questions_cited": len(cited),
    }


def _assert_committed_reproduces(result: dict) -> None:
    """Abort unless every committed aggregate re-derives from the committed rows."""
    rows = result["per_question"]
    for variant, committed in result["aggregates"].items():
        got = _aggregate([row[variant] for row in rows])
        bad = [
            f"{variant}.{key}: recomputed {got[key]!r} != committed {committed[key]!r}"
            for key in ("answer_accuracy", "retrieval_recall", "citation_precision")
            if abs(got[key] - committed[key]) > _REPRO_TOL
        ]
        if got["n_questions_cited"] != committed["n_questions_cited"]:
            bad.append(f"{variant}.n_questions_cited mismatch")
        if bad:
            raise SystemExit(
                "ABORT: committed ablation aggregates do not reproduce from the "
                "committed per-question rows; refusing to route.\n  " + "\n  ".join(bad)
            )


def _pq(rows: list[dict]) -> tuple[PerQuestion, list[float]]:
    pq = PerQuestion(
        answer_correct=[1.0 if r["answer_correct"] else 0.0 for r in rows],
        citation_precision=[r["citation_precision"] for r in rows],
    )
    return pq, [r["retrieval_recall"] for r in rows]


def _delta_block(
    base_rows: list[dict], router_rows: list[dict], n_boot: int, seed: int
) -> dict:
    """Paired bootstrap CIs for (router − baseline), Phase-7 machinery/conventions."""
    rng = random.Random(seed)
    base_pq, base_recall = _pq(base_rows)
    router_pq, router_recall = _pq(router_rows)
    n = len(base_rows)
    return {
        "citation_precision": _bootstrap_delta(
            base_pq, router_pq, "citation_precision", n_boot, rng
        ).as_dict(),
        "substring_accuracy": _bootstrap_delta(
            base_pq, router_pq, "accuracy", n_boot, rng
        ).as_dict(),
        "retrieval_recall": _bootstrap_delta(
            PerQuestion(base_recall, [None] * n),
            PerQuestion(router_recall, [None] * n),
            "accuracy",
            n_boot,
            rng,
        ).as_dict(),
    }


def run(n_boot: int, seed: int) -> dict:
    source = json.loads(_ABLATION_JSON.read_text(encoding="utf-8"))
    _assert_committed_reproduces(source)

    per_question: list[dict] = []
    for row in source["per_question"]:
        routed_to = (
            _ROUTE_ON
            if row["graph_diagnostics"]["title_link"]["question_anchor_found"]
            else _FALLBACK
        )
        per_question.append(
            {
                "hotpot_id": row["hotpot_id"],
                "routed_to": routed_to,
                # The chosen branch's committed outcome, copied verbatim.
                **{field: row[routed_to][field] for field in _OUTCOME_FIELDS},
            }
        )

    flat_rows = [row[_FALLBACK] for row in source["per_question"]]
    title_rows = [row[_ROUTE_ON] for row in source["per_question"]]

    return {
        "meta": {
            "dataset": source["meta"]["dataset"],
            "dataset_license": source["meta"]["dataset_license"],
            "n_questions": source["meta"]["n_questions"],
            "sample_seed": source["meta"]["sample_seed"],
            "source_artifact": _ABLATION_JSON.name,
            "routing_rule": _RULE,
            "routing_signal_provenance": (
                "question_anchor_found = candidate_entities(question) ∩ graph_nodes; "
                "uses no gold label and no branch outcome, so the rule is decidable "
                "at inference time (leakage-free). It was written in the same session "
                "as this result and carries no independent pre-registration timestamp."
            ),
            "n_bootstrap": n_boot,
            "bootstrap_seed": seed,
            "pipeline": (
                "Coverage-aware router composed from the committed Phase-7 "
                "extractor-ablation per-question rows (deterministic pipeline, "
                "identical questions/contexts, so composition is exact — nothing "
                "is re-run). The routing signal is a pre-retrieval graph "
                "diagnostic, never the outcome."
            ),
            "ci_method": source["meta"]["ci_method"],
            "latency_caveat": (
                "latency_ms covers retrieval+generation+verification only; the "
                "router's graph build + anchor check is not included."
            ),
        },
        "routing": {
            "rule": _RULE,
            "n_routed_title_link": sum(
                1 for r in per_question if r["routed_to"] == _ROUTE_ON
            ),
            "n_routed_flat": sum(1 for r in per_question if r["routed_to"] == _FALLBACK),
        },
        "aggregates": {
            _FALLBACK: source["aggregates"][_FALLBACK],
            _ROUTE_ON: source["aggregates"][_ROUTE_ON],
            _ROUTER: _aggregate(per_question),
        },
        "paired_deltas": {
            f"{_ROUTER}_minus_{_FALLBACK}": _delta_block(
                flat_rows, per_question, n_boot, seed
            ),
            f"{_ROUTER}_minus_{_ROUTE_ON}": _delta_block(
                title_rows, per_question, n_boot, seed + 10_000
            ),
        },
        "per_question": per_question,
    }


def _pp(x: float | None) -> str:
    return "undefined" if x is None else f"{x * 100:+.1f}pp"


def _ci_str(ci: dict) -> str:
    if ci.get("point_estimate") is None:
        return "undefined"
    return f"[{_pp(ci['ci95_low'])}, {_pp(ci['ci95_high'])}]"


def write_outputs(result: dict) -> None:
    _OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    _OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    meta = result["meta"]
    routing = result["routing"]
    n = meta["n_questions"]
    rows = "\n".join(
        f"| **{variant}** | {agg['answer_accuracy']:.3f} | {agg['retrieval_recall']:.3f} | "
        f"{agg['citation_precision']:.3f} ({agg['n_questions_cited']}/{n} cited) | "
        f"{agg['unsupported_claim_rate']:.3f} |"
        for variant, agg in result["aggregates"].items()
    )
    delta_rows = "\n".join(
        f"| {name} | {_pp(block['citation_precision']['point_estimate'])} "
        f"{_ci_str(block['citation_precision'])} | "
        f"{_pp(block['substring_accuracy']['point_estimate'])} "
        f"{_ci_str(block['substring_accuracy'])} | "
        f"{_pp(block['retrieval_recall']['point_estimate'])} "
        f"{_ci_str(block['retrieval_recall'])} |"
        for name, block in result["paired_deltas"].items()
    )
    md = f"""# Phase 7d — coverage-aware router

> **Rule:** answer with
> GraphRAG(title_link) when the title-link graph anchors the question
> (`question_anchor_found`), else fall back to flat BM25. The signal is
> `candidate_entities(question) ∩ graph_nodes` — no gold label, no branch
> outcome — so the rule is decidable at inference time (leakage-free), though it
> carries **no independent pre-registration timestamp**: it was written in the
> same session as this result. Composed verbatim from
> the committed per-question rows in
> [`{meta["source_artifact"]}`]({meta["source_artifact"]}) (deterministic
> pipeline, identical inputs — composition is exact; nothing re-run). n={n},
> routed to title-link on {routing["n_routed_title_link"]}, flat on
> {routing["n_routed_flat"]}. Generated by `scripts/run_phase7d_router.py`.

## End-to-end results

| Variant | Accuracy | Recall | Citation precision | Unsupported |
|---|---:|---:|---:|---:|
{rows}

## Paired bootstrap deltas (router minus baseline)

| Comparison | Citation precision | Substring accuracy | Retrieval recall |
|---|---:|---:|---:|
{delta_rows}

Intervals are paired percentile-bootstrap 95% CIs over the same questions
({meta["n_bootstrap"]:,} resamples, seed={meta["bootstrap_seed"]}). Citation
precision stays conditioned on questions with at least one citation; the router
cites on {result["aggregates"]["router_title_link_flat"]["n_questions_cited"]}/{n}
because flat BM25 covers every fallback question. {meta["latency_caveat"]}
"""
    _OUT_MD.write_text(md, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=20_000, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = parser.parse_args()

    t0 = time.perf_counter()
    result = run(args.n_boot, args.seed)
    write_outputs(result)

    print(f"wrote {_OUT_JSON}")
    print(f"wrote {_OUT_MD}")
    routing = result["routing"]
    print(
        f"  routed: title_link on {routing['n_routed_title_link']}, "
        f"flat on {routing['n_routed_flat']}"
    )
    for variant, agg in result["aggregates"].items():
        print(
            f"  {variant:<24} acc={agg['answer_accuracy']:.3f}  "
            f"recall={agg['retrieval_recall']:.3f}  "
            f"cite-prec={agg['citation_precision']:.3f} "
            f"({agg['n_questions_cited']}/{agg['n_examples']} cited)  "
            f"unsup={agg['unsupported_claim_rate']:.3f}"
        )
    for name, block in result["paired_deltas"].items():
        for metric, ci in block.items():
            print(f"  Δ {name} / {metric:<20} {_pp(ci['point_estimate'])}  CI {_ci_str(ci)}")
    print(f"  wall time {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
