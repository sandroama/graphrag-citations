"""Guard tests that lock published headline numbers to their source artifacts.

These are pure-stdlib, CPU-only, fast (<50 ms) checks with **no model download**.
Their job is to make documentation drift fail *loudly* in CI: if anyone edits a
results JSON, the README badge, or a headline figure without keeping the others in
sync, one of these assertions breaks. They assert nothing that isn't already a
real value in ``docs/results/*.json`` — they invent no numbers.

Covered contracts:
  1. Phase-4 headline citation-precision (flat 0.231 -> graphrag 0.491) and the
     CI artifact's ``committed_*`` fields agree with the source means to 1e-6
     (mirrors the runtime assert in ``scripts/compute_cis.py``).
  2. Phase-5 verifier latency ratio rounds to the README's "22,555x" claim and
     the support rates are 0.659 / 0.636.
  3. The README "tests-N passing" badge matches the number of tests pytest
     actually collects (catches the "23 vs 31" class of stale-count drift).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_RESULTS = _ROOT / "docs" / "results"


def _load_json(name: str):
    return json.loads((_RESULTS / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 1. Phase-4 citation-precision headline (flat 0.23 -> graphrag 0.49)
# --------------------------------------------------------------------------- #


def test_phase4_citation_precision_headline_matches_source_json():
    """flat_bm25 ~ 0.231 and graphrag ~ 0.491 cite-precision — the published
    +26pp headline. Locks the exact source values, not rounded display strings."""
    rows = {r["variant"]: r for r in _load_json("phase4_multi_hop.json")}

    assert rows["flat_bm25"]["citation_precision"] == 0.23125
    assert abs(rows["graphrag"]["citation_precision"] - 0.4914965986394558) < 1e-9

    # The rounded headline used throughout the docs.
    assert round(rows["flat_bm25"]["citation_precision"], 2) == 0.23
    assert round(rows["graphrag"]["citation_precision"], 2) == 0.49

    # Substring-accuracy trade-off direction (1.00 -> 0.50).
    assert rows["flat_bm25"]["answer_accuracy"] == 1.0
    assert rows["graphrag"]["answer_accuracy"] == 0.5


def test_phase4_n_examples_is_20_for_every_variant():
    """Every variant in the canonical JSON is the n=20 run (guards the n=8 drift)."""
    rows = _load_json("phase4_multi_hop.json")
    assert rows, "phase4_multi_hop.json is empty"
    for r in rows:
        assert r["n_examples"] == 20, f"{r['variant']} is not n=20"


def test_confidence_intervals_committed_fields_reproduce_source_means():
    """The CI artifact carries ``committed_flat`` / ``committed_graphrag`` copies of
    the Phase-4 means; they must equal the source JSON to 1e-6. This is the same
    anti-fabrication contract scripts/compute_cis.py enforces at runtime."""
    src = {r["variant"]: r for r in _load_json("phase4_multi_hop.json")}
    ci = _load_json("phase4_confidence_intervals.json")

    cp = ci["citation_precision_delta"]
    assert abs(cp["committed_flat"] - src["flat_bm25"]["citation_precision"]) < 1e-6
    assert abs(cp["committed_graphrag"] - src["graphrag"]["citation_precision"]) < 1e-6

    acc = ci["substring_accuracy_delta"]
    assert abs(acc["committed_flat"] - src["flat_bm25"]["answer_accuracy"]) < 1e-6
    assert abs(acc["committed_graphrag"] - src["graphrag"]["answer_accuracy"]) < 1e-6


def test_confidence_interval_point_estimate_is_plus_26pp():
    """The citation-precision delta point estimate rounds to the published +26pp,
    its 95% CI excludes 0, and the substring-accuracy delta is -50pp."""
    ci = _load_json("phase4_confidence_intervals.json")

    cp = ci["citation_precision_delta"]
    assert round(cp["point_estimate"] * 100) == 26
    assert cp["ci95_low"] > 0, "citation-precision CI must exclude 0 (the win is real)"
    # Point estimate is exactly graphrag_mean - flat_mean within rounding.
    assert abs(cp["point_estimate"] - (cp["graphrag_mean"] - cp["flat_mean"])) < 1e-3

    acc = ci["substring_accuracy_delta"]
    assert round(acc["point_estimate"] * 100) == -50


# --------------------------------------------------------------------------- #
# 2. Phase-5 verifier study (22,555x latency, 0.659 / 0.636 support)
# --------------------------------------------------------------------------- #


def test_phase5_verifier_latency_ratio_is_22555x():
    """README claims the DeBERTa verifier is ~22,555x the heuristic's latency.
    9022.0 / 0.4 == 22555 exactly."""
    rows = _load_json("phase5_verifier.json")
    heur = next(r for r in rows if "heuristic" in r["verifier"])
    deb = next(r for r in rows if "DeBERTa" in r["verifier"])

    assert heur["total_latency_ms"] == 0.4
    assert deb["total_latency_ms"] == 9022.0
    assert round(deb["total_latency_ms"] / heur["total_latency_ms"]) == 22555


def test_phase5_verifier_support_rates_match_docs():
    """Support rates 0.659 (heuristic) and 0.636 (DeBERTa) — agree within 2.3pp."""
    rows = _load_json("phase5_verifier.json")
    heur = next(r for r in rows if "heuristic" in r["verifier"])
    deb = next(r for r in rows if "DeBERTa" in r["verifier"])

    assert round(heur["claim_support_rate"], 3) == 0.659
    assert round(deb["claim_support_rate"], 3) == 0.636
    # "agree within 2.3pp" — a 1-claim difference at n=44.
    assert heur["n_claims"] == deb["n_claims"] == 44
    assert abs(heur["claim_support_rate"] - deb["claim_support_rate"]) < 0.024


# --------------------------------------------------------------------------- #
# 3. Phase-7 HotpotQA (n=500 real-data run) — the n=20 unblock
# --------------------------------------------------------------------------- #


def test_phase7_hotpotqa_headline_matches_source_json():
    """Locks the published Phase-7 numbers: on 500 HotpotQA dev questions the
    n=20 citation-precision win does NOT transfer (graphrag cites on 16/500;
    conditional cite-prec 0.156 vs flat 0.221, CI includes 0)."""
    r = _load_json("phase7_hotpotqa.json")

    assert r["meta"]["n_questions"] == 500
    assert r["meta"]["sample_seed"] == 0

    agg = r["aggregates"]
    assert agg["flat_bm25"]["citation_precision"] == 0.2208
    assert agg["graphrag"]["citation_precision"] == 0.1562
    assert agg["flat_bm25"]["answer_accuracy"] == 0.584
    assert agg["graphrag"]["answer_accuracy"] == 0.032
    assert agg["graphrag"]["n_questions_cited"] == 16
    assert agg["flat_bm25"]["n_questions_cited"] == 500

    cp = r["deltas_graphrag_minus_flat"]["citation_precision"]
    assert cp["ci95_low"] < 0 < cp["ci95_high"], (
        "the HotpotQA citation-precision CI includes 0 — the honest 'does not "
        "transfer' verdict; if a rerun changes this, update docs deliberately"
    )


def test_phase7_per_question_rows_reproduce_aggregates():
    """Anti-fabrication guard: the aggregate means in the JSON must be exactly
    recomputable from the shipped per-question raw outcomes."""
    r = _load_json("phase7_hotpotqa.json")
    rows = r["per_question"]
    assert len(rows) == r["meta"]["n_questions"] == len(r["meta"]["sample_hotpot_ids"])

    for variant in ("flat_bm25", "graphrag"):
        acc = sum(1 for q in rows if q[variant]["answer_correct"]) / len(rows)
        recall = sum(q[variant]["retrieval_recall"] for q in rows) / len(rows)
        cited = [
            q[variant]["citation_precision"]
            for q in rows
            if q[variant]["citation_precision"] is not None
        ]
        cite_prec = sum(cited) / len(cited)

        agg = r["aggregates"][variant]
        assert abs(acc - agg["answer_accuracy"]) < 1e-3
        assert abs(recall - agg["retrieval_recall"]) < 1e-3
        assert abs(cite_prec - agg["citation_precision"]) < 1e-3
        assert len(cited) == agg["n_questions_cited"]


# --------------------------------------------------------------------------- #
# 3b. Phase-7b HotpotQA with the domain-general extractor
# --------------------------------------------------------------------------- #


def test_phase7b_general_extractor_headline_matches_source_json():
    """Locks the published Phase-7b numbers: swapping the corporate regex
    extractor for the domain-general heuristic one closes the coverage gap
    (cites on 495/500 vs 16/500) and lifts conditional citation precision above
    flat BM25 (+8.6pp, CI excludes 0) — while accuracy and recall still trail
    flat, which is the honest headline."""
    r = _load_json("phase7b_general_extractor.json")
    assert r["meta"]["n_questions"] == 500

    agg = r["aggregates"]["graphrag_general"]
    assert agg["citation_precision"] == 0.3071
    assert agg["answer_accuracy"] == 0.262
    assert agg["retrieval_recall"] == 0.568
    assert agg["n_questions_cited"] == 495

    # Baseline rows are the committed Phase-7 outcomes, copied verbatim.
    p7 = _load_json("phase7_hotpotqa.json")
    assert r["aggregates"]["flat_bm25"] == p7["aggregates"]["flat_bm25"]
    assert r["aggregates"]["graphrag"] == p7["aggregates"]["graphrag"]

    # The mechanism: graph coverage exploded (105 -> 45,295 edges over 500 items).
    diag = r["graph_diagnostics"]
    assert diag["regex_extractor"]["edges_built_total"] == 105
    assert diag["general_extractor"]["edges_built_total"] == 45295
    assert diag["general_extractor"]["questions_with_nonempty_retrieval"] == 495

    d = r["deltas"]["general_minus_flat"]
    assert d["citation_precision"]["ci95_low"] > 0, (
        "cite-precision win over flat must exclude 0; if a rerun changes this, "
        "update docs deliberately"
    )
    assert d["substring_accuracy"]["ci95_high"] < 0, "accuracy still trails flat"
    assert d["retrieval_recall"]["ci95_high"] < 0, "recall still trails flat"


def test_phase7b_per_question_rows_reproduce_aggregates():
    """Anti-fabrication guard: the graphrag_general aggregates must be exactly
    recomputable from the shipped per-question raw outcomes, and the question
    ids must be the same 500 (same order) as the committed Phase-7 run."""
    r = _load_json("phase7b_general_extractor.json")
    p7 = _load_json("phase7_hotpotqa.json")
    rows = r["per_question"]
    assert [q["hotpot_id"] for q in rows] == p7["meta"]["sample_hotpot_ids"]

    v = "graphrag_general"
    acc = sum(1 for q in rows if q[v]["answer_correct"]) / len(rows)
    recall = sum(q[v]["retrieval_recall"] for q in rows) / len(rows)
    cited = [q[v]["citation_precision"] for q in rows if q[v]["citation_precision"] is not None]

    agg = r["aggregates"][v]
    assert abs(acc - agg["answer_accuracy"]) < 1e-3
    assert abs(recall - agg["retrieval_recall"]) < 1e-3
    assert abs(sum(cited) / len(cited) - agg["citation_precision"]) < 1e-3
    assert len(cited) == agg["n_questions_cited"]


# --------------------------------------------------------------------------- #
# 3c. Controlled regex-vs-title-link extractor ablation
# --------------------------------------------------------------------------- #


def test_phase7_title_link_ablation_records_coverage_and_honest_tradeoffs():
    """Title links repair graph construction and citation precision, while
    recall and answer-string accuracy still trail flat BM25."""
    result = _load_json("phase7_hotpotqa_extractor_ablation.json")
    assert result["meta"]["n_questions"] == 500
    assert result["meta"]["sample_seed"] == 0
    assert result["meta"]["extractors"] == ["regex", "title_link"]

    title_link = result["aggregates"]["graphrag_title_link"]
    assert title_link["citation_precision"] == 0.5212
    assert title_link["retrieval_recall"] == 0.564
    assert title_link["answer_accuracy"] == 0.496
    assert title_link["unsupported_claim_rate"] == 0.0
    assert title_link["n_questions_cited"] == 356

    coverage = result["graph_coverage"]
    assert coverage["regex"]["question_anchor_rate"] == 0.032
    assert coverage["title_link"]["question_anchor_rate"] == 0.712
    assert coverage["title_link"]["gold_docs_connected_rate"] == 0.684
    assert coverage["title_link"]["mean_document_provenance_coverage"] == 1.0

    versus_flat = result["paired_deltas"]["graphrag_title_link_minus_flat_bm25"]
    assert versus_flat["citation_precision"]["ci95_low"] > 0
    assert versus_flat["retrieval_recall"]["ci95_high"] < 0
    assert versus_flat["substring_accuracy"]["ci95_high"] < 0


def test_phase7_title_link_raw_rows_reproduce_aggregates_and_coverage():
    result = _load_json("phase7_hotpotqa_extractor_ablation.json")
    rows = result["per_question"]
    assert len(rows) == result["meta"]["n_questions"] == 500

    for variant, aggregate in result["aggregates"].items():
        accuracy = sum(row[variant]["answer_correct"] for row in rows) / len(rows)
        recall = sum(row[variant]["retrieval_recall"] for row in rows) / len(rows)
        citation_values = [
            row[variant]["citation_precision"]
            for row in rows
            if row[variant]["citation_precision"] is not None
        ]
        assert abs(accuracy - aggregate["answer_accuracy"]) < 1e-3
        assert abs(recall - aggregate["retrieval_recall"]) < 1e-3
        assert abs(
            sum(citation_values) / len(citation_values) - aggregate["citation_precision"]
        ) < 1e-3
        assert len(citation_values) == aggregate["n_questions_cited"]

    for extractor, coverage in result["graph_coverage"].items():
        anchor_rate = sum(
            row["graph_diagnostics"][extractor]["question_anchor_found"] for row in rows
        ) / len(rows)
        connected_rate = sum(
            row["graph_diagnostics"][extractor]["gold_docs_connected"] for row in rows
        ) / len(rows)
        assert abs(anchor_rate - coverage["question_anchor_rate"]) < 1e-4
        assert abs(connected_rate - coverage["gold_docs_connected_rate"]) < 1e-4


# --------------------------------------------------------------------------- #
# 3d. Phase-7d coverage-aware router
# --------------------------------------------------------------------------- #


def test_phase7d_router_headline_matches_source_json():
    """Locks the published Phase-7d numbers: routing to title-link GraphRAG when
    the graph anchors the question (356/500) and to flat BM25 otherwise (144/500)
    beats flat on accuracy (+7.8pp, CI excludes 0) and citation precision
    (+21.1pp) while citing on all 500 — recall still trails flat (-5.6pp),
    which is the honest residual gap."""
    r = _load_json("phase7d_coverage_router.json")
    assert r["meta"]["n_questions"] == 500
    assert r["routing"]["n_routed_title_link"] == 356
    assert r["routing"]["n_routed_flat"] == 144

    agg = r["aggregates"]["router_title_link_flat"]
    assert agg["answer_accuracy"] == 0.662
    assert agg["retrieval_recall"] == 0.808
    assert agg["citation_precision"] == 0.4322
    assert agg["unsupported_claim_rate"] == 0.0
    assert agg["n_questions_cited"] == 500  # flat covers every fallback question

    versus_flat = r["paired_deltas"]["router_title_link_flat_minus_flat_bm25"]
    assert versus_flat["substring_accuracy"]["ci95_low"] > 0, (
        "the router's accuracy win over flat must exclude 0; if a rerun changes "
        "this, update docs deliberately"
    )
    assert versus_flat["citation_precision"]["ci95_low"] > 0
    assert versus_flat["retrieval_recall"]["ci95_high"] < 0, "recall still trails flat"

    # Baseline aggregates are the committed ablation values, copied verbatim.
    src = _load_json("phase7_hotpotqa_extractor_ablation.json")
    assert r["aggregates"]["flat_bm25"] == src["aggregates"]["flat_bm25"]
    assert r["aggregates"]["graphrag_title_link"] == src["aggregates"]["graphrag_title_link"]


def test_phase7d_router_rows_are_verbatim_and_reproduce_aggregates():
    """Anti-fabrication guard: every router row must equal the routed-to branch's
    committed row in the source ablation artifact (composition is exact), the
    routing signal must be the leakage-free anchor diagnostic, and the router
    aggregates must recompute from the composed rows."""
    r = _load_json("phase7d_coverage_router.json")
    src = _load_json("phase7_hotpotqa_extractor_ablation.json")
    src_rows = {row["hotpot_id"]: row for row in src["per_question"]}
    rows = r["per_question"]
    assert [q["hotpot_id"] for q in rows] == src["meta"]["sample_hotpot_ids"]

    outcome_fields = (
        "answer_correct", "retrieval_recall", "citation_precision",
        "unsupported_claim_rate", "n_claims", "cited_doc_ids", "latency_ms",
    )
    for row in rows:
        src_row = src_rows[row["hotpot_id"]]
        anchor = src_row["graph_diagnostics"]["title_link"]["question_anchor_found"]
        expected = "graphrag_title_link" if anchor else "flat_bm25"
        assert row["routed_to"] == expected
        for field in outcome_fields:
            assert row[field] == src_row[expected][field]

    acc = sum(1 for q in rows if q["answer_correct"]) / len(rows)
    recall = sum(q["retrieval_recall"] for q in rows) / len(rows)
    cited = [q["citation_precision"] for q in rows if q["citation_precision"] is not None]
    agg = r["aggregates"]["router_title_link_flat"]
    assert abs(acc - agg["answer_accuracy"]) < 1e-3
    assert abs(recall - agg["retrieval_recall"]) < 1e-3
    assert abs(sum(cited) / len(cited) - agg["citation_precision"]) < 1e-3
    assert len(cited) == agg["n_questions_cited"]


# --------------------------------------------------------------------------- #
# 4. README test-count badge matches what pytest actually collects
# --------------------------------------------------------------------------- #


def test_readme_test_badge_matches_collected_count():
    """The README "tests-N passing" badge must equal the number of test cases
    pytest collects (fast + slow). Catches the '23 vs 31' stale-count drift the
    audit flagged. Uses --collect-only so it never executes the suite recursively."""
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"tests-(\d+)%20passing", readme)
    assert m, "could not find the 'tests-N passing' badge in README.md"
    badge_count = int(m.group(1))

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
    )
    # pytest -q --collect-only prints a trailing summary line like
    # "38 tests collected in 0.12s" (slow tests are collected, just deselected
    # at run time, so this counts the full suite the badge advertises).
    m2 = re.search(r"(\d+)\s+tests?\s+collected", proc.stdout)
    assert m2, f"could not parse collected count from pytest output:\n{proc.stdout[-500:]}"
    collected = int(m2.group(1))

    assert badge_count == collected, (
        f"README badge says {badge_count} tests but pytest collects {collected}. "
        f"Update the badge in README.md (and any other test-count references)."
    )
