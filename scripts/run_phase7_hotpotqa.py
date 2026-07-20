"""Phase 7 — controlled extractor ablation on real HotpotQA dev data.

The original Phase-7 result established that the domain-specific corporate
regex graph barely fires on open-domain Wikipedia.  This runner keeps that
negative control and adds a deterministic ``title_link`` extractor designed for
HotpotQA's paragraph-title structure.  Flat BM25, regex GraphRAG, and title-link
GraphRAG see the exact same sampled questions and context paragraphs.

The output contains per-question predictions, graph coverage/connectivity
diagnostics, aggregates, and paired-bootstrap 95% confidence intervals.  No LLM,
API call, or network access occurs during evaluation.

Usage:
    python scripts/run_phase7_hotpotqa.py
    python scripts/run_phase7_hotpotqa.py --n 100 --extractors regex,title_link
    python scripts/run_phase7_hotpotqa.py --extractors title_link
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import networkx as nx

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from compute_cis import PerQuestion, _bootstrap_delta  # noqa: E402

from graphrag.data.hotpotqa_loader import HotpotExample, load_hotpotqa_dev  # noqa: E402
from graphrag.evaluation.multi_hop_benchmark import (  # noqa: E402
    _flat_answer,
    _graphrag_answer,
)
from graphrag.evaluation.multi_hop_qa import evaluate  # noqa: E402
from graphrag.extraction.entity_extractor import (  # noqa: E402
    EntityExtractor,
    RegexExtractor,
    TitleLinkExtractor,
    Triple,
)
from graphrag.graph.networkx_store import GraphStore  # noqa: E402
from graphrag.retrieval.flat_dense import FlatRetriever  # noqa: E402
from graphrag.retrieval.graphrag import _candidate_entities  # noqa: E402
from graphrag.verification.nli_verifier import verify  # noqa: E402

_ROOT = _HERE.parent
_DEFAULT_DATA = _ROOT / "data" / "hotpotqa" / "hotpot_dev_distractor_v1.json"
_DEFAULT_STEM = "phase7_hotpotqa_extractor_ablation"
_EXTRACTORS: dict[str, type[EntityExtractor]] = {
    "regex": RegexExtractor,
    "title_link": TitleLinkExtractor,
}


def parse_extractors(value: str) -> tuple[str, ...]:
    """Parse a comma-separated extractor list while preserving order."""
    names = tuple(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    unknown = [name for name in names if name not in _EXTRACTORS]
    if not names or unknown:
        choices = ", ".join(_EXTRACTORS)
        detail = "empty selection" if not names else f"unknown: {', '.join(unknown)}"
        raise argparse.ArgumentTypeError(f"{detail}; choose from {choices}")
    return names


def _graph_diagnostics(
    item: HotpotExample,
    triples: list[Triple],
    store: GraphStore,
) -> dict[str, int | float | bool]:
    """Quantify whether an extracted graph can support the question at all."""
    graph = store.graph.to_undirected()
    n_nodes = graph.number_of_nodes()
    components = list(nx.connected_components(graph)) if n_nodes else []
    largest_component = max((len(c) for c in components), default=0)
    doc_ids = {doc.doc_id for doc in item.documents}
    gold = set(item.qa.gold_doc_ids)
    graph_nodes = set(store.nodes)
    question_anchors = _candidate_entities(item.qa.question, store.nodes)
    provenance_docs = {triple.doc_id for triple in triples}
    gold_nodes = gold & graph_nodes
    title_links = [triple for triple in triples if triple.relation == "mentions_title"]

    gold_connected = False
    if gold and gold.issubset(graph_nodes):
        component = nx.node_connected_component(graph, next(iter(gold)))
        gold_connected = gold.issubset(component)

    return {
        "n_triples": len(triples),
        "n_nodes": n_nodes,
        "n_connected_components": len(components),
        "largest_component_ratio": round(largest_component / n_nodes, 4) if n_nodes else 0.0,
        "document_provenance_coverage": round(len(provenance_docs & doc_ids) / len(doc_ids), 4),
        "gold_title_node_coverage": round(len(gold_nodes) / len(gold), 4) if gold else 0.0,
        "question_anchor_count": len(question_anchors),
        "question_anchor_found": bool(question_anchors),
        "inter_document_title_links": len(title_links),
        "gold_docs_connected": gold_connected,
    }


def _score_answer(answer, item: HotpotExample, latency_ms: float) -> tuple[dict, object]:
    prediction = verify(answer, item.documents)
    text_l = prediction.answer.text.lower()
    answer_correct = any(g.lower() in text_l for g in item.qa.gold_answers)
    cited = sorted(
        {doc_id for claim in prediction.claims for doc_id in claim.claim.evidence_doc_ids}
    )
    gold = set(item.qa.gold_doc_ids)
    recall = len(set(cited) & gold) / len(gold) if gold else 0.0
    citation_precision = len(set(cited) & gold) / len(cited) if cited else None
    return (
        {
            "answer_correct": answer_correct,
            "retrieval_recall": round(recall, 4),
            "citation_precision": (
                None if citation_precision is None else round(citation_precision, 4)
            ),
            "unsupported_claim_rate": round(prediction.unsupported_rate, 4),
            "n_claims": len(prediction.claims),
            "cited_doc_ids": cited,
            "latency_ms": round(latency_ms, 2),
        },
        prediction,
    )


def _run_item(
    item: HotpotExample,
    top_k: int,
    extractor_names: Sequence[str],
) -> tuple[dict[str, dict], dict[str, object]]:
    """Run the flat control and selected GraphRAG extractors on one item."""
    outputs: dict[str, dict] = {}
    verified: dict[str, object] = {}

    flat = FlatRetriever.from_docs(item.documents)
    t0 = time.perf_counter()
    flat_answer = _flat_answer(item.qa.question, flat, top_k)
    outputs["flat_bm25"], verified["flat_bm25"] = _score_answer(
        flat_answer, item, (time.perf_counter() - t0) * 1000.0
    )

    graph_diagnostics: dict[str, dict] = {}
    for extractor_name in extractor_names:
        extractor = _EXTRACTORS[extractor_name]()
        triples = extractor.extract_many(item.documents)
        store = GraphStore.from_triples(triples)
        variant = f"graphrag_{extractor_name}"
        t0 = time.perf_counter()
        answer = _graphrag_answer(item.qa.question, store, top_k)
        outputs[variant], verified[variant] = _score_answer(
            answer, item, (time.perf_counter() - t0) * 1000.0
        )
        graph_diagnostics[extractor_name] = _graph_diagnostics(item, triples, store)

    return outputs, {"verified": verified, "graph_diagnostics": graph_diagnostics}


def _mean(rows: list[dict], extractor: str, field: str) -> float:
    return sum(float(row["graph_diagnostics"][extractor][field]) for row in rows) / len(rows)


def _aggregate_graph_diagnostics(rows: list[dict], extractor: str) -> dict:
    return {
        "mean_triples": round(_mean(rows, extractor, "n_triples"), 4),
        "mean_nodes": round(_mean(rows, extractor, "n_nodes"), 4),
        "graph_nonempty_rate": round(
            sum(row["graph_diagnostics"][extractor]["n_triples"] > 0 for row in rows)
            / len(rows),
            4,
        ),
        "question_anchor_rate": round(
            _mean(rows, extractor, "question_anchor_found"), 4
        ),
        "mean_document_provenance_coverage": round(
            _mean(rows, extractor, "document_provenance_coverage"), 4
        ),
        "mean_gold_title_node_coverage": round(
            _mean(rows, extractor, "gold_title_node_coverage"), 4
        ),
        "mean_largest_component_ratio": round(
            _mean(rows, extractor, "largest_component_ratio"), 4
        ),
        "gold_docs_connected_rate": round(
            _mean(rows, extractor, "gold_docs_connected"), 4
        ),
        "mean_inter_document_title_links": round(
            _mean(rows, extractor, "inter_document_title_links"), 4
        ),
    }


def _per_question(rows: list[dict], variant: str, metric: str) -> PerQuestion:
    if metric == "citation_precision":
        return PerQuestion(
            answer_correct=[0.0] * len(rows),
            citation_precision=[row[variant][metric] for row in rows],
        )
    field = "answer_correct" if metric == "substring_accuracy" else "retrieval_recall"
    return PerQuestion(
        answer_correct=[float(row[variant][field]) for row in rows],
        citation_precision=[None] * len(rows),
    )


def _paired_delta(
    rows: list[dict],
    left: str,
    right: str,
    metric: str,
    n_boot: int,
    rng: random.Random,
) -> dict:
    """Return paired ``right - left`` uncertainty for one metric."""
    left_pq = _per_question(rows, left, metric)
    right_pq = _per_question(rows, right, metric)
    bootstrap_metric = "citation_precision" if metric == "citation_precision" else "accuracy"
    if metric == "citation_precision":
        left_n = sum(value is not None for value in left_pq.citation_precision)
        right_n = sum(value is not None for value in right_pq.citation_precision)
        if min(left_n, right_n) < 5:
            return {
                "point_estimate": None,
                "ci95_low": None,
                "ci95_high": None,
                "undefined_because": (
                    f"citation precision has fewer than 5 cited questions in a variant "
                    f"({left}={left_n}, {right}={right_n})"
                ),
            }
    return _bootstrap_delta(
        left_pq, right_pq, bootstrap_metric, n_boot, rng
    ).as_dict()


def run(
    data_path: Path,
    n: int,
    seed: int,
    top_k: int,
    n_boot: int,
    extractor_names: tuple[str, ...] = ("regex", "title_link"),
) -> dict:
    all_items = load_hotpotqa_dev(data_path)
    if n <= 0 or n > len(all_items):
        raise ValueError(f"--n must be in [1, {len(all_items)}], got {n}")

    sample_indices = sorted(random.Random(seed).sample(range(len(all_items)), n))
    items = [all_items[index] for index in sample_indices]
    variants = ("flat_bm25", *(f"graphrag_{name}" for name in extractor_names))
    verified = {variant: [] for variant in variants}
    per_question: list[dict] = []

    for item in items:
        outputs, details = _run_item(item, top_k, extractor_names)
        for variant in variants:
            verified[variant].append(details["verified"][variant])
        per_question.append(
            {
                "hotpot_id": item.hotpot_id,
                "type": item.qa_type,
                "level": item.level,
                "question": item.qa.question,
                "gold_answer": item.qa.gold_answers[0],
                "gold_doc_ids": item.qa.gold_doc_ids,
                **outputs,
                "graph_diagnostics": details["graph_diagnostics"],
            }
        )

    qa_examples = [item.qa for item in items]
    aggregates: dict[str, dict] = {}
    for variant in variants:
        aggregate = evaluate(qa_examples, verified[variant]).as_dict()
        latencies = [row[variant]["latency_ms"] for row in per_question]
        aggregate["latency_avg_ms"] = round(sum(latencies) / len(latencies), 2)
        aggregate["n_questions_cited"] = sum(
            bool(row[variant]["cited_doc_ids"]) for row in per_question
        )
        aggregates[variant] = aggregate

    graph_coverage = {
        name: _aggregate_graph_diagnostics(per_question, name) for name in extractor_names
    }

    comparisons: list[tuple[str, str, str]] = []
    for name in extractor_names:
        variant = f"graphrag_{name}"
        comparisons.append((f"{variant}_minus_flat_bm25", "flat_bm25", variant))
    if "regex" in extractor_names and "title_link" in extractor_names:
        comparisons.append(
            (
                "graphrag_title_link_minus_graphrag_regex",
                "graphrag_regex",
                "graphrag_title_link",
            )
        )

    paired_deltas: dict[str, dict] = {}
    for comparison_index, (label, left, right) in enumerate(comparisons):
        paired_deltas[label] = {
            metric: _paired_delta(
                per_question,
                left,
                right,
                metric,
                n_boot,
                random.Random(seed + 10_000 * comparison_index + metric_index),
            )
            for metric_index, metric in enumerate(
                ("citation_precision", "substring_accuracy", "retrieval_recall")
            )
        }

    return {
        "meta": {
            "dataset": "HotpotQA distractor dev (hotpot_dev_distractor_v1.json)",
            "dataset_license": "CC BY-SA 4.0 (https://hotpotqa.github.io/)",
            "n_questions": n,
            "n_dev_items_total": len(all_items),
            "sample_seed": seed,
            "sample_hotpot_ids": [row["hotpot_id"] for row in per_question],
            "top_k": top_k,
            "extractors": list(extractor_names),
            "n_bootstrap": n_boot,
            "pipeline": (
                "Controlled per-question comparison: flat BM25 and GraphRAG variants see "
                "identical HotpotQA contexts. RegexExtractor is the domain-specific negative "
                "control; TitleLinkExtractor creates document anchors plus only explicit "
                "cross-title mentions. Deterministic generator and heuristic verifier; no LLM."
            ),
            "ci_method": (
                "Paired percentile bootstrap over questions; deltas are right minus left. "
                "Citation precision remains conditioned on questions with at least one citation."
            ),
        },
        "aggregates": aggregates,
        "graph_coverage": graph_coverage,
        "paired_deltas": paired_deltas,
        "per_question": per_question,
    }


def _format_ci(ci: dict) -> str:
    if ci.get("point_estimate") is None:
        return "undefined"
    return (
        f"{ci['point_estimate'] * 100:+.1f}pp "
        f"[{ci['ci95_low'] * 100:+.1f}, {ci['ci95_high'] * 100:+.1f}]"
    )


def write_outputs(result: dict, json_path: Path, md_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    meta = result["meta"]
    result_rows = "\n".join(
        f"| **{variant}** | {values['answer_accuracy']:.3f} | "
        f"{values['retrieval_recall']:.3f} | {values['citation_precision']:.3f} "
        f"({values['n_questions_cited']}/{meta['n_questions']} cited) | "
        f"{values['unsupported_claim_rate']:.3f} | {values['latency_avg_ms']:.2f} |"
        for variant, values in result["aggregates"].items()
    )
    coverage_rows = "\n".join(
        f"| **{name}** | {values['mean_triples']:.2f} | "
        f"{values['question_anchor_rate']:.3f} | "
        f"{values['mean_document_provenance_coverage']:.3f} | "
        f"{values['mean_gold_title_node_coverage']:.3f} | "
        f"{values['gold_docs_connected_rate']:.3f} | "
        f"{values['mean_inter_document_title_links']:.2f} |"
        for name, values in result["graph_coverage"].items()
    )
    delta_rows = "\n".join(
        f"| {comparison} | {_format_ci(metrics['citation_precision'])} | "
        f"{_format_ci(metrics['substring_accuracy'])} | "
        f"{_format_ci(metrics['retrieval_recall'])} |"
        for comparison, metrics in result["paired_deltas"].items()
    )
    title = "Phase 7 — HotpotQA extractor ablation"
    markdown = f"""# {title}

> Controlled, deterministic **n={meta['n_questions']}** run (seed={meta['sample_seed']})
> on HotpotQA distractor dev. Raw predictions, citations, graph diagnostics, and sampled
> ids are in [`{json_path.name}`]({json_path.name}). No LLM or API calls.

## End-to-end results

| Variant | Accuracy | Recall | Citation precision | Unsupported | Latency ms |
|---|---:|---:|---:|---:|---:|
{result_rows}

## Extraction coverage and connectivity

| Extractor | Mean triples | Question anchor rate | Doc provenance coverage | Gold-title node coverage | Gold docs connected | Mean title links |
|---|---:|---:|---:|---:|---:|---:|
{coverage_rows}

`title_link` creates one truthful document anchor per title and cross-document edges only
when one context paragraph explicitly names another paragraph title. Consequently, title-node
coverage is not evidence that the two gold documents are connected; the separate `Gold docs
connected` column measures that stricter condition.

## Paired bootstrap deltas (right minus left)

| Comparison | Citation precision | Substring accuracy | Retrieval recall |
|---|---:|---:|---:|
{delta_rows}

Intervals are paired percentile-bootstrap 95% CIs over the same questions. Citation precision
is conditional on questions where each system emits at least one citation; cited-question counts
are shown in the first table. The deterministic generator emits semantic relation triples for
the regex graph and source evidence spans for title-link provenance edges. Accuracy and recall
remain separate: precise citations on the answered subset do not imply complete evidence retrieval.
"""
    md_path.write_text(markdown, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(_DEFAULT_DATA), help="HotpotQA dev JSON path")
    parser.add_argument("--n", type=int, default=500, help="questions to sample")
    parser.add_argument("--seed", type=int, default=0, help="sample and bootstrap seed")
    parser.add_argument("--top-k", type=int, default=8, help="retrieval top_k")
    parser.add_argument("--n-boot", type=int, default=20_000, help="bootstrap resamples")
    parser.add_argument(
        "--extractors",
        type=parse_extractors,
        default=parse_extractors("regex,title_link"),
        help="comma-separated graph extractors: regex,title_link",
    )
    parser.add_argument(
        "--output-stem",
        default=_DEFAULT_STEM,
        help="result filename stem under docs/results",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    result = run(
        Path(args.data),
        args.n,
        args.seed,
        args.top_k,
        args.n_boot,
        args.extractors,
    )
    json_path = _ROOT / "docs" / "results" / f"{args.output_stem}.json"
    md_path = _ROOT / "docs" / "results" / f"{args.output_stem}.md"
    write_outputs(result, json_path, md_path)

    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    for variant, aggregate in result["aggregates"].items():
        print(
            f"  {variant:<24} acc={aggregate['answer_accuracy']:.3f}  "
            f"recall={aggregate['retrieval_recall']:.3f}  "
            f"cite-prec={aggregate['citation_precision']:.3f} "
            f"({aggregate['n_questions_cited']}/{args.n} cited)"
        )
    print(f"  wall time {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
