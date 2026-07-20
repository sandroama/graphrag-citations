"""Multi-hop QA benchmark harness (Phase 4).

Compares 4 retrieval variants on a hand-labeled multi-hop QA set:
    1. Flat BM25
    2. Dense (sentence-transformers)
    3. Hybrid BM25+dense (RRF)
    4. GraphRAG (entity-anchored)
    +5. GraphRAG + cross-encoder reranker (optional, slow)

The benchmark is a `RetrievalVariant` enum × `BenchmarkExample` cross-product.
Each cell records retrieval recall + answer accuracy + citation precision +
unsupported-claim rate, written to a markdown ablation table.

The hand-labeled benchmark (`SEMICONDUCTOR_BENCHMARK`) is a small, dense set
designed to expose multi-hop reasoning failures of flat retrieval.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from graphrag.evaluation.multi_hop_qa import QAExample, evaluate
from graphrag.extraction.entity_extractor import RegexExtractor
from graphrag.generation.answer_generator import (
    Answer,
    Claim,
    generate_from_graph_hits,
)
from graphrag.graph.networkx_store import GraphStore
from graphrag.ingestion.loader import Document
from graphrag.ingestion.presets import SEMICONDUCTOR_CORPUS
from graphrag.retrieval.flat_dense import FlatRetriever
from graphrag.retrieval.graphrag import graph_retrieve
from graphrag.verification.nli_verifier import VerifiedAnswer, verify


class RetrievalVariant(StrEnum):
    FLAT_BM25 = "flat_bm25"
    DENSE = "dense"
    HYBRID = "hybrid_rrf"
    GRAPHRAG = "graphrag"


# --------------------------------------------------------------------------- #
# Hand-labeled benchmark on the semiconductor preset.
# Each example has gold answers AND gold doc_ids — recall is measurable.
# Multi-hop questions intentionally require traversal across docs.
# --------------------------------------------------------------------------- #


SEMICONDUCTOR_BENCHMARK: tuple[QAExample, ...] = (
    # 1. Single-hop — flat retrieval should win here (RQ-H3 honest reporting)
    QAExample(
        question="Which companies has Intel Corporation acquired?",
        gold_answers=["Mobileye"],
        gold_doc_ids=["intc_news"],
    ),
    QAExample(
        question="What did Apple Inc. acquire?",
        gold_answers=["Beats Electronics"],
        gold_doc_ids=["aapl_10k_2024"],
    ),
    # 2. Single-hop fan-out — multiple docs hold the answer
    QAExample(
        question="Which companies depend on TSMC?",
        gold_answers=["Apple", "NVIDIA", "AMD", "Qualcomm", "Meta"],
        gold_doc_ids=[
            "aapl_10k_2024",
            "nvda_q3_call_2025",
            "amd_10k_2024",
            "qcom_news_2026",
            "meta_news_2026",
        ],
    ),
    QAExample(
        question="Who supplies TSMC?",
        gold_answers=["ASML", "Applied Materials", "Tokyo Electron"],
        gold_doc_ids=["tsmc_supplier_brief", "nvda_q3_call_2025"],
    ),
    # 3. 2-hop — Apple → TSMC → ASML. Flat RAG cannot connect these.
    QAExample(
        question="Through which path does Apple Inc. depend on ASML?",
        gold_answers=["TSMC"],
        gold_doc_ids=["aapl_10k_2024", "tsmc_supplier_brief"],
    ),
    # 4. Cross-doc joins
    QAExample(
        question="Which companies depend on ASML Holding?",
        gold_answers=["Intel", "TSMC", "Samsung"],
        gold_doc_ids=["intc_news", "tsmc_supplier_brief", "samsung_announcement"],
    ),
    QAExample(
        question="Which companies depend on Samsung Electronics or use it as a supplier?",
        gold_answers=["Apple", "Qualcomm"],
        gold_doc_ids=["aapl_10k_2024", "qcom_news_2026", "samsung_announcement"],
    ),
    # 5. Acquirer fan-out
    QAExample(
        question="Which acquirers in this corpus also depend on TSMC?",
        gold_answers=["Apple", "AMD", "NVIDIA"],
        gold_doc_ids=["aapl_10k_2024", "amd_10k_2024", "nvda_q3_call_2025"],
    ),
    # 6. Single-hop acquisition lookups — flat should match easily
    QAExample(
        question="Who acquired Mellanox Technologies?",
        gold_answers=["NVIDIA"],
        gold_doc_ids=["nvda_q3_call_2025"],
    ),
    QAExample(
        question="Who acquired Xilinx?",
        gold_answers=["AMD"],
        gold_doc_ids=["amd_10k_2024"],
    ),
    QAExample(
        question="Who acquired Pensando?",
        gold_answers=["AMD"],
        gold_doc_ids=["amd_10k_2024"],
    ),
    QAExample(
        question="Who acquired Mobileye?",
        gold_answers=["Intel"],
        gold_doc_ids=["intc_news"],
    ),
    QAExample(
        question="Who acquired CTRL-labs?",
        gold_answers=["Meta"],
        gold_doc_ids=["meta_news_2026"],
    ),
    # 7. 2-hop — companies → TSMC → ASML traversal
    QAExample(
        question="Through which path does Meta Platforms depend on ASML Holding?",
        gold_answers=["TSMC"],
        gold_doc_ids=["meta_news_2026", "tsmc_supplier_brief"],
    ),
    QAExample(
        question="Through which path does AMD depend on ASML Holding?",
        gold_answers=["TSMC"],
        gold_doc_ids=["amd_10k_2024", "tsmc_supplier_brief"],
    ),
    QAExample(
        question="Through which path does Qualcomm depend on ASML Holding?",
        gold_answers=["TSMC"],
        gold_doc_ids=["qcom_news_2026", "tsmc_supplier_brief"],
    ),
    # 8. 2-hop — Samsung supplier traversal
    QAExample(
        question="Through which supplier does Apple receive OLED displays?",
        gold_answers=["Samsung"],
        gold_doc_ids=["aapl_10k_2024", "samsung_announcement"],
    ),
    # 9. Cross-doc supply-chain joins
    QAExample(
        question="Which suppliers serve both TSMC and Samsung Electronics?",
        gold_answers=["ASML", "Applied Materials"],
        gold_doc_ids=["tsmc_supplier_brief", "samsung_announcement", "qcom_news_2026"],
    ),
    QAExample(
        question="What does NVIDIA Corp. depend on for memory?",
        gold_answers=["SK hynix"],
        gold_doc_ids=["nvda_q3_call_2025"],
    ),
    # 10. Designed negative — no entity in corpus matches
    QAExample(
        question="Who acquired GlobalFoundries?",
        gold_answers=["unknown", "no", "none"],  # graceful "I don't know" should hit
        gold_doc_ids=[],
    ),
)


# --------------------------------------------------------------------------- #
# Variant runners — each implements (question → list[Hit-like-or-Answer])
# --------------------------------------------------------------------------- #


def _flat_answer(question: str, retriever: FlatRetriever, top_k: int) -> Answer:
    hits = retriever.search(question, top_k=top_k)
    # The flat answer just emits the snippet of each cited doc as a "claim"
    return Answer(
        text=" ".join(h.text[:160] for h in hits),
        claims=[Claim(text=h.text[:200], evidence_doc_ids=[h.doc_id]) for h in hits],
    )


def _dense_answer(question: str, dense, top_k: int) -> Answer:
    hits = dense.search(question, top_k=top_k)
    return Answer(
        text=" ".join(h.text[:160] for h in hits),
        claims=[Claim(text=h.text[:200], evidence_doc_ids=[h.doc_id]) for h in hits],
    )


def _hybrid_answer(question: str, hybrid, top_k: int) -> Answer:
    hits = hybrid.search(question, top_k=top_k)
    return Answer(
        text=" ".join(h.text[:160] for h in hits),
        claims=[Claim(text=h.text[:200], evidence_doc_ids=[h.doc_id]) for h in hits],
    )


def _graphrag_answer(question: str, store: GraphStore, top_k: int, depth: int = 1) -> Answer:
    hits = graph_retrieve(question, store, top_k=top_k, depth=depth)
    return generate_from_graph_hits(question, hits)


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #


@dataclass
class VariantResult:
    variant: str
    n_examples: int
    answer_accuracy: float
    retrieval_recall: float
    citation_precision: float
    unsupported_claim_rate: float
    latency_avg_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "n_examples": self.n_examples,
            "answer_accuracy": round(self.answer_accuracy, 4),
            "retrieval_recall": round(self.retrieval_recall, 4),
            "citation_precision": round(self.citation_precision, 4),
            "unsupported_claim_rate": round(self.unsupported_claim_rate, 4),
            "latency_avg_ms": round(self.latency_avg_ms, 2),
        }


def _verify_predictions(predictions: list[Answer], docs: list[Document]) -> list[VerifiedAnswer]:
    return [verify(p, docs) for p in predictions]


def run_benchmark(
    *,
    variants: tuple[RetrievalVariant, ...] | None = None,
    examples: tuple[QAExample, ...] = SEMICONDUCTOR_BENCHMARK,
    docs: tuple[Document, ...] = SEMICONDUCTOR_CORPUS,
    top_k: int = 8,
    include_dense: bool = True,
) -> list[VariantResult]:
    """Run all variants over the benchmark; return per-variant metrics."""
    docs_list = list(docs)
    examples_list = list(examples)
    extractor = RegexExtractor()
    store = GraphStore.from_triples(extractor.extract_many(docs_list))
    flat = FlatRetriever.from_docs(docs_list)

    dense = None
    hybrid = None
    if include_dense:
        try:
            from graphrag.retrieval.dense import DenseRetriever
            from graphrag.retrieval.hybrid import HybridRetriever

            dense = DenseRetriever.from_docs(docs_list)
            hybrid = HybridRetriever(docs_list, dense=dense)
        except Exception:
            include_dense = False  # gracefully fall back

    runners: dict[RetrievalVariant, Any] = {
        RetrievalVariant.FLAT_BM25: lambda q: _flat_answer(q, flat, top_k),
        RetrievalVariant.GRAPHRAG: lambda q: _graphrag_answer(q, store, top_k),
    }
    if include_dense:
        runners[RetrievalVariant.DENSE] = lambda q: _dense_answer(q, dense, top_k)
        runners[RetrievalVariant.HYBRID] = lambda q: _hybrid_answer(q, hybrid, top_k)

    chosen = list(runners.keys()) if variants is None else list(variants)
    out: list[VariantResult] = []
    for v in chosen:
        runner = runners.get(v)
        if runner is None:
            continue
        predictions: list[Answer] = []
        timings_ms: list[float] = []
        for ex in examples_list:
            t0 = time.perf_counter()
            ans = runner(ex.question)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
            predictions.append(ans)

        verified = _verify_predictions(predictions, docs_list)
        m = evaluate(examples_list, verified)
        out.append(
            VariantResult(
                variant=v.value,
                n_examples=m.n_examples,
                answer_accuracy=m.answer_accuracy,
                retrieval_recall=m.retrieval_recall,
                citation_precision=m.citation_precision,
                unsupported_claim_rate=m.unsupported_claim_rate,
                latency_avg_ms=sum(timings_ms) / max(1, len(timings_ms)),
            )
        )
    return out


def run_hotpotqa(
    path: Path | str,
    *,
    limit: int | None = None,
    variants: tuple[RetrievalVariant, ...] = (
        RetrievalVariant.FLAT_BM25,
        RetrievalVariant.GRAPHRAG,
    ),
    top_k: int = 8,
) -> list[VariantResult]:
    """Run the benchmark on the HotpotQA dev set instead of the preset corpus.

    Each HotpotQA item is its own ~10-paragraph corpus with its own gold
    paragraphs, so we build a fresh graph + flat index per item and pool the
    per-question signals across all items into one ``VariantResult`` per variant.
    This reuses the existing retrievers / generator / verifier unchanged — the
    only new code is the data adapter in ``graphrag.data.hotpotqa_loader``.

    Defaults to the CPU-cheap ``flat_bm25`` + ``graphrag`` variants (no
    sentence-transformers download); pass ``variants`` to add dense/hybrid.

    Nothing is downloaded — ``path`` must already exist (see
    ``graphrag.data.hotpotqa_loader`` for the one-time ``curl`` command).
    """
    # Imported lazily so the module still imports on a box without the dataset
    # and without the (optional) data subpackage being touched at import time.
    from graphrag.data.hotpotqa_loader import load_hotpotqa_dev

    items = load_hotpotqa_dev(path, limit=limit)
    if not items:
        raise ValueError(f"No HotpotQA items loaded from {path!r}")

    extractor = RegexExtractor()

    # Accumulate predictions + examples across all items, then evaluate once so
    # the aggregate metric definitions match the preset path exactly.
    per_variant_examples: dict[RetrievalVariant, list[QAExample]] = {v: [] for v in variants}
    per_variant_preds: dict[RetrievalVariant, list[VerifiedAnswer]] = {v: [] for v in variants}
    per_variant_timings: dict[RetrievalVariant, list[float]] = {v: [] for v in variants}

    for item in items:
        docs_list = item.documents
        store = GraphStore.from_triples(extractor.extract_many(docs_list))
        flat = FlatRetriever.from_docs(docs_list)
        # Bind flat/store as default args so each item's closure captures *this*
        # iteration's objects (avoids the late-binding loop-variable footgun).
        runners: dict[RetrievalVariant, Any] = {
            RetrievalVariant.FLAT_BM25: lambda q, _f=flat: _flat_answer(q, _f, top_k),
            RetrievalVariant.GRAPHRAG: lambda q, _s=store: _graphrag_answer(q, _s, top_k),
        }
        for v in variants:
            runner = runners.get(v)
            if runner is None:
                continue  # dense/hybrid not wired into the per-item HotpotQA path yet
            t0 = time.perf_counter()
            ans = runner(item.qa.question)
            per_variant_timings[v].append((time.perf_counter() - t0) * 1000.0)
            per_variant_preds[v].append(verify(ans, docs_list))
            per_variant_examples[v].append(item.qa)

    out: list[VariantResult] = []
    for v in variants:
        examples_v = per_variant_examples[v]
        if not examples_v:
            continue
        m = evaluate(examples_v, per_variant_preds[v])
        timings = per_variant_timings[v]
        out.append(
            VariantResult(
                variant=v.value,
                n_examples=m.n_examples,
                answer_accuracy=m.answer_accuracy,
                retrieval_recall=m.retrieval_recall,
                citation_precision=m.citation_precision,
                unsupported_claim_rate=m.unsupported_claim_rate,
                latency_avg_ms=sum(timings) / max(1, len(timings)),
            )
        )
    return out


def write_report(results: list[VariantResult], path: Path | str) -> Path:
    """Markdown ablation table. Also writes a sibling machine-readable JSON."""
    import json
    from dataclasses import asdict

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "| Variant | N | Acc | Recall | Cite-prec | Unsup-rate | Latency (ms) |\n"
        "|---|---|---|---|---|---|---|"
    )
    rows = [
        f"| **{r.variant}** | {r.n_examples} | {r.answer_accuracy:.2f} | "
        f"{r.retrieval_recall:.2f} | {r.citation_precision:.2f} | "
        f"{r.unsupported_claim_rate:.2f} | {r.latency_avg_ms:.1f} |"
        for r in results
    ]
    out.write_text(
        "# Retrieval-variant ablation (Phase 4 — RQ-H1)\n\n"
        + header
        + "\n"
        + "\n".join(rows)
        + "\n"
    )

    json_out = out.with_suffix(".json")
    json_out.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    return out


def main() -> int:
    """CLI: ``python -m graphrag.evaluation.multi_hop_benchmark``.

    Defaults to the 8-doc ``SEMICONDUCTOR_CORPUS`` preset (the canonical
    Phase-4 results JSON). Pass ``--hotpotqa PATH`` to run the same harness on a
    downloaded HotpotQA dev file instead (the n=20 unblock).
    """
    import argparse

    from loguru import logger

    parser = argparse.ArgumentParser(description="Phase-4 multi-hop ablation.")
    parser.add_argument(
        "--hotpotqa",
        metavar="PATH",
        default=None,
        help="path to a downloaded HotpotQA dev JSON (e.g. "
        "data/hotpotqa/hotpot_dev_distractor_v1.json); nothing is downloaded.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap the number of HotpotQA items (default: all).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output markdown path (default: phase4_multi_hop.md, or "
        "phase4_hotpotqa.md when --hotpotqa is set).",
    )
    args = parser.parse_args()

    if args.hotpotqa:
        results = run_hotpotqa(args.hotpotqa, limit=args.limit)
        out_path = args.out or "docs/results/phase4_hotpotqa.md"
    else:
        results = run_benchmark()
        out_path = args.out or "docs/results/phase4_multi_hop.md"

    out = write_report(results, out_path)
    logger.info(f"wrote {out}")
    for r in results:
        logger.info(
            f"  {r.variant:<12} n={r.n_examples}  acc={r.answer_accuracy:.2f}  "
            f"recall={r.retrieval_recall:.2f}  "
            f"cite-prec={r.citation_precision:.2f}  "
            f"unsup={r.unsupported_claim_rate:.2f}  "
            f"latency={r.latency_avg_ms:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
