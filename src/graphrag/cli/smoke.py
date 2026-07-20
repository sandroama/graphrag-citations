"""Installed end-to-end smoke command.

This module is the target of the ``graphrag-smoke`` package entry point.  It
intentionally lives inside ``src/graphrag`` so an editable or wheel install does
not depend on the repository-only ``scripts/`` directory.
"""

from __future__ import annotations

from loguru import logger

from graphrag.evaluation.multi_hop_qa import QAExample, evaluate, summary_table
from graphrag.extraction.entity_extractor import RegexExtractor
from graphrag.generation.answer_generator import generate_from_graph_hits
from graphrag.graph.networkx_store import GraphStore
from graphrag.ingestion.presets import SAMPLE_QUESTIONS, SEMICONDUCTOR_CORPUS
from graphrag.retrieval.graphrag import graph_retrieve
from graphrag.verification.nli_verifier import verify

GOLD_QA = [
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
        gold_doc_ids=["nvda_q3_call_2025", "tsmc_supplier_brief"],
    ),
    QAExample(
        question="Which companies has Intel Corporation acquired?",
        gold_answers=["Mobileye"],
        gold_doc_ids=["intc_news"],
    ),
    QAExample(
        question="Which companies depend on ASML Holding?",
        gold_answers=["Intel"],
        gold_doc_ids=["intc_news"],
    ),
]


def main() -> int:
    docs = list(SEMICONDUCTOR_CORPUS)
    logger.info("graphrag-citations smoke — preset semiconductor corpus")

    triples = RegexExtractor().extract_many(docs)
    store = GraphStore.from_triples(triples)
    logger.info(
        f"extracted {len(triples)} triples; graph has {len(store.nodes)} entities"
    )

    predictions = []
    for example in GOLD_QA:
        hits = graph_retrieve(example.question, store, top_k=10)
        predictions.append(
            verify(generate_from_graph_hits(example.question, hits), docs)
        )

    metrics = evaluate(GOLD_QA, predictions)
    logger.info("metrics:\n" + summary_table(metrics))

    for question in SAMPLE_QUESTIONS[:3]:
        graph_retrieve(question, store, top_k=6)

    if metrics.n_examples != len(GOLD_QA) or metrics.retrieval_recall < 0.4:
        logger.error("Smoke FAILED: example count or retrieval-recall floor regressed.")
        return 1
    logger.info("✅ Smoke OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
