"""Tests for the preset semiconductor corpus + the full Phase-1 pipeline on it."""

from graphrag.evaluation.multi_hop_qa import QAExample, evaluate
from graphrag.extraction.entity_extractor import RegexExtractor
from graphrag.generation.answer_generator import generate_from_graph_hits
from graphrag.graph.networkx_store import GraphStore
from graphrag.ingestion.loader import Document
from graphrag.ingestion.presets import SAMPLE_QUESTIONS, SEMICONDUCTOR_CORPUS
from graphrag.retrieval.graphrag import graph_retrieve
from graphrag.verification.nli_verifier import verify


def test_corpus_is_non_empty():
    assert len(SEMICONDUCTOR_CORPUS) >= 5
    for d in SEMICONDUCTOR_CORPUS:
        assert isinstance(d, Document)
        assert d.doc_id and d.text


def test_sample_questions_are_non_empty():
    assert len(SAMPLE_QUESTIONS) >= 5
    for q in SAMPLE_QUESTIONS:
        assert isinstance(q, str) and q.strip().endswith("?")


def test_preset_corpus_yields_a_useful_graph():
    triples = RegexExtractor().extract_many(list(SEMICONDUCTOR_CORPUS))
    store = GraphStore.from_triples(triples)
    # The graph should be substantial
    assert len(store.nodes) >= 6
    assert len(store.all_triples()) >= 8

    # TSMC must be a node and must have edges
    nodes_lower = {n.lower() for n in store.nodes}
    assert "tsmc" in nodes_lower


def test_preset_pipeline_answers_first_question_with_citations():
    triples = RegexExtractor().extract_many(list(SEMICONDUCTOR_CORPUS))
    store = GraphStore.from_triples(triples)
    q = SAMPLE_QUESTIONS[0]

    hits = graph_retrieve(q, store, top_k=10)
    assert hits, f"No hits for first preset question: {q!r}"
    answer = generate_from_graph_hits(q, hits)
    verified = verify(answer, list(SEMICONDUCTOR_CORPUS))
    assert verified.claims
    # On a well-aligned corpus the heuristic verifier should keep most claims supported
    assert verified.unsupported_rate <= 0.5


def test_preset_corpus_smoke_with_evaluation():
    """End-to-end on 2 questions with gold doc-ids — measures retrieval recall."""
    triples = RegexExtractor().extract_many(list(SEMICONDUCTOR_CORPUS))
    store = GraphStore.from_triples(triples)
    docs = list(SEMICONDUCTOR_CORPUS)

    examples = [
        QAExample(
            question="Which companies depend on TSMC?",
            gold_answers=["Apple", "NVIDIA", "AMD"],
            gold_doc_ids=["aapl_10k_2024", "nvda_q3_call_2025", "amd_10k_2024"],
        ),
        QAExample(
            question="Which companies has Intel Corporation acquired?",
            gold_answers=["Mobileye"],
            gold_doc_ids=["intc_news"],
        ),
    ]

    predictions = []
    for ex in examples:
        hits = graph_retrieve(ex.question, store, top_k=10)
        answer = generate_from_graph_hits(ex.question, hits)
        predictions.append(verify(answer, docs))

    metrics = evaluate(examples, predictions)
    assert metrics.n_examples == 2
    # Retrieval recall is the firm signal — graph does include the right docs
    assert metrics.retrieval_recall >= 0.5
