"""End-to-end pipeline tests on a tiny synthetic corpus."""

import pytest

from graphrag.evaluation.multi_hop_qa import QAExample, evaluate
from graphrag.extraction.entity_extractor import RegexExtractor
from graphrag.generation.answer_generator import generate_from_graph_hits
from graphrag.graph.networkx_store import GraphStore
from graphrag.ingestion.loader import Document
from graphrag.retrieval.graphrag import graph_retrieve
from graphrag.verification.nli_verifier import verify

CORPUS = [
    Document(doc_id="d1", text="Apple Inc. depends on TSMC for silicon."),
    Document(doc_id="d2", text="NVIDIA Corp. depends on TSMC for GPUs."),
    Document(doc_id="d3", text="ASML is a supplier to TSMC."),
]


def _build_store():
    triples = RegexExtractor().extract_many(CORPUS)
    return triples, GraphStore.from_triples(triples)


def test_regex_extractor_finds_depends_on():
    triples = RegexExtractor().extract_many(CORPUS)
    rels = {(t.head.lower(), t.relation, t.tail.lower()) for t in triples}
    assert ("apple", "depends_on", "tsmc") in rels or any(
        t.relation == "depends_on" and "apple" in t.head.lower() for t in triples
    )


def test_graph_store_neighbors():
    _, store = _build_store()
    nbrs = store.neighbors("TSMC", depth=1)
    assert "TSMC" in nbrs


def test_graph_retrieve_finds_relevant_edges():
    _, store = _build_store()
    hits = graph_retrieve("Which companies depend on TSMC?", store, top_k=10)
    assert len(hits) >= 1
    assert any("tsmc" in (h.triple.tail.lower(), h.triple.head.lower()) for h in hits)


def test_full_pipeline_passes_smoke():
    _, store = _build_store()
    ex = QAExample(
        question="Which companies depend on TSMC?",
        gold_answers=["Apple", "NVIDIA"],
        gold_doc_ids=["d1", "d2"],
    )
    hits = graph_retrieve(ex.question, store, top_k=5)
    ans = generate_from_graph_hits(ex.question, hits)
    verified = verify(ans, CORPUS)

    metrics = evaluate([ex], [verified])
    assert metrics.n_examples == 1
    # Mock generator emits truthful claims directly from graph; should be high
    assert metrics.unsupported_claim_rate <= 0.5


def test_evaluate_edge_cases_and_citation_conditioning():
    """The metric contracts every headline number rests on: empty input returns
    zeros, length mismatch raises, and citation precision averages ONLY over
    questions that cite >=1 doc (the conditional-denominator definition)."""
    from graphrag.generation.answer_generator import Answer, Claim
    from graphrag.verification.nli_verifier import VerifiedAnswer, VerifiedClaim

    assert evaluate([], []).n_examples == 0
    with pytest.raises(ValueError):
        evaluate([QAExample("q", ["a"], ["d1"])], [])

    def _pred(text: str, cited: list[str]) -> VerifiedAnswer:
        claims = [Claim(text=text, evidence_doc_ids=cited)] if cited else []
        return VerifiedAnswer(
            answer=Answer(text=text, claims=claims),
            claims=[VerifiedClaim(c, supported=True, coverage_ratio=1.0, missing_tokens=[])
                    for c in claims],
        )

    examples = [
        QAExample("q1", ["gold"], ["d1"]),          # cites d1: precision 1.0
        QAExample("q2", ["gold"], ["d1", "d2"]),    # cites nothing: excluded
    ]
    predictions = [_pred("gold found", ["d1"]), _pred("No relevant evidence found.", [])]
    m = evaluate(examples, predictions)
    # Conditional on the 1 cited question, NOT 0.5 over both:
    assert m.citation_precision == 1.0
    assert m.answer_accuracy == 0.5          # substring "gold" only in q1's text
    assert m.retrieval_recall == 0.5         # (1/1 + 0/2) / 2
    assert m.unsupported_claim_rate == 0.0   # zero-claim answers count as 0, not NaN
