"""Deterministic open-domain title-link extraction tests."""

from __future__ import annotations

from graphrag.extraction.entity_extractor import TitleLinkExtractor
from graphrag.generation.answer_generator import generate_from_graph_hits
from graphrag.graph.networkx_store import GraphStore
from graphrag.ingestion.loader import Document
from graphrag.retrieval.graphrag import graph_retrieve
from graphrag.verification.nli_verifier import verify


def _doc(title: str, text: str) -> Document:
    return Document(doc_id=title, text=text, meta={"title": title})


def test_title_link_extractor_adds_anchors_and_explicit_cross_document_link():
    docs = [
        _doc("Alpha Observatory", "Alpha Observatory collaborated with Beta River in 1999."),
        _doc("Beta River", "Beta River is a fictional waterway."),
        _doc("Unrelated Topic", "Nothing here names another context title."),
    ]

    triples = TitleLinkExtractor().extract_many(docs)

    anchors = [triple for triple in triples if triple.relation == "described_by"]
    links = [triple for triple in triples if triple.relation == "mentions_title"]
    assert len(anchors) == len(docs)
    assert [(triple.head, triple.tail, triple.doc_id) for triple in links] == [
        ("Alpha Observatory", "Beta River", "Alpha Observatory")
    ]
    assert "Beta River" in links[0].evidence_span


def test_parenthetical_title_alias_matches_but_short_aliases_are_ignored():
    docs = [
        _doc("Astronomy", "Mercury is the smallest planet. A is not a useful link."),
        _doc("Mercury (planet)", "Mercury is closest to the Sun."),
        _doc("A", "Single-letter title."),
    ]

    links = [
        triple
        for triple in TitleLinkExtractor().extract_many(docs)
        if triple.relation == "mentions_title"
    ]
    assert any(
        triple.head == "Astronomy" and triple.tail == "Mercury (planet)"
        for triple in links
    )
    assert not any(triple.tail == "A" for triple in links)


def test_title_link_extraction_is_deterministic_and_does_not_infer_absent_links():
    docs = [
        _doc("First", "First contains no reference to the other title."),
        _doc("Second", "Second also stands alone."),
    ]
    extractor = TitleLinkExtractor()
    first = extractor.extract_many(docs)
    second = extractor.extract_many(docs)

    assert first == second
    assert all(triple.relation == "described_by" for triple in first)


def test_title_link_generation_emits_verifiable_source_evidence_not_metadata_claims():
    docs = [
        _doc("Alpha Observatory", "Alpha Observatory collaborated with Beta River in 1999."),
        _doc("Beta River", "Beta River is a fictional waterway."),
    ]
    triples = TitleLinkExtractor().extract_many(docs)
    hits = graph_retrieve("What connects Alpha Observatory to Beta River?", GraphStore.from_triples(triples), top_k=8)

    answer = generate_from_graph_hits("What connects them?", hits)
    verified = verify(answer, docs)

    assert "document::" not in answer.text
    assert "collaborated with Beta River" in answer.text
    assert verified.unsupported_rate == 0.0
