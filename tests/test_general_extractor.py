"""Unit tests for the domain-general heuristic extractor (Phase 7b)."""

from __future__ import annotations

from graphrag.extraction.general_extractor import GeneralExtractor
from graphrag.ingestion.loader import Document


def _extract(text: str, doc_id: str = "d1"):
    return GeneralExtractor().extract(Document(doc_id=doc_id, text=text, meta={}))


def test_svo_ish_edge_with_connecting_phrase_label():
    triples = _extract("Scott Derrickson is an American director.")
    assert len(triples) == 1
    t = triples[0]
    assert (t.head, t.relation, t.tail) == ("Scott Derrickson", "is_an", "American")
    assert t.doc_id == "d1"
    assert "Scott Derrickson is an American director." in t.evidence_span


def test_bare_cooccurrence_gets_generic_label():
    triples = _extract("She moved to Los Angeles, California in 1990.")
    assert [(t.head, t.relation, t.tail) for t in triples] == [
        ("Los Angeles", "co_occurs_with", "California")
    ]


def test_sentence_initial_function_words_are_not_entities():
    # "He" / "The" / "However" are capitalized only by position — no nodes,
    # hence no edges from a sentence whose only other capitalized span is one entity.
    assert _extract("He directed the film. However, the critics disagreed.") == []


def test_lowercase_connectors_stay_inside_one_span():
    triples = _extract("The Lord of the Rings was written by J.R.R. Tolkien.")
    assert [(t.head, t.relation, t.tail) for t in triples] == [
        ("The Lord of the Rings", "was_written_by", "J.R.R. Tolkien")
    ]


def test_adjacent_pairs_chain_multi_entity_sentences():
    triples = _extract("Alice Munro met Bob Dylan in New York.")
    assert [(t.head, t.relation, t.tail) for t in triples] == [
        ("Alice Munro", "met", "Bob Dylan"),
        ("Bob Dylan", "in", "New York"),
    ]


def test_possessive_and_trailing_punctuation_stripped():
    triples = _extract("Emily Rose's story inspired Scott Derrickson.")
    (t,) = triples
    assert t.head == "Emily Rose"
    assert t.tail == "Scott Derrickson"  # no trailing "."


def test_edges_do_not_cross_sentence_boundaries():
    triples = _extract("Paris is old. Tokyo is new.")
    assert triples == []  # one entity per sentence -> no pair -> no edge


def test_duplicate_edges_deduplicated_within_doc():
    text = "Apple bought Beats. Apple bought Beats."
    triples = _extract(text)
    assert len(triples) == 1


def test_relation_label_capped_at_six_words():
    text = "Alpha Corp one two three four five six seven eight Beta Corp."
    (t,) = _extract(text)
    assert t.relation == "one_two_three_four_five_six"
