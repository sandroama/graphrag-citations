"""Answer generator with citation tags.

Phase 1: a deterministic mock generator that *truthfully* synthesizes an answer
from retrieved triples — useful for offline development and CI. Phase 2 wires
in real LLM backends.

The output schema is the contract for the verification module:

    Answer(
        text="The answer is X. Y depends on Z.",
        claims=[
            Claim(text="Y depends on Z.", evidence_doc_ids=["AAPL_10K_2024"])
        ]
    )

Each claim names the doc(s) that supposedly support it. The verifier then NLI-
checks each claim against those docs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from graphrag.retrieval.graphrag import GraphHit


@dataclass
class Claim:
    text: str
    evidence_doc_ids: list[str] = field(default_factory=list)


@dataclass
class Answer:
    text: str
    claims: list[Claim] = field(default_factory=list)


def generate_from_graph_hits(question: str, hits: list[GraphHit]) -> Answer:
    """Deterministic mock answer generator.

    For each retrieved triple, emits one factual claim ("X relation Y.")
    paired with the source doc_id. The aggregate becomes the answer.

    This is *intentionally* truthful — the verifier should find every claim
    supported in CI. Real backends (Phase 2+) will produce more interesting
    failure modes for the verifier to catch.
    """
    if not hits:
        return Answer(text="No relevant evidence found.", claims=[])

    sentences: list[str] = []
    claims: list[Claim] = []
    for h in hits:
        if h.triple.relation in {"described_by", "mentions_title"}:
            # These are open-domain provenance links, not semantic facts. Emit
            # the source evidence rather than inventing a metadata sentence such
            # as "X described by document::X", which is not stated in the doc.
            sentence = h.triple.evidence_span.strip()
        else:
            rel = h.triple.relation.replace("_", " ")
            sentence = f"{h.triple.head} {rel} {h.triple.tail}."
        sentences.append(sentence)
        claims.append(Claim(text=sentence, evidence_doc_ids=[h.triple.doc_id]))

    answer_text = f"In response to: {question.strip()}\n\n" + " ".join(sentences)
    return Answer(text=answer_text, claims=claims)
