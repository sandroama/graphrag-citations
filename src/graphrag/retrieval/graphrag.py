"""GraphRAG retrieval.

Phase 1: entity-anchored neighborhood retrieval. Given a question, identify
candidate entities mentioned in it, expand a 1-hop neighborhood in the graph,
return all edges in that neighborhood as evidence chunks.

This is the *minimum useful* GraphRAG. Phase 2 adds:
    - community detection + community summaries
    - hierarchical retrieval (community → entity → edge)
    - reranking
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from graphrag.extraction.entity_extractor import Triple
from graphrag.graph.networkx_store import GraphStore


@dataclass
class GraphHit:
    triple: Triple
    score: float
    matched_entity: str  # which question-entity led to this hit


def _candidate_entities(question: str, known: list[str]) -> list[str]:
    """Pick known graph entities that appear in the question (case-insensitive).

    Naive but works on small Phase-1 graphs. Phase 2 swaps in fuzzy + alias
    matching from the LLM-built graph.
    """
    q = question.lower()
    out: list[str] = []
    for ent in known:
        # match whole-word, case-insensitive
        pattern = r"\b" + re.escape(ent.lower()) + r"\b"
        if re.search(pattern, q):
            out.append(ent)
    return out


def graph_retrieve(
    question: str,
    store: GraphStore,
    *,
    top_k: int = 5,
    depth: int = 1,
) -> list[GraphHit]:
    """Entity-anchored retrieval.

    Args:
        question: natural-language question
        store: GraphStore
        top_k: cap on returned hits
        depth: graph hop depth around each matched entity

    Returns:
        Up to top_k GraphHit objects with provenance.
    """
    matched = _candidate_entities(question, store.nodes)
    hits: list[GraphHit] = []
    seen: set[tuple[str, str, str, str]] = set()

    for ent in matched:
        # collect edges within `depth` hops. neighbors() returns a set; sort it
        # so tie-breaking among equal-score hits is deterministic across runs
        # (string-hash randomization otherwise reorders dense graphs).
        for n in sorted(store.neighbors(ent, depth=depth)):
            for t in store.edges_for(n):
                key = (t.head, t.relation, t.tail, t.doc_id)
                if key in seen:
                    continue
                seen.add(key)
                # Score: edges directly involving a matched entity rank highest
                score = 1.0 if (t.head == ent or t.tail == ent) else 0.5
                hits.append(GraphHit(triple=t, score=score, matched_entity=ent))

    hits.sort(key=lambda h: -h.score)
    return hits[:top_k]
