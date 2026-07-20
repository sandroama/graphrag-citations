"""NetworkX-backed knowledge graph.

Phase 1: in-memory graph with JSON persistence. Phase 5 may swap in Neo4j;
the GraphStore interface stays the same.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import networkx as nx

from graphrag.extraction.entity_extractor import Triple


class GraphStore:
    """Thin wrapper around `networkx.MultiDiGraph` that knows about Triples."""

    def __init__(self) -> None:
        self._g = nx.MultiDiGraph()

    @classmethod
    def from_triples(cls, triples: Iterable[Triple]) -> GraphStore:
        g = cls()
        g.add_triples(triples)
        return g

    def add_triples(self, triples: Iterable[Triple]) -> None:
        for t in triples:
            self._g.add_node(t.head)
            self._g.add_node(t.tail)
            self._g.add_edge(
                t.head,
                t.tail,
                relation=t.relation,
                doc_id=t.doc_id,
                evidence_span=t.evidence_span,
            )

    def neighbors(self, entity: str, *, depth: int = 1) -> set[str]:
        """All nodes reachable within `depth` hops in either direction."""
        if entity not in self._g:
            return set()
        out: set[str] = {entity}
        frontier = {entity}
        for _ in range(depth):
            next_frontier: set[str] = set()
            for n in frontier:
                next_frontier.update(self._g.successors(n))
                next_frontier.update(self._g.predecessors(n))
            next_frontier -= out
            out.update(next_frontier)
            frontier = next_frontier
        return out

    def edges_for(self, entity: str) -> list[Triple]:
        if entity not in self._g:
            return []
        edges: list[Triple] = []
        for u, v, data in self._g.edges(entity, data=True):
            edges.append(
                Triple(
                    head=u,
                    relation=data["relation"],
                    tail=v,
                    doc_id=data["doc_id"],
                    evidence_span=data["evidence_span"],
                )
            )
        for u, v, data in self._g.in_edges(entity, data=True):
            edges.append(
                Triple(
                    head=u,
                    relation=data["relation"],
                    tail=v,
                    doc_id=data["doc_id"],
                    evidence_span=data["evidence_span"],
                )
            )
        return edges

    def all_triples(self) -> list[Triple]:
        out: list[Triple] = []
        for u, v, data in self._g.edges(data=True):
            out.append(
                Triple(
                    head=u,
                    relation=data["relation"],
                    tail=v,
                    doc_id=data["doc_id"],
                    evidence_span=data["evidence_span"],
                )
            )
        return out

    def has_entity(self, entity: str) -> bool:
        return entity in self._g

    @property
    def nodes(self) -> list[str]:
        return list(self._g.nodes)

    @property
    def graph(self) -> nx.MultiDiGraph:
        return self._g

    # ----- persistence

    def save(self, path: Path | str) -> None:
        triples = [asdict(t) for t in self.all_triples()]
        Path(path).write_text(json.dumps(triples, indent=2))

    @classmethod
    def load(cls, path: Path | str) -> GraphStore:
        rows = json.loads(Path(path).read_text())
        g = cls()
        g.add_triples(Triple(**r) for r in rows)
        return g
