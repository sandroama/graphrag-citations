"""Flat retrieval baseline.

Phase 1 uses BM25 over document chunks (deterministic, no model dependency).
Phase 2 swaps in sentence-transformers + Qdrant; the interface stays the same.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from graphrag.ingestion.loader import Document

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class FlatHit:
    doc_id: str
    text: str
    score: float


class FlatRetriever:
    """BM25 baseline (Phase 1)."""

    def __init__(self, docs: Sequence[Document], bm25: BM25Okapi):
        self._docs = list(docs)
        self._bm25 = bm25

    @classmethod
    def from_docs(cls, docs: Sequence[Document]) -> FlatRetriever:
        if not docs:
            raise ValueError("Cannot build FlatRetriever over empty corpus.")
        return cls(docs, BM25Okapi([_tokenize(d.text) for d in docs]))

    def search(self, query: str, top_k: int = 5) -> list[FlatHit]:
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:top_k]
        return [FlatHit(self._docs[i].doc_id, self._docs[i].text, float(scores[i])) for i in ranked]
