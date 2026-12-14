"""Hybrid (BM25 + dense) retrieval via Reciprocal Rank Fusion (Phase 2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from graphrag.ingestion.loader import Document
from graphrag.retrieval.dense import DenseRetriever
from graphrag.retrieval.flat_dense import FlatRetriever


@dataclass
class HybridHit:
    doc_id: str
    text: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridRetriever:
    """RRF over BM25 + dense. Score-free; ``rrf_k`` is the only knob."""

    def __init__(
        self,
        docs: Sequence[Document],
        *,
        rrf_k: int = 60,
        per_modality_top: int = 30,
        dense: DenseRetriever | None = None,
    ):
        if not docs:
            raise ValueError("HybridRetriever requires a non-empty corpus.")
        self._docs = list(docs)
        self._rrf_k = rrf_k
        self._per_modality_top = per_modality_top
        self._bm25 = FlatRetriever.from_docs(self._docs)
        self._dense = dense or DenseRetriever.from_docs(self._docs)

    @classmethod
    def from_docs(
        cls, docs: Sequence[Document], *, rrf_k: int = 60, per_modality_top: int = 30
    ) -> HybridRetriever:
        return cls(docs, rrf_k=rrf_k, per_modality_top=per_modality_top)

    def search(self, query: str, top_k: int = 5) -> list[HybridHit]:
        if not query.strip():
            return []

        bm25_hits = self._bm25.search(query, top_k=self._per_modality_top)
        dense_hits = self._dense.search(query, top_k=self._per_modality_top)
        bm25_rank = {h.doc_id: i + 1 for i, h in enumerate(bm25_hits)}
        dense_rank = {h.doc_id: i + 1 for i, h in enumerate(dense_hits)}
        candidates = set(bm25_rank) | set(dense_rank)
        by_id = {d.doc_id: d for d in self._docs}

        fused: list[HybridHit] = []
        for cid in candidates:
            score = 0.0
            br = bm25_rank.get(cid)
            dr = dense_rank.get(cid)
            if br is not None:
                score += 1.0 / (self._rrf_k + br)
            if dr is not None:
                score += 1.0 / (self._rrf_k + dr)
            d = by_id[cid]
            fused.append(
                HybridHit(doc_id=d.doc_id, text=d.text, score=score, bm25_rank=br, dense_rank=dr)
            )
        fused.sort(key=lambda h: -h.score)
        return fused[:top_k]


@dataclass
class RerankedHit:
    doc_id: str
    text: str
    score: float
    prior_rank: int


class CrossEncoderReranker:
    """BGE cross-encoder reranker (lazy-loaded). Same `.rerank(query, hits)`."""

    def __init__(self, model: str = "BAAI/bge-reranker-base"):
        self._model_name = model
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover
            raise ImportError("sentence-transformers required for the reranker.") from e
        self._model = CrossEncoder(self._model_name)

    def rerank(
        self, query: str, candidates: list, *, top_k: int | None = None
    ) -> list[RerankedHit]:
        if not candidates:
            return []
        self._ensure_loaded()
        pairs = [(query, getattr(c, "text", "")) for c in candidates]
        scores = self._model.predict(pairs).tolist()
        ranked = sorted(range(len(candidates)), key=lambda i: -scores[i])
        out = [
            RerankedHit(
                doc_id=getattr(candidates[i], "doc_id", str(i)),
                text=getattr(candidates[i], "text", ""),
                score=float(scores[i]),
                prior_rank=i + 1,
            )
            for i in ranked
        ]
        return out[:top_k] if top_k else out
