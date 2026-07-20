"""Sentence-transformer dense retriever (Phase 2).

In-memory NumPy index over normalized embeddings. Defaults to BGE-small for
fast CPU inference; the Qdrant-backed variant lands in the `[real-models]`
extra. Same `.search(query, top_k)` interface as `FlatRetriever`.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from graphrag.ingestion.loader import Document

DEFAULT_MODEL = os.getenv("GRAPHRAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")


@dataclass
class DenseHit:
    doc_id: str
    text: str
    score: float


class DenseRetriever:
    """sentence-transformer + cosine over an L2-normalized matrix."""

    def __init__(self, docs: Sequence[Document], model_name: str = DEFAULT_MODEL):
        if not docs:
            raise ValueError("DenseRetriever requires a non-empty corpus.")
        self._docs = list(docs)
        self._model_name = model_name
        self._model = None
        self._embeddings: np.ndarray | None = None

    @classmethod
    def from_docs(
        cls, docs: Sequence[Document], model_name: str = DEFAULT_MODEL
    ) -> DenseRetriever:
        r = cls(docs, model_name=model_name)
        r._ensure_index()
        return r

    def _ensure_model(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError("sentence-transformers required for DenseRetriever.") from e
        self._model = SentenceTransformer(self._model_name)

    def _ensure_index(self) -> None:
        if self._embeddings is not None:
            return
        self._ensure_model()
        embs = self._model.encode(
            [d.text for d in self._docs],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        self._embeddings = embs.astype(np.float32, copy=False)

    def search(self, query: str, top_k: int = 5) -> list[DenseHit]:
        if not query.strip():
            return []
        self._ensure_index()
        self._ensure_model()
        q = self._model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )[0].astype(np.float32, copy=False)
        sims = self._embeddings @ q
        k = min(top_k, len(self._docs))
        idxs = np.argpartition(-sims, k - 1)[:k]
        idxs = idxs[np.argsort(-sims[idxs])]
        return [
            DenseHit(self._docs[int(i)].doc_id, self._docs[int(i)].text, float(sims[int(i)]))
            for i in idxs
        ]
