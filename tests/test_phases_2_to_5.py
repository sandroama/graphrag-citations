"""Tests for Phases 2-5 modules.

Fast, deterministic tests:
- Hybrid retriever falls back if dense isn't available
- LLM extractor with mock backend produces real triples
- Multi-hop benchmark runs end-to-end (skipping dense if too slow)

Slow tests (model downloads) are gated behind the `slow` marker.
"""

from __future__ import annotations

import pytest

from graphrag.evaluation.multi_hop_benchmark import (
    SEMICONDUCTOR_BENCHMARK,
    RetrievalVariant,
    run_benchmark,
)
from graphrag.extraction.llm_backend import MockLLMBackend, get_backend
from graphrag.extraction.llm_extractor import LLMExtractor
from graphrag.ingestion.loader import Document
from graphrag.ingestion.presets import SEMICONDUCTOR_CORPUS

# ----- Phase 3 — LLM extractor (mock backend) ---------------------------- #


def test_llm_extractor_mock_finds_depends_on():
    extractor = LLMExtractor(backend=MockLLMBackend())
    doc = Document(
        doc_id="t",
        text="Apple Inc. depends on TSMC for advanced silicon.",
    )
    triples = extractor.extract(doc)
    assert triples
    assert any(t.relation == "depends_on" for t in triples)


def test_llm_extractor_mock_finds_acquired():
    extractor = LLMExtractor(backend=MockLLMBackend())
    doc = Document(
        doc_id="t",
        text="Apple Inc. acquired Beats Electronics in 2014.",
    )
    triples = extractor.extract(doc)
    assert any(t.relation == "acquired" for t in triples)


def test_llm_extractor_skips_unknown_relations():
    """Even if the backend returned a wrong relation, the extractor filters."""

    class _RogueBackend(MockLLMBackend):
        def complete(self, system: str, user: str, max_tokens: int = 1024):
            from graphrag.extraction.llm_backend import LLMResponse

            return LLMResponse(
                text='{"triples": [{"head": "A", "relation": "owes", "tail": "B"}]}',
                model="rogue",
                backend="mock",
            )

    extractor = LLMExtractor(backend=_RogueBackend())
    triples = extractor.extract(Document(doc_id="t", text="anything"))
    assert triples == []


def test_get_backend_factory_returns_mock():
    assert isinstance(get_backend("mock"), MockLLMBackend)


# ----- Phase 4 — multi-hop benchmark (BM25 + GraphRAG only, fast) -------- #


def test_benchmark_runs_on_flat_and_graphrag_only():
    """Skip dense to keep the test fast (no model download)."""
    results = run_benchmark(
        variants=(RetrievalVariant.FLAT_BM25, RetrievalVariant.GRAPHRAG),
        examples=SEMICONDUCTOR_BENCHMARK,
        docs=SEMICONDUCTOR_CORPUS,
        top_k=8,
        include_dense=False,
    )
    by_variant = {r.variant for r in results}
    assert "flat_bm25" in by_variant
    assert "graphrag" in by_variant
    for r in results:
        assert r.n_examples == len(SEMICONDUCTOR_BENCHMARK)
        # Recall should be measurable on this hand-labeled set
        assert 0.0 <= r.retrieval_recall <= 1.0


def test_benchmark_graphrag_finds_intel_acquisition():
    """RQ-H3 sanity — the single-hop Intel question should hit gold doc."""
    results = run_benchmark(
        variants=(RetrievalVariant.GRAPHRAG,),
        examples=(SEMICONDUCTOR_BENCHMARK[0],),  # Intel acquired Mobileye
        docs=SEMICONDUCTOR_CORPUS,
        top_k=8,
        include_dense=False,
    )
    assert results[0].retrieval_recall >= 0.5


# ----- Phase 5 — DeBERTa verifier (slow, gated) -------------------------- #


@pytest.mark.slow
def test_deberta_verifier_runs_on_one_claim():
    from graphrag.generation.answer_generator import Answer, Claim
    from graphrag.verification.deberta_verifier import DeBERTaVerifier

    answer = Answer(
        text="Apple depends on TSMC.",
        claims=[Claim(text="Apple depends on TSMC.", evidence_doc_ids=["aapl_10k_2024"])],
    )
    docs = list(SEMICONDUCTOR_CORPUS)
    verifier = DeBERTaVerifier(entailment_threshold=0.3)
    verified = verifier.verify(answer, docs)
    assert len(verified.claims) == 1
    assert 0.0 <= verified.claims[0].coverage_ratio <= 1.0
