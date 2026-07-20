"""Smoke test: package imports cleanly."""


def test_top_level_import():
    import graphrag

    assert graphrag.__version__


def test_subpackages_importable():
    from graphrag import (
        api,
        evaluation,
        extraction,
        generation,
        graph,
        ingestion,
        retrieval,
        verification,
    )

    assert all(
        [api, evaluation, extraction, generation, graph, ingestion, retrieval, verification]
    )
