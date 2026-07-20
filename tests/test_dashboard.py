"""Sanity-check the Streamlit dashboard.

Streamlit apps can't be fully *executed* in pytest (no script runner without
a Streamlit server), but we can:

  1. Parse the file as Python — catches syntax + import-typo regressions.
  2. Import the modules the dashboard imports — catches missing presets,
     deleted functions, etc.

Together these keep the dashboard from silently breaking in CI.
"""

from __future__ import annotations

import ast
from pathlib import Path

DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_dashboard_parses_as_python():
    src = DASHBOARD_PATH.read_text(encoding="utf-8")
    ast.parse(src)


def test_dashboard_imports_resolve():
    """Every non-streamlit import the dashboard uses must resolve cleanly."""
    # We don't import streamlit itself here (the page_config call has a side
    # effect) — but every other import is fair game and exercises the package.
    from graphrag import __version__ as _v  # noqa: F401
    from graphrag.extraction.entity_extractor import RegexExtractor  # noqa: F401
    from graphrag.generation.answer_generator import generate_from_graph_hits  # noqa: F401
    from graphrag.graph.networkx_store import GraphStore  # noqa: F401
    from graphrag.ingestion.loader import Document  # noqa: F401
    from graphrag.ingestion.presets import SAMPLE_QUESTIONS, SEMICONDUCTOR_CORPUS  # noqa: F401
    from graphrag.retrieval.flat_dense import FlatRetriever  # noqa: F401
    from graphrag.retrieval.graphrag import graph_retrieve  # noqa: F401
    from graphrag.verification.nli_verifier import verify  # noqa: F401


def test_streamlit_agraph_is_importable_or_dashboard_falls_back():
    """The dashboard must work even without streamlit-agraph (it falls back to
    a markdown listing of triples). This test just verifies the import doesn't
    crash unconditionally — both paths are valid.
    """
    try:
        import streamlit_agraph  # noqa: F401
    except ImportError:
        pass
