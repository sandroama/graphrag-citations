"""Repository wrapper for the installed ``graphrag-smoke`` command.

Two scenarios run back-to-back:

  1. The 8-document **semiconductor preset** corpus, evaluated against a
     small hand-labeled QA set (retrieval-recall + citation-precision).
  2. A 1-question end-to-end *honest-failure* trial — a single-hop question
     where flat retrieval is enough but graph traversal adds noise. We log
     this so the unsupported-rate stays informative even on the small set.

Runs offline with no network. Exit 0 on success.

Usage:
    make smoke
"""

from __future__ import annotations

from graphrag.cli.smoke import main

if __name__ == "__main__":
    raise SystemExit(main())
