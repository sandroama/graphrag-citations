"""External-benchmark loaders that map third-party QA datasets into the
harness-internal ``Document`` / ``QAExample`` format.

Currently ships the HotpotQA dev-set loader (``hotpotqa_loader``), the planned
unblock for the n=20 ``SEMICONDUCTOR_BENCHMARK`` corpus. See
``docs/EVALUATION_REPORT.md`` -> "Limitations & statistical power".
"""

from __future__ import annotations

from graphrag.data.hotpotqa_loader import (
    HotpotExample,
    load_hotpotqa,
    load_hotpotqa_dev,
)

__all__ = [
    "HotpotExample",
    "load_hotpotqa",
    "load_hotpotqa_dev",
]
