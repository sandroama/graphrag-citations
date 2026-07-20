"""HotpotQA dev-set loader — the unblock for the n=20 corpus.

The measured Phase-4 numbers live on the 8-doc ``SEMICONDUCTOR_CORPUS`` with a
20-question hand-labeled benchmark. That sample is small on purpose (CPU-only, no
API budget), and the bootstrap CIs in ``scripts/compute_cis.py`` show the
resulting intervals are wide. HotpotQA is the standard multi-hop QA benchmark and
the documented path to a real-power evaluation: the moment the dev file is on
disk, this loader feeds it straight into the existing
``multi_hop_qa.evaluate`` / ``multi_hop_benchmark`` harness with **no** changes to
the retrievers, generator, or verifier.

This module downloads nothing on import or call — it only *reads* a file you have
already fetched. Each HotpotQA item carries its own gold paragraphs, so a single
item maps cleanly onto the harness format:

    HotpotQA item                      ->  harness types
    ----------------------------------     -----------------------------------
    item["question"]                   ->  QAExample.question
    item["answer"]                     ->  QAExample.gold_answers = [answer]
    titles in item["supporting_facts"] ->  QAExample.gold_doc_ids (gold paragraphs)
    every (title, sentences) in
        item["context"]                ->  Document(doc_id=title, text=joined)

Doc IDs are the paragraph *titles*, which are unique within a HotpotQA item and
are exactly what ``supporting_facts`` references — so retrieval recall / citation
precision are computed against the right gold set with no remapping.

DOWNLOAD (run once, ~45 MB dev set; nothing is fetched automatically)
---------------------------------------------------------------------
    mkdir -p data/hotpotqa
    curl -L -o data/hotpotqa/hotpot_dev_distractor_v1.json \\
        http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json

(The fullwiki dev split — ``hotpot_dev_fullwiki_v1.json`` from the same host —
has the identical schema and also loads.) Project page + license (CC BY-SA 4.0):
https://hotpotqa.github.io/ .

USAGE
-----
    from graphrag.data import load_hotpotqa_dev

    examples = load_hotpotqa_dev("data/hotpotqa/hotpot_dev_distractor_v1.json",
                                 limit=200)
    for ex in examples:
        qa_example = ex.qa            # -> graphrag.evaluation.multi_hop_qa.QAExample
        corpus     = ex.documents     # -> list[graphrag.ingestion.loader.Document]

Then run the existing benchmark per item (each HotpotQA item is its own tiny
corpus), or pool the documents for a global index — both paths reuse the harness
unchanged. The eval-harness wiring lives in
``graphrag.evaluation.multi_hop_benchmark.run_hotpotqa`` and is exposed on the
CLI as ``python -m graphrag.evaluation.multi_hop_benchmark --hotpotqa PATH``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graphrag.evaluation.multi_hop_qa import QAExample
from graphrag.ingestion.loader import Document


@dataclass(frozen=True)
class HotpotExample:
    """One HotpotQA item lifted into harness types.

    Attributes:
        qa: the question + gold answer + gold doc-ids (paragraph titles).
        documents: the item's context paragraphs as ``Document`` objects. In the
            distractor setting this is ~10 paragraphs, 2 of which are gold.
    """

    qa: QAExample
    documents: list[Document]
    hotpot_id: str
    qa_type: str | None = None      # "comparison" | "bridge" (HotpotQA "type" field)
    level: str | None = None        # "easy" | "medium" | "hard" (HotpotQA "level")


def _paragraph_to_document(title: str, sentences: list[str]) -> Document:
    """Join a HotpotQA ``[title, [sentences]]`` paragraph into one Document.

    The paragraph title is reused as the ``doc_id`` because ``supporting_facts``
    references paragraphs by title, so gold doc-ids line up exactly.
    """
    text = "".join(s for s in sentences)  # HotpotQA sentences already carry spacing
    return Document(
        doc_id=title,
        text=text.strip(),
        meta={"source": "hotpotqa", "title": title},
    )


def _item_to_example(item: dict[str, Any]) -> HotpotExample:
    """Map a single raw HotpotQA dev item to a ``HotpotExample``.

    Raises:
        KeyError / ValueError: if the item is missing required fields, so a
            malformed file fails loudly rather than silently yielding empties.
    """
    question = str(item["question"]).strip()
    answer = str(item["answer"]).strip()
    if not question or not answer:
        raise ValueError(f"HotpotQA item {item.get('_id')!r} has empty question/answer")

    documents = [
        _paragraph_to_document(title, sentences) for title, sentences in item["context"]
    ]

    # supporting_facts is a list of [paragraph_title, sentence_index]; the gold
    # *document* set is the unique titles (order-preserved).
    gold_titles: list[str] = []
    seen: set[str] = set()
    for title, _sent_idx in item.get("supporting_facts", []):
        if title not in seen:
            seen.add(title)
            gold_titles.append(title)

    qa = QAExample(
        question=question,
        gold_answers=[answer],
        gold_doc_ids=gold_titles,
    )
    return HotpotExample(
        qa=qa,
        documents=documents,
        hotpot_id=str(item.get("_id", "")),
        qa_type=item.get("type"),
        level=item.get("level"),
    )


def load_hotpotqa(
    data: Iterable[dict[str, Any]],
    *,
    limit: int | None = None,
) -> list[HotpotExample]:
    """Convert already-parsed HotpotQA items into harness examples.

    Use this when you have the dataset in memory (e.g. from ``datasets`` or a
    test fixture). For a file on disk, prefer :func:`load_hotpotqa_dev`.

    Args:
        data: iterable of raw HotpotQA item dicts.
        limit: keep at most this many items (``None`` = all).

    Returns:
        List of :class:`HotpotExample`.
    """
    out: list[HotpotExample] = []
    for item in data:
        out.append(_item_to_example(item))
        if limit is not None and len(out) >= limit:
            break
    return out


def load_hotpotqa_dev(
    path: Path | str,
    *,
    limit: int | None = None,
) -> list[HotpotExample]:
    """Read a HotpotQA dev JSON file from disk into harness examples.

    The official dev files are a single JSON array of item objects (not JSONL).
    Download instructions are in this module's docstring; **nothing is fetched
    here** — a missing file raises ``FileNotFoundError`` with the path.

    Args:
        path: path to ``hotpot_dev_distractor_v1.json`` (or the fullwiki dev
            file, same schema).
        limit: keep at most this many items (``None`` = all ~7.4k dev items).

    Returns:
        List of :class:`HotpotExample`.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"HotpotQA dev file not found: {p}\n"
            "Download it once with:\n"
            "  mkdir -p data/hotpotqa && curl -L -o "
            "data/hotpotqa/hotpot_dev_distractor_v1.json "
            "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(
            f"Expected a JSON array of HotpotQA items, got {type(raw).__name__} in {p}"
        )
    return load_hotpotqa(raw, limit=limit)
