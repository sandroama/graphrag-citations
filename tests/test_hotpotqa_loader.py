"""Tests for the HotpotQA dev-set loader.

The fixture below is **fabricated, clearly-synthetic** data whose ONLY purpose is
to exercise the loader's schema mapping. It is never used as an evaluation result
and never reported anywhere. Real HotpotQA dev data is downloaded separately (see
``graphrag.data.hotpotqa_loader`` docstring) and is not committed to the repo.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphrag.data.hotpotqa_loader import (
    HotpotExample,
    load_hotpotqa,
    load_hotpotqa_dev,
)
from graphrag.evaluation.multi_hop_qa import QAExample, evaluate
from graphrag.ingestion.loader import Document

# --------------------------------------------------------------------------- #
# SYNTHETIC FIXTURE — fake entities ("Zorblax", "Quibble"), never a real result.
# Mirrors the real HotpotQA dev schema: _id / question / answer / type / level /
# supporting_facts ([title, sent_idx]) / context ([title, [sentences]]).
# --------------------------------------------------------------------------- #
_SYNTHETIC_HOTPOT_ITEMS: list[dict] = [
    {
        "_id": "synthetic-0001",
        "question": "Are Zorblax Industries and Quibble Corp in the same sector?",
        "answer": "yes",
        "type": "comparison",
        "level": "hard",
        "supporting_facts": [
            ["Zorblax Industries", 0],
            ["Quibble Corp", 0],
        ],
        "context": [
            ["Zorblax Industries", ["Zorblax Industries is a fictional widget maker. "]],
            ["Quibble Corp", ["Quibble Corp is a fictional widget maker too. "]],
            ["Distractor Alpha", ["This paragraph is an unrelated distractor. "]],
        ],
    },
    {
        "_id": "synthetic-0002",
        "question": "Which river does the fictional town of Flimsby sit on?",
        "answer": "the Wibble River",
        "type": "bridge",
        "level": "medium",
        "supporting_facts": [
            ["Flimsby", 0],
            ["Wibble River", 0],
            # duplicate title to prove gold doc-ids are de-duplicated
            ["Flimsby", 1],
        ],
        "context": [
            ["Flimsby", ["Flimsby is a fictional town. ", "It sits on a famous river. "]],
            ["Wibble River", ["The Wibble River is a fictional waterway. "]],
            ["Distractor Beta", ["Another unrelated distractor paragraph. "]],
        ],
    },
]


def test_load_from_memory_maps_schema():
    examples = load_hotpotqa(_SYNTHETIC_HOTPOT_ITEMS)
    assert len(examples) == 2
    ex = examples[0]
    assert isinstance(ex, HotpotExample)
    assert isinstance(ex.qa, QAExample)

    # question + gold answer
    assert ex.qa.question.startswith("Are Zorblax")
    assert ex.qa.gold_answers == ["yes"]

    # gold doc-ids are the supporting-fact paragraph titles
    assert ex.qa.gold_doc_ids == ["Zorblax Industries", "Quibble Corp"]

    # every context paragraph becomes a Document keyed by its title
    assert {d.doc_id for d in ex.documents} == {
        "Zorblax Industries",
        "Quibble Corp",
        "Distractor Alpha",
    }
    for d in ex.documents:
        assert isinstance(d, Document)
        assert d.text  # non-empty after join+strip
        assert d.meta.get("source") == "hotpotqa"

    # metadata passthrough
    assert ex.qa_type == "comparison"
    assert ex.level == "hard"
    assert ex.hotpot_id == "synthetic-0001"


def test_supporting_facts_titles_are_deduplicated():
    examples = load_hotpotqa(_SYNTHETIC_HOTPOT_ITEMS)
    second = examples[1]
    # "Flimsby" appears twice in supporting_facts but once in gold_doc_ids
    assert second.qa.gold_doc_ids == ["Flimsby", "Wibble River"]


def test_limit_truncates():
    examples = load_hotpotqa(_SYNTHETIC_HOTPOT_ITEMS, limit=1)
    assert len(examples) == 1


def test_gold_docs_are_a_subset_of_context_docs():
    """Sanity: every gold doc-id must be retrievable from the item's own corpus,
    otherwise recall would be unmeasurable."""
    for ex in load_hotpotqa(_SYNTHETIC_HOTPOT_ITEMS):
        context_ids = {d.doc_id for d in ex.documents}
        assert set(ex.qa.gold_doc_ids).issubset(context_ids)


def test_loaded_examples_feed_the_eval_harness():
    """The loader's output must drop straight into multi_hop_qa.evaluate.

    We build a trivial 'perfect' VerifiedAnswer per item (cite exactly the gold
    docs, echo the gold answer) and confirm the harness scores it — proving the
    types line up end-to-end. This is a wiring test, not a result.
    """
    from graphrag.generation.answer_generator import Answer, Claim
    from graphrag.verification.nli_verifier import verify

    examples = load_hotpotqa(_SYNTHETIC_HOTPOT_ITEMS)
    qa_examples = [ex.qa for ex in examples]
    predictions = []
    for ex in examples:
        ans = Answer(
            text=ex.qa.gold_answers[0],
            claims=[
                Claim(text=ex.qa.gold_answers[0], evidence_doc_ids=list(ex.qa.gold_doc_ids))
            ],
        )
        predictions.append(verify(ans, ex.documents))

    metrics = evaluate(qa_examples, predictions)
    assert metrics.n_examples == 2
    # Citing exactly the gold docs => perfect recall & precision on this fixture.
    assert metrics.retrieval_recall == pytest.approx(1.0)
    assert metrics.citation_precision == pytest.approx(1.0)


def test_load_from_disk_roundtrip(tmp_path: Path):
    f = tmp_path / "hotpot_dev_synthetic.json"
    f.write_text(json.dumps(_SYNTHETIC_HOTPOT_ITEMS), encoding="utf-8")
    examples = load_hotpotqa_dev(f)
    assert len(examples) == 2
    assert examples[0].qa.gold_answers == ["yes"]


def test_missing_file_raises_with_download_hint():
    with pytest.raises(FileNotFoundError) as exc:
        load_hotpotqa_dev("/nonexistent/hotpot_dev.json")
    # The error should point the user at the download command.
    assert "curl" in str(exc.value)


def test_malformed_item_fails_loudly():
    bad = [{"_id": "x", "question": "", "answer": "", "context": []}]
    with pytest.raises(ValueError):
        load_hotpotqa(bad)


# --------------------------------------------------------------------------- #
# Real-file smoke test — only runs when the (gitignored) dev set is on disk.
# --------------------------------------------------------------------------- #

_REAL_DEV = (
    Path(__file__).resolve().parents[1]
    / "data" / "hotpotqa" / "hotpot_dev_distractor_v1.json"
)


@pytest.mark.skipif(not _REAL_DEV.exists(), reason="HotpotQA dev set not downloaded")
def test_real_dev_file_loads_and_is_well_formed():
    """Smoke: the actual downloaded dev file parses into valid harness examples.
    (Fetch it with `python scripts/fetch_hotpotqa.py`.)"""
    examples = load_hotpotqa_dev(_REAL_DEV, limit=25)
    assert len(examples) == 25
    for ex in examples:
        assert ex.hotpot_id
        assert ex.qa.question and ex.qa.gold_answers[0]
        assert ex.qa_type in {"comparison", "bridge"}
        # distractor setting: ~10 paragraphs, >=1 gold, gold ⊆ context
        assert len(ex.documents) >= 2
        context_ids = {d.doc_id for d in ex.documents}
        assert ex.qa.gold_doc_ids and set(ex.qa.gold_doc_ids).issubset(context_ids)
