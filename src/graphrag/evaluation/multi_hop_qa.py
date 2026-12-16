"""Multi-hop QA + citation-precision metrics.

Each `QAExample` describes a multi-hop question with:
    - the natural-language question
    - the gold answer entities (or substrings)
    - the gold supporting doc_ids

The eval reports:
    - answer accuracy (does any gold entity appear in the predicted answer?)
    - retrieval recall (fraction of gold doc_ids retrieved)
    - citation precision (of cited doc_ids, fraction in gold)
    - claim-level unsupported-claim rate (from VerifiedAnswer)
"""

from __future__ import annotations

from dataclasses import dataclass

from graphrag.verification.nli_verifier import VerifiedAnswer


@dataclass
class QAExample:
    question: str
    gold_answers: list[str]  # any of these substrings counts as correct
    gold_doc_ids: list[str]


@dataclass
class QAMetrics:
    n_examples: int
    answer_accuracy: float
    retrieval_recall: float
    citation_precision: float
    unsupported_claim_rate: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_examples": self.n_examples,
            "answer_accuracy": round(self.answer_accuracy, 4),
            "retrieval_recall": round(self.retrieval_recall, 4),
            "citation_precision": round(self.citation_precision, 4),
            "unsupported_claim_rate": round(self.unsupported_claim_rate, 4),
        }


def evaluate(
    examples: list[QAExample],
    predictions: list[VerifiedAnswer],
) -> QAMetrics:
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions length mismatch.")
    n = len(examples)
    if n == 0:
        return QAMetrics(0, 0.0, 0.0, 0.0, 0.0)

    answer_correct = 0
    recall_sum = 0.0
    citation_precision_sum = 0.0
    citation_precision_n = 0
    unsupported_sum = 0.0

    for ex, pred in zip(examples, predictions, strict=True):
        # Answer accuracy: any gold substring (case-insensitive) in predicted text
        text_l = pred.answer.text.lower()
        if any(g.lower() in text_l for g in ex.gold_answers):
            answer_correct += 1

        # Citation set
        cited = {d for c in pred.claims for d in c.claim.evidence_doc_ids}

        # Retrieval recall = |cited ∩ gold| / |gold|
        gold_set = set(ex.gold_doc_ids)
        if gold_set:
            recall_sum += len(cited & gold_set) / len(gold_set)

        # Citation precision = |cited ∩ gold| / |cited|
        if cited:
            citation_precision_sum += len(cited & gold_set) / len(cited)
            citation_precision_n += 1

        unsupported_sum += pred.unsupported_rate

    return QAMetrics(
        n_examples=n,
        answer_accuracy=answer_correct / n,
        retrieval_recall=recall_sum / n,
        citation_precision=(citation_precision_sum / citation_precision_n)
        if citation_precision_n
        else 0.0,
        unsupported_claim_rate=unsupported_sum / n,
    )


def summary_table(metrics: QAMetrics) -> str:
    rows = [
        ("Examples", metrics.n_examples),
        ("Answer accuracy", f"{metrics.answer_accuracy:.3f}"),
        ("Retrieval recall", f"{metrics.retrieval_recall:.3f}"),
        ("Citation precision", f"{metrics.citation_precision:.3f}"),
        ("Unsupported-claim rate", f"{metrics.unsupported_claim_rate:.3f}"),
    ]
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"  {k.ljust(width)} : {v}" for k, v in rows)
