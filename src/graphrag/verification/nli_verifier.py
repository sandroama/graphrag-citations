"""Per-claim citation verification.

Phase 1: heuristic verification — each claim is "supported" iff every content
word of the claim appears in at least one of its cited docs. Cheap, deterministic,
schema-correct. Phase 5 swaps in a real DeBERTa-v3-MNLI model behind the same
interface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from graphrag.generation.answer_generator import Answer, Claim
from graphrag.ingestion.loader import Document

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "be",
    "to",
    "of",
    "in",
    "on",
    "and",
    "or",
    "but",
    "for",
    "with",
    "by",
    "from",
    "as",
    "at",
    "that",
    "this",
    "it",
    "its",
    "their",
    "they",
    "them",
    "we",
    "our",
    "i",
    "you",
    "he",
    "she",
}


def _content_tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOPWORDS}


@dataclass
class VerifiedClaim:
    claim: Claim
    supported: bool
    coverage_ratio: float  # fraction of content tokens found in cited docs (0-1)
    missing_tokens: list[str]


@dataclass
class VerifiedAnswer:
    answer: Answer
    claims: list[VerifiedClaim]

    @property
    def unsupported_rate(self) -> float:
        if not self.claims:
            return 0.0
        return sum(1 for c in self.claims if not c.supported) / len(self.claims)


def verify(answer: Answer, docs: list[Document], threshold: float = 0.7) -> VerifiedAnswer:
    """Verify each claim against its cited docs.

    A claim is `supported` if `coverage_ratio` ≥ `threshold`.
    """
    by_id = {d.doc_id: d for d in docs}
    verified: list[VerifiedClaim] = []
    for claim in answer.claims:
        cited_text = " ".join(by_id[i].text for i in claim.evidence_doc_ids if i in by_id)
        cited_tokens = _content_tokens(cited_text)
        claim_tokens = _content_tokens(claim.text)

        if not claim_tokens:
            verified.append(
                VerifiedClaim(claim, supported=True, coverage_ratio=1.0, missing_tokens=[])
            )
            continue

        overlap = claim_tokens & cited_tokens
        ratio = len(overlap) / len(claim_tokens)
        missing = sorted(claim_tokens - cited_tokens)
        verified.append(
            VerifiedClaim(
                claim=claim,
                supported=ratio >= threshold,
                coverage_ratio=ratio,
                missing_tokens=missing,
            )
        )
    return VerifiedAnswer(answer=answer, claims=verified)
