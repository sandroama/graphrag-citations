"""DeBERTa-v3-MNLI claim verifier (Phase 5).

CPU-runnable. Replaces the heuristic verifier with real NLI:

  ENTAILMENT  → claim is supported
  NEUTRAL     → coverage but not entailed → unsupported
  CONTRADICTION → unsupported (and contradicted)

Wraps `cross-encoder/nli-deberta-v3-base` from sentence-transformers.
"""

from __future__ import annotations

from dataclasses import dataclass

from graphrag.generation.answer_generator import Answer
from graphrag.ingestion.loader import Document
from graphrag.verification.nli_verifier import VerifiedAnswer, VerifiedClaim


@dataclass
class _NLILogits:
    contradiction: float
    entailment: float
    neutral: float


class DeBERTaVerifier:
    """Real per-claim entailment check.

    Args:
        model: HF model id; defaults to `cross-encoder/nli-deberta-v3-base`.
        entailment_threshold: minimum entailment-probability to call a claim
            ``supported``. 0.5 is a safe default.
    """

    def __init__(
        self,
        model: str = "cross-encoder/nli-deberta-v3-base",
        entailment_threshold: float = 0.5,
    ):
        self._model_name = model
        self._threshold = entailment_threshold
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover
            raise ImportError("sentence-transformers required.") from e
        self._model = CrossEncoder(self._model_name)

    @staticmethod
    def _softmax3(x: list[float]) -> list[float]:
        import math

        m = max(x)
        ex = [math.exp(v - m) for v in x]
        s = sum(ex)
        return [v / s for v in ex]

    def verify(self, answer: Answer, docs: list[Document]) -> VerifiedAnswer:
        self._ensure_loaded()
        assert self._model is not None
        by_id = {d.doc_id: d for d in docs}

        verified: list[VerifiedClaim] = []
        for claim in answer.claims:
            cited_text = " ".join(
                by_id[i].text for i in claim.evidence_doc_ids if i in by_id
            ).strip()
            if not cited_text:
                verified.append(
                    VerifiedClaim(claim, supported=False, coverage_ratio=0.0, missing_tokens=[])
                )
                continue
            scores = self._model.predict([(cited_text, claim.text)])[0]
            probs = self._softmax3([float(s) for s in scores])
            ent_prob = probs[
                1
            ]  # cross-encoder/nli-deberta-v3-base label order: [contradiction, entailment, neutral]
            verified.append(
                VerifiedClaim(
                    claim,
                    supported=ent_prob >= self._threshold,
                    coverage_ratio=float(ent_prob),
                    missing_tokens=[],
                )
            )
        return VerifiedAnswer(answer=answer, claims=verified)
