"""LLM-based entity + relation extractor (Phase 3).

Calls the LLM backend with a prompt asking for a JSON list of triples,
parses the response, and emits `Triple` rows compatible with the regex
baseline. The interface is `extract(doc) -> list[Triple]` so swapping
between regex and LLM is one constructor argument.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from graphrag.extraction.entity_extractor import EntityExtractor, Triple
from graphrag.extraction.llm_backend import LLMBackend, MockLLMBackend
from graphrag.ingestion.loader import Document

SYSTEM_PROMPT = """\
You are an information-extraction system. Given a passage, return a JSON object
of the form `{"triples": [{"head": str, "relation": str, "tail": str}, ...]}`
listing every (entity, relation, entity) edge present in the passage.

Allowed relations:
  - depends_on
  - supplies
  - acquired

Rules:
- Use canonical company / organization names (e.g. "Apple Inc." not "Apple").
- Output ONLY the JSON object. No prose, no markdown fences.
- If no edges are present, return {"triples": []}.
"""


@dataclass
class _LLMExtractorStats:
    n_calls: int = 0
    n_invalid_json: int = 0


class LLMExtractor(EntityExtractor):
    """LLM-prompted relation extractor.

    Same `EntityExtractor` interface as `RegexExtractor` so the rest of the
    pipeline (graph store, retrieval, generator, verifier) is unaware which
    extractor produced the triples.
    """

    def __init__(self, backend: LLMBackend | None = None):
        self._backend = backend or MockLLMBackend()
        self.stats = _LLMExtractorStats()

    def extract(self, doc: Document) -> list[Triple]:
        self.stats.n_calls += 1
        resp = self._backend.complete(SYSTEM_PROMPT, doc.text)
        try:
            data = json.loads(resp.text)
        except json.JSONDecodeError:
            self.stats.n_invalid_json += 1
            return []

        rows = data.get("triples", []) if isinstance(data, dict) else []
        out: list[Triple] = []
        seen: set[tuple[str, str, str]] = set()
        for r in rows:
            head = (r.get("head") or "").strip()
            relation = (r.get("relation") or "").strip().lower()
            tail = (r.get("tail") or "").strip()
            if not head or not tail or relation not in {"depends_on", "supplies", "acquired"}:
                continue
            key = (head.lower(), relation, tail.lower())
            if key in seen:
                continue
            seen.add(key)

            # Use the surrounding sentence as evidence_span — best effort
            evidence = self._evidence_span(doc.text, head, tail)
            out.append(
                Triple(
                    head=head,
                    relation=relation,
                    tail=tail,
                    doc_id=doc.doc_id,
                    evidence_span=evidence,
                )
            )
        return out

    @staticmethod
    def _evidence_span(text: str, head: str, tail: str) -> str:
        """Find a sentence containing both entities; fall back to head occurrence."""
        sentences = text.replace("\n", " ").split(".")
        head_l, tail_l = head.lower(), tail.lower()
        for s in sentences:
            sl = s.lower()
            if head_l in sl and tail_l in sl:
                return s.strip()
        # fallback: ±60 chars around the head
        idx = text.lower().find(head_l)
        if idx < 0:
            return text[:120].strip()
        return text[max(0, idx - 30) : idx + len(head) + 90].strip()
