"""Entity + relation extraction.

Three extractors share an interface:

    RegexExtractor      — pattern-matched companies / orgs / people. Cheap, deterministic.
                          Useful as a baseline for Phase 1 / CI / offline dev.
    TitleLinkExtractor  — deterministic open-domain paragraph-title graph. Appropriate
                          for HotpotQA-style corpora where documents have stable titles.
    LLMExtractor        — prompts an LLM to extract entities + relations.
                          Real production approach; replaces regex in Phase 3.

Both produce the same Triple shape so downstream graph code doesn't care.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from graphrag.ingestion.loader import Document

# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Triple:
    """An (entity, relation, entity) edge with provenance."""

    head: str
    relation: str
    tail: str
    doc_id: str
    evidence_span: str  # the substring of the doc that motivated this triple

    def as_dict(self) -> dict:
        return {
            "head": self.head,
            "relation": self.relation,
            "tail": self.tail,
            "doc_id": self.doc_id,
            "evidence_span": self.evidence_span,
        }


# --------------------------------------------------------------------------- #
# Extractor interface
# --------------------------------------------------------------------------- #


class EntityExtractor(ABC):
    @abstractmethod
    def extract(self, doc: Document) -> list[Triple]: ...

    def extract_many(self, docs: list[Document]) -> list[Triple]:
        out: list[Triple] = []
        for d in docs:
            out.extend(self.extract(d))
        return out


# --------------------------------------------------------------------------- #
# Regex baseline (Phase 1)
# --------------------------------------------------------------------------- #

# A small set of common surface-form patterns. The eval set in Phase 4 measures
# exactly how lossy this is — the result is the motivation for the LLM extractor.

_COMPANY_TOKEN = r"[A-Z][A-Za-z&.\-]+"
_COMPANY_RE = re.compile(
    rf"\b({_COMPANY_TOKEN}(?:\s+{_COMPANY_TOKEN})?)\s+"
    r"(?:Inc\.|Corp\.|Corporation|Ltd\.|LLC|plc|S\.A\.)"
)
_DEPENDS_RE = re.compile(
    r"\b(?:depend(?:s|ed|ing)?|relies?|relied)\s+(?:on|upon)\s+([A-Z][A-Za-z&.\-]+)",
    flags=re.IGNORECASE,
)
_SUPPLIER_RE = re.compile(
    r"\b([A-Z][A-Za-z&.\-]+)\s+(?:is|was|remains|serves)\s+(?:a|the)\s+"
    r"(?:supplier|vendor|partner)\s+(?:to|of|for)\s+([A-Z][A-Za-z&.\-]+)",
    flags=re.IGNORECASE,
)
_ACQUIRED_RE = re.compile(
    r"\b([A-Z][A-Za-z&.\-]+(?:\s+[A-Z][A-Za-z&.\-]+)?)\s+"
    r"(?:acquired|purchased|bought|merged with)\s+"
    r"([A-Z][A-Za-z&.\-]+(?:\s+[A-Z][A-Za-z&.\-]+)?)",
    flags=re.IGNORECASE,
)


class RegexExtractor(EntityExtractor):
    """Pattern-matched extractor. Fast, deterministic, recall-limited.

    Catches:
      - X depends on Y         → ("X", "depends_on", "Y")
      - X is a supplier to Y   → ("X", "supplies", "Y")
      - X acquired Y           → ("X", "acquired", "Y")

    Misses anything written less directly. That's the *point* of comparing
    against the LLM extractor in Phase 3.
    """

    def extract(self, doc: Document) -> list[Triple]:
        triples: list[Triple] = []
        text = doc.text

        for m in _DEPENDS_RE.finditer(text):
            head_match = re.search(rf"\b({_COMPANY_TOKEN}(?:\s+{_COMPANY_TOKEN})?)", text[: m.start()][::-1][:200][::-1])
            head = head_match.group(1) if head_match else "Unknown"
            tail = m.group(1).strip()
            triples.append(
                Triple(
                    head=head.strip(),
                    relation="depends_on",
                    tail=tail,
                    doc_id=doc.doc_id,
                    evidence_span=text[max(0, m.start() - 60) : m.end() + 40].strip(),
                )
            )

        for m in _SUPPLIER_RE.finditer(text):
            triples.append(
                Triple(
                    head=m.group(1).strip(),
                    relation="supplies",
                    tail=m.group(2).strip(),
                    doc_id=doc.doc_id,
                    evidence_span=text[max(0, m.start() - 30) : m.end() + 30].strip(),
                )
            )

        for m in _ACQUIRED_RE.finditer(text):
            triples.append(
                Triple(
                    head=m.group(1).strip(),
                    relation="acquired",
                    tail=m.group(2).strip(),
                    doc_id=doc.doc_id,
                    evidence_span=text[max(0, m.start() - 30) : m.end() + 30].strip(),
                )
            )

        # Deduplicate (head, rel, tail, doc_id) tuples while preserving order
        seen = set()
        deduped: list[Triple] = []
        for t in triples:
            key = (t.head.lower(), t.relation, t.tail.lower(), t.doc_id)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(t)
        return deduped


# --------------------------------------------------------------------------- #
# Deterministic open-domain baseline (Phase 7)
# --------------------------------------------------------------------------- #


def _title_aliases(title: str) -> tuple[str, ...]:
    """Return conservative surface forms for a document title.

    HotpotQA frequently disambiguates titles with a parenthetical suffix while
    the linked paragraph uses the shorter surface form (for example,
    ``Mercury (planet)`` -> ``Mercury``).  We keep only aliases of at least
    three alphanumeric characters to avoid one-letter accidental links.
    """
    candidates = [title.strip()]
    without_parenthetical = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
    if without_parenthetical and without_parenthetical != title.strip():
        candidates.append(without_parenthetical)

    out: list[str] = []
    for candidate in candidates:
        if len(re.sub(r"\W", "", candidate)) < 3:
            continue
        if candidate.casefold() not in {x.casefold() for x in out}:
            out.append(candidate)
    return tuple(out)


def _find_title_mention(text: str, aliases: tuple[str, ...]) -> re.Match[str] | None:
    """Find the first case-insensitive, token-bounded title mention."""
    matches: list[re.Match[str]] = []
    for alias in aliases:
        pattern = re.compile(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", re.IGNORECASE)
        match = pattern.search(text)
        if match is not None:
            matches.append(match)
    return min(matches, key=lambda m: m.start()) if matches else None


def _evidence_window(text: str, start: int, end: int, radius: int = 120) -> str:
    return text[max(0, start - radius) : min(len(text), end + radius)].strip()


class TitleLinkExtractor(EntityExtractor):
    """Build an open-domain graph from document titles and explicit mentions.

    Every document receives one provenance-bearing ``described_by`` anchor.
    If document A explicitly mentions document B's title (or its unambiguous
    parenthetical-free alias), A receives a ``mentions_title`` edge to B.  This
    is intentionally modest: it does not infer semantic relations from prose,
    but it gives a deterministic and auditable graph for title-linked corpora
    such as HotpotQA without importing a domain-specific relation vocabulary.

    ``extract_many`` is context-aware because detecting a title link requires
    the other titles in the same corpus. ``extract`` still returns the document
    anchor, which keeps the base interface useful for single-document callers.
    """

    _DOC_NODE_PREFIX = "document::"

    def extract(self, doc: Document) -> list[Triple]:
        title = str(doc.meta.get("title") or doc.doc_id).strip()
        if not title:
            return []
        evidence = doc.text[:240].strip() or title
        return [
            Triple(
                head=title,
                relation="described_by",
                tail=f"{self._DOC_NODE_PREFIX}{doc.doc_id}",
                doc_id=doc.doc_id,
                evidence_span=evidence,
            )
        ]

    def extract_many(self, docs: list[Document]) -> list[Triple]:
        triples: list[Triple] = []
        titles = [(str(d.meta.get("title") or d.doc_id).strip(), d) for d in docs]

        for source_title, source_doc in titles:
            triples.extend(self.extract(source_doc))
            for target_title, _target_doc in titles:
                if not target_title or target_title.casefold() == source_title.casefold():
                    continue
                match = _find_title_mention(source_doc.text, _title_aliases(target_title))
                if match is None:
                    continue
                triples.append(
                    Triple(
                        head=source_title,
                        relation="mentions_title",
                        tail=target_title,
                        doc_id=source_doc.doc_id,
                        evidence_span=_evidence_window(
                            source_doc.text, match.start(), match.end()
                        ),
                    )
                )

        # Deterministic order and de-duplication make result artifacts stable.
        seen: set[tuple[str, str, str, str]] = set()
        out: list[Triple] = []
        for triple in triples:
            key = (
                triple.head.casefold(),
                triple.relation,
                triple.tail.casefold(),
                triple.doc_id,
            )
            if key not in seen:
                seen.add(key)
                out.append(triple)
        return out
