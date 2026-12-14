"""Domain-general heuristic extractor (Phase 7b).

``RegexExtractor`` only knows three corporate relation patterns, so on general
Wikipedia text it builds an almost-empty graph (Phase 7 on HotpotQA: retrieval
recall 0.003, cites on 16/500 questions). ``GeneralExtractor`` keeps the exact
same ``Triple`` contract but is domain-agnostic:

  entities  — maximal capitalized spans (title-cased n-grams; lowercase
              connectors like "of"/"de"/"van" allowed inside, so
              "Lord of the Rings" is one span). Candidates whose tokens are
              all function words ("The", "He", "However") are dropped —
              that's the sentence-initial-capitalization noise filter.
  relations — subject-verb-object-ish co-occurrence: for each pair of
              *adjacent* entities in the same sentence, one directed edge
              whose label is the connecting phrase between them, lowercased
              and underscore-joined (capped at 6 words). An empty gap
              ("Paris, France") becomes ``co_occurs_with``. Adjacent pairs
              chain the sentence's entities, so multi-entity sentences stay
              connected without emitting O(k^2) edges.

Pure stdlib (``re``). No spaCy/nltk — the project venv doesn't ship them, and
the point is a cheap, deterministic, offline baseline for open-domain text,
not NER quality. The LLM extractor remains the real production path.
"""

from __future__ import annotations

import re
from itertools import pairwise

from graphrag.extraction.entity_extractor import EntityExtractor, Triple
from graphrag.ingestion.loader import Document

_CAP_TOKEN = r"[A-Z][A-Za-z0-9'’.&\-]*"
_CONNECTOR = r"(?:of|de|da|del|der|di|van|von|the|la|le)"
_ENTITY_RE = re.compile(rf"{_CAP_TOKEN}(?:(?:\s+{_CONNECTOR})*\s+{_CAP_TOKEN})*")
# Split after ., !, ? — but not after an initial like the "R." in "J.R.R. Tolkien".
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])(?<![A-Z]\.)\s+")
_GAP_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")

# Function words that are only capitalized by position (sentence start) or are
# generic time words — a candidate whose tokens are ALL in this set is noise,
# not an entity. Multi-token spans containing one of these ("New York") survive.
_COMMON = {
    # articles / pronouns / determiners
    "the",
    "a",
    "an",
    "he",
    "she",
    "it",
    "they",
    "we",
    "you",
    "i",
    "his",
    "her",
    "its",
    "their",
    "our",
    "your",
    "this",
    "that",
    "these",
    "those",
    "there",
    "who",
    "what",
    "which",
    "when",
    "where",
    "why",
    "how",
    "both",
    "some",
    "many",
    "most",
    "other",
    "others",
    "such",
    "one",
    "two",
    "all",
    # common sentence starters / connectives
    "however",
    "although",
    "though",
    "while",
    "during",
    "after",
    "before",
    "in",
    "on",
    "at",
    "by",
    "from",
    "with",
    "as",
    "and",
    "or",
    "but",
    "if",
    "not",
    "no",
    "yes",
    "also",
    "then",
    "since",
    "later",
    "born",
    "it's",
    # days / months (generic time anchors, not entities worth a node)
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}

_MAX_LABEL_WORDS = 6  # ponytail: fixed cap; a longer gap is a weaker relation anyway


def _clean_span(span: str) -> str:
    """Strip possessives and trailing punctuation from a candidate span."""
    span = re.sub(r"['’]s$", "", span.strip())
    return span.rstrip(".,;:'’&-")


def _sentence_entities(sentence: str) -> list[tuple[str, int, int]]:
    """(entity, start, end) for each kept capitalized span, in order."""
    out: list[tuple[str, int, int]] = []
    for m in _ENTITY_RE.finditer(sentence):
        ent = _clean_span(m.group(0))
        if not ent:
            continue
        tokens = [t.lower() for t in ent.split()]
        if all(t.rstrip(".,") in _COMMON for t in tokens):
            continue
        out.append((ent, m.start(), m.start() + len(ent)))
    return out


def _gap_label(gap: str) -> str:
    words = _GAP_WORD_RE.findall(gap.lower())
    return "_".join(words[:_MAX_LABEL_WORDS]) if words else "co_occurs_with"


class GeneralExtractor(EntityExtractor):
    """Heuristic open-domain extractor: capitalized-span entities, adjacent
    same-sentence co-occurrence edges labeled by the connecting phrase."""

    def extract(self, doc: Document) -> list[Triple]:
        triples: list[Triple] = []
        for sentence in _SENT_SPLIT_RE.split(doc.text):
            ents = _sentence_entities(sentence)
            for (head, _h0, h1), (tail, t0, _t1) in pairwise(ents):
                triples.append(
                    Triple(
                        head=head,
                        relation=_gap_label(sentence[h1:t0]),
                        tail=tail,
                        doc_id=doc.doc_id,
                        evidence_span=sentence.strip()[:240],
                    )
                )
        # Deduplicate (head, rel, tail, doc_id), order-preserving — same policy
        # as RegexExtractor.
        seen: set[tuple[str, str, str, str]] = set()
        deduped: list[Triple] = []
        for t in triples:
            key = (t.head.lower(), t.relation, t.tail.lower(), t.doc_id)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(t)
        return deduped
