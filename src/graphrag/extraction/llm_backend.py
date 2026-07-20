"""LLM-backend abstraction (Phase 3).

Same shape as `finops-agent` — three backends behind one interface:
    `MockLLMBackend`         — deterministic, offline, schema-aware fake.
    `OpenAIBackend` / `AnthropicBackend` — real APIs.

Used by the LLM-based entity extractor that replaces the regex baseline.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    model: str
    backend: str


class LLMBackend(ABC):
    @abstractmethod
    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMResponse: ...


# --------------------------------------------------------------------------- #
# Mock — pattern-rich, deterministic
# --------------------------------------------------------------------------- #

_DEPENDS_RE = re.compile(
    r"\b([A-Z][A-Za-z&.\- ]+?)\s+(?:depend(?:s|ed|ing)?|relies?|relied)\s+(?:on|upon)\s+"
    r"([A-Z][A-Za-z&.\- ]+?)(?=[\.,;]|\s+for\b|$)",
    flags=re.IGNORECASE,
)
_SUPPLIES_RE = re.compile(
    r"\b([A-Z][A-Za-z&.\- ]+?)\s+(?:is|was|remains)\s+(?:a|the)\s+"
    r"(?:supplier|vendor|partner)\s+(?:to|of|for)\s+([A-Z][A-Za-z&.\- ]+?)(?=[\.,;]|$)",
    flags=re.IGNORECASE,
)
_ACQUIRED_RE = re.compile(
    r"\b([A-Z][A-Za-z&.\- ]+?)\s+(?:acquired|purchased|bought|merged with)\s+"
    r"([A-Z][A-Za-z&.\-]+(?:\s+[A-Z][A-Za-z&.\-]+)?)\b",
    flags=re.IGNORECASE,
)


class MockLLMBackend(LLMBackend):
    """Returns a JSON list of `{head, relation, tail}` triples extracted via
    richer regex than the baseline `RegexExtractor`. The LLM extractor uses
    this in CI; production calls use the API backends.
    """

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMResponse:
        triples: list[dict] = []
        for m in _DEPENDS_RE.finditer(user):
            triples.append(
                {"head": m.group(1).strip(), "relation": "depends_on", "tail": m.group(2).strip()}
            )
        for m in _SUPPLIES_RE.finditer(user):
            triples.append(
                {"head": m.group(1).strip(), "relation": "supplies", "tail": m.group(2).strip()}
            )
        for m in _ACQUIRED_RE.finditer(user):
            triples.append(
                {"head": m.group(1).strip(), "relation": "acquired", "tail": m.group(2).strip()}
            )

        # dedupe
        seen = set()
        out = []
        for t in triples:
            k = (t["head"].lower(), t["relation"], t["tail"].lower())
            if k in seen:
                continue
            seen.add(k)
            out.append(t)
        return LLMResponse(
            text=json.dumps({"triples": out}),
            model="mock-llm-extractor-v1",
            backend="mock",
        )


class OpenAIBackend(LLMBackend):
    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover
            raise ImportError("openai package missing.") from e
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set.")
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            model=self._model,
            backend="openai",
        )


class AnthropicBackend(LLMBackend):
    def __init__(self, model: str = "claude-haiku-4-5-20251001"):
        try:
            from anthropic import Anthropic
        except ImportError as e:  # pragma: no cover
            raise ImportError("anthropic package missing.") from e
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set.")
        self._client = Anthropic(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMResponse:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=0.1,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in resp.content if hasattr(b, "text"))
        return LLMResponse(text=text, model=self._model, backend="anthropic")


def get_backend(name: str = "mock") -> LLMBackend:
    name = name.lower()
    if name == "mock":
        return MockLLMBackend()
    if name == "openai":
        return OpenAIBackend()
    if name == "anthropic":
        return AnthropicBackend()
    raise ValueError(f"unknown backend: {name!r}")
