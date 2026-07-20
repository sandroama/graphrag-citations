"""Corpus loader.

Phase 1: load all text/markdown/JSONL documents from a directory into in-memory
Document objects. Each document gets a stable doc_id derived from the file path.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Document:
    """A single document in the corpus."""

    doc_id: str
    text: str
    meta: dict = field(default_factory=dict)


def load_directory(
    path: Path | str,
    extensions: Iterable[str] = (".txt", ".md", ".jsonl"),
) -> list[Document]:
    """Load all matching files from a directory.

    JSONL files are expected to have one JSON object per line with at least
    a `text` field; `id` and `meta` are optional.

    Args:
        path: directory containing source files
        extensions: file extensions to include

    Returns:
        List of Document objects.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus directory not found: {p}")

    docs: list[Document] = []
    exts = {e.lower() for e in extensions}
    for fp in sorted(p.rglob("*")):
        if not fp.is_file():
            continue
        ext = fp.suffix.lower()
        if ext not in exts:
            continue
        if ext == ".jsonl":
            docs.extend(_load_jsonl(fp))
        else:
            docs.append(
                Document(
                    doc_id=fp.relative_to(p).as_posix(),
                    text=fp.read_text(encoding="utf-8"),
                    meta={"path": str(fp)},
                )
            )
    return docs


def _load_jsonl(fp: Path) -> list[Document]:
    docs: list[Document] = []
    with fp.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            docs.append(
                Document(
                    doc_id=str(obj.get("id", f"{fp.name}::{i}")),
                    text=str(obj["text"]),
                    meta=dict(obj.get("meta", {})),
                )
            )
    return docs
