"""Fetch the HotpotQA distractor dev set into data/hotpotqa/ (gitignored).

Primary source is the official CMU mirror linked from https://hotpotqa.github.io/.
That host is intermittently unreachable, so this script falls back to the
HotpotQA authors' HuggingFace dataset (hotpotqa/hotpot_qa, distractor config,
validation split — the same 7,405 dev items) and converts the parquet back into
the ORIGINAL JSON schema, so ``graphrag.data.hotpotqa_loader`` consumes it
unchanged. Dataset license: CC BY-SA 4.0.

Usage:  python scripts/fetch_hotpotqa.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_OUT = _ROOT / "data" / "hotpotqa" / "hotpot_dev_distractor_v1.json"
_CMU_URL = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
_HF_URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/"
    "distractor/validation-00000-of-00001.parquet"
)


def _curl(url: str, dest: Path, timeout: int) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "curl",
            "-sL",
            "--connect-timeout",
            "30",
            "--max-time",
            str(timeout),
            "--max-filesize",
            "300000000",
            "-o",
            str(dest),
            url,
        ]
    )
    return proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0


def _row_to_original_schema(row: dict) -> dict:
    """HF parquet row (dict-of-lists) -> original HotpotQA JSON item shape."""
    sf = row["supporting_facts"]
    ctx = row["context"]
    return {
        "_id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "type": row["type"],
        "level": row["level"],
        "supporting_facts": [
            [title, int(sent_id)] for title, sent_id in zip(sf["title"], sf["sent_id"], strict=True)
        ],
        "context": [
            [title, list(sentences)]
            for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True)
        ],
    }


def main() -> int:
    if _OUT.exists() and _OUT.stat().st_size > 1_000_000:
        print(f"already present: {_OUT} ({_OUT.stat().st_size / 1e6:.1f} MB)")
        return 0

    print(f"trying official CMU mirror: {_CMU_URL}")
    if _curl(_CMU_URL, _OUT, timeout=600):
        print(f"downloaded {_OUT} ({_OUT.stat().st_size / 1e6:.1f} MB)")
        return 0

    print("CMU mirror unreachable; falling back to hotpotqa/hotpot_qa on HuggingFace")
    parquet = _OUT.parent / "validation-00000-of-00001.parquet"
    if not _curl(_HF_URL, parquet, timeout=600):
        print("ERROR: HF fallback download failed too", file=sys.stderr)
        return 1

    import pyarrow.parquet as pq  # already in the venv via pandas stack

    table = pq.read_table(parquet)
    items = [_row_to_original_schema(row) for row in table.to_pylist()]
    _OUT.write_text(json.dumps(items), encoding="utf-8")
    parquet.unlink()  # keep only the canonical-schema JSON
    print(
        f"wrote {_OUT} ({_OUT.stat().st_size / 1e6:.1f} MB, {len(items)} items, "
        "converted from HF parquet to the original schema)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
