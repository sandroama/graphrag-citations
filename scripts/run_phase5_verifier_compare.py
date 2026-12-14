"""Phase 5 — heuristic vs. DeBERTa-MNLI verifier comparison.

Runs both verifiers over the *same* GraphRAG predictions on the
SEMICONDUCTOR_BENCHMARK and writes `docs/results/phase5_verifier.md`.

Slow: pulls `cross-encoder/nli-deberta-v3-base` weights once (~440 MB).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from loguru import logger  # noqa: E402

from graphrag.evaluation.multi_hop_benchmark import SEMICONDUCTOR_BENCHMARK  # noqa: E402
from graphrag.extraction.entity_extractor import RegexExtractor  # noqa: E402
from graphrag.generation.answer_generator import generate_from_graph_hits  # noqa: E402
from graphrag.graph.networkx_store import GraphStore  # noqa: E402
from graphrag.ingestion.presets import SEMICONDUCTOR_CORPUS  # noqa: E402
from graphrag.retrieval.graphrag import graph_retrieve  # noqa: E402
from graphrag.verification.deberta_verifier import DeBERTaVerifier  # noqa: E402
from graphrag.verification.nli_verifier import verify as heuristic_verify  # noqa: E402


def main() -> int:
    docs = list(SEMICONDUCTOR_CORPUS)
    extractor = RegexExtractor()
    store = GraphStore.from_triples(extractor.extract_many(docs))
    examples = list(SEMICONDUCTOR_BENCHMARK)

    # Generate the same answer set once
    predictions = []
    for ex in examples:
        hits = graph_retrieve(ex.question, store, top_k=8)
        ans = generate_from_graph_hits(ex.question, hits)
        predictions.append(ans)

    # Heuristic verify
    t0 = time.perf_counter()
    heur = [heuristic_verify(p, docs) for p in predictions]
    t_heur = (time.perf_counter() - t0) * 1000.0

    # DeBERTa verify
    deberta = DeBERTaVerifier(entailment_threshold=0.5)
    t0 = time.perf_counter()
    nli = [deberta.verify(p, docs) for p in predictions]
    t_nli = (time.perf_counter() - t0) * 1000.0

    def aggregate(verified):
        n_claims = sum(len(v.claims) for v in verified)
        n_supported = sum(1 for v in verified for c in v.claims if c.supported)
        unsupported_rate = (n_claims - n_supported) / n_claims if n_claims else 0.0
        return n_claims, n_supported, unsupported_rate

    h_claims, h_sup, h_unsup = aggregate(heur)
    d_claims, d_sup, d_unsup = aggregate(nli)

    rows = [
        {
            "verifier": "heuristic (token-overlap)",
            "n_claims": h_claims,
            "n_supported": h_sup,
            "claim_support_rate": h_sup / h_claims if h_claims else 0.0,
            "unsupported_claim_rate": h_unsup,
            "total_latency_ms": round(t_heur, 1),
        },
        {
            "verifier": "DeBERTa-v3-MNLI",
            "n_claims": d_claims,
            "n_supported": d_sup,
            "claim_support_rate": d_sup / d_claims if d_claims else 0.0,
            "unsupported_claim_rate": d_unsup,
            "total_latency_ms": round(t_nli, 1),
        },
    ]

    out_json = ROOT / "docs" / "results" / "phase5_verifier.json"
    out_md = ROOT / "docs" / "results" / "phase5_verifier.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2))

    md = ["# Phase 5 — RQ-H2 verifier comparison\n"]
    md.append(
        "| Verifier | N claims | Supported | Support rate | Unsupported rate | Latency (ms) |"
    )
    md.append("|---|---|---|---|---|---|")
    for r in rows:
        md.append(
            f"| {r['verifier']} | {r['n_claims']} | {r['n_supported']} | "
            f"{r['claim_support_rate']:.2f} | {r['unsupported_claim_rate']:.2f} | "
            f"{r['total_latency_ms']} |"
        )
    out_md.write_text("\n".join(md) + "\n")

    logger.info(f"wrote {out_md}")
    for r in rows:
        logger.info(
            f"  {r['verifier']:<28} support={r['claim_support_rate']:.2f} "
            f"unsup={r['unsupported_claim_rate']:.2f} lat={r['total_latency_ms']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
