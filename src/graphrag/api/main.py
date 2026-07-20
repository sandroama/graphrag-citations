"""FastAPI service entrypoint.

Run locally:
    make api
    # or: uvicorn graphrag.api.main:app --reload

OpenAPI docs: http://localhost:8000/docs

Phase 1 wires a small in-memory pipeline. The `/v1/load` endpoint accepts
documents; `/v1/ask` runs the pipeline; `/v1/graph` returns the current graph.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from graphrag import __version__
from graphrag.evaluation.multi_hop_qa import QAExample, evaluate
from graphrag.extraction.entity_extractor import RegexExtractor
from graphrag.generation.answer_generator import generate_from_graph_hits
from graphrag.graph.networkx_store import GraphStore
from graphrag.ingestion.loader import Document
from graphrag.retrieval.graphrag import graph_retrieve
from graphrag.verification.nli_verifier import verify

app = FastAPI(
    title="graphrag-citations",
    description="GraphRAG + Citation-Grounded QA (Project H)",
    version=__version__,
)


# ---- in-memory state (sufficient for the demo)
_state: dict[str, Any] = {
    "docs": [],     # list[Document]
    "store": GraphStore(),
}


class LoadDoc(BaseModel):
    doc_id: str
    text: str = Field(..., min_length=1)


class LoadRequest(BaseModel):
    docs: list[LoadDoc] = Field(..., min_length=1)


class HealthResponse(BaseModel):
    status: str
    version: str
    n_docs: int
    n_entities: int
    n_edges: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = 5


class ClaimOut(BaseModel):
    text: str
    evidence_doc_ids: list[str]
    supported: bool
    coverage_ratio: float


class AskResponse(BaseModel):
    answer: str
    claims: list[ClaimOut]
    unsupported_rate: float


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=__version__,
        n_docs=len(_state["docs"]),
        n_entities=len(_state["store"].nodes),
        n_edges=len(_state["store"].all_triples()),
    )


@app.post("/v1/load", tags=["index"])
def load(req: LoadRequest) -> dict:
    """Load documents, extract triples, build graph."""
    docs = [Document(doc_id=d.doc_id, text=d.text) for d in req.docs]
    extractor = RegexExtractor()
    triples = extractor.extract_many(docs)
    store = GraphStore.from_triples(triples)
    _state["docs"] = docs
    _state["store"] = store
    return {
        "n_docs": len(docs),
        "n_triples": len(triples),
        "n_entities": len(store.nodes),
    }


@app.get("/v1/graph", tags=["index"])
def graph() -> dict:
    """Return the current graph as a list of triples."""
    return {"triples": [asdict(t) for t in _state["store"].all_triples()]}


@app.post("/v1/ask", response_model=AskResponse, tags=["qa"])
def ask(req: AskRequest) -> AskResponse:
    hits = graph_retrieve(req.question, _state["store"], top_k=req.top_k)
    answer = generate_from_graph_hits(req.question, hits)
    verified = verify(answer, _state["docs"])
    return AskResponse(
        answer=verified.answer.text,
        claims=[
            ClaimOut(
                text=c.claim.text,
                evidence_doc_ids=c.claim.evidence_doc_ids,
                supported=c.supported,
                coverage_ratio=c.coverage_ratio,
            )
            for c in verified.claims
        ],
        unsupported_rate=verified.unsupported_rate,
    )


# Convenience endpoint exposed for ablation eval
@app.post("/v1/eval", tags=["eval"])
def eval_endpoint(examples: list[dict]) -> dict:
    qa_examples = [
        QAExample(
            question=ex["question"],
            gold_answers=ex.get("gold_answers", []),
            gold_doc_ids=ex.get("gold_doc_ids", []),
        )
        for ex in examples
    ]
    predictions = []
    for ex in qa_examples:
        hits = graph_retrieve(ex.question, _state["store"], top_k=5)
        ans = generate_from_graph_hits(ex.question, hits)
        predictions.append(verify(ans, _state["docs"]))
    return evaluate(qa_examples, predictions).as_dict()
