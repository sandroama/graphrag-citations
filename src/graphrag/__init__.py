"""graphrag — GraphRAG + Citation-Grounded QA (Project H).

Top-level package. Submodules:
    - ingestion:    corpus loader (txt / md / jsonl)
    - extraction:   entity + relation extraction (regex baseline + LLM)
    - graph:        NetworkX-backed knowledge graph
    - retrieval:    flat dense + GraphRAG retrieval
    - generation:   answer generator with citation tags
    - verification: claim decomposer + NLI verifier
    - evaluation:   multi-hop QA + citation precision
    - api:          FastAPI service
"""

__version__ = "0.1.0"
