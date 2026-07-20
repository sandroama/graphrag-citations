---
title: graphrag-citations
emoji: 🕸
colorFrom: green
colorTo: yellow
sdk: streamlit
sdk_version: "1.39.0"
app_file: app.py
pinned: true
license: mit
short_description: GraphRAG + Citation-Grounded QA — entity graphs + multi-hop reasoning + claim verification.
tags:
  - rag
  - graph-rag
  - knowledge-graph
  - citation-grounding
  - hallucination
---

# graphrag-citations on Hugging Face Spaces

This Space hosts the live demo of [graphrag-citations](https://github.com/sandroama/graphrag-citations).

Phase 1 demo:

1. Paste a small corpus of documents
2. The system extracts entities + relations into a graph (regex baseline)
3. Visualize the graph
4. Ask multi-hop questions
5. See per-claim verification (✅ supported vs. ❌ unsupported)

Runs entirely on CPU with no API keys needed for the demo. Phase 2+ wires in
real sentence-transformers + DeBERTa-MNLI.
