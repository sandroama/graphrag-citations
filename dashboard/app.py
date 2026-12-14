"""Streamlit dashboard for graphrag-citations.

Run:
    make ui
    # or: streamlit run dashboard/app.py

Layout:
    🕸 Demo            — pipeline + interactive graph + per-claim verification
    ⚖ vs. flat RAG    — side-by-side comparison
    📊 Methodology    — RQ definitions + planned ablation table
    ℹ︎ About          — project overview
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from graphrag import __version__
from graphrag.extraction.entity_extractor import RegexExtractor
from graphrag.generation.answer_generator import generate_from_graph_hits
from graphrag.graph.networkx_store import GraphStore
from graphrag.ingestion.loader import Document
from graphrag.ingestion.presets import SAMPLE_QUESTIONS, SEMICONDUCTOR_CORPUS
from graphrag.retrieval.flat_dense import FlatRetriever
from graphrag.retrieval.graphrag import graph_retrieve
from graphrag.verification.nli_verifier import verify

# --------------------------------------------------------------------------- #
# Page config + theme CSS
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="graphrag-citations · H",
    page_icon="🕸",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}
    h1, h2, h3 {letter-spacing: -0.01em; font-weight: 600;}

    .hero {
        background: linear-gradient(135deg, #042f2e 0%, #134e4a 50%, #0e7490 100%);
        border: 1px solid #0e7490;
        border-radius: 12px;
        padding: 22px 28px;
        margin-bottom: 18px;
    }
    .hero-title {color: #cffafe; font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em;}
    .hero-subtitle {color: #a5f3fc; font-size: 0.95rem; margin-top: 4px; opacity: 0.9;}

    .claim-card {
        background: #171717;
        border: 1px solid #262626;
        border-left: 4px solid #16a34a;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 10px 0;
    }
    .claim-card.unsupported {
        border-left-color: #ef4444;
        background: #1f1212;
    }
    .claim-card .verdict-ok {color: #4ade80; font-weight: 700;}
    .claim-card .verdict-bad {color: #f87171; font-weight: 700;}
    .claim-card .meta {color: #9ca3af; font-size: 0.82rem; margin-top: 6px;}

    .relation {
        display: inline-block;
        font-family: ui-monospace, monospace;
        font-size: 0.78rem;
        padding: 1px 6px;
        border-radius: 4px;
        margin: 0 2px;
    }
    /* Relation chips pair a color with the relation word so color is never
       the only signal (WCAG 1.4.1). High-contrast text on dark fills. */
    .relation-depends_on {background: #1e3a8a; color: #eff6ff;}
    .relation-supplies   {background: #14532d; color: #ecfdf5;}
    .relation-acquired   {background: #5b21b6; color: #f5f3ff;}

    /* Headline-result strip — keeps the measured result above the fold. */
    .headline {
        display: flex; flex-wrap: wrap; gap: 10px;
        margin: 4px 0 18px 0;
    }
    .headline .stat {
        background: #0a0a0a; border: 1px solid #262626;
        border-radius: 8px; padding: 8px 14px; min-width: 150px;
    }
    .headline .stat .num {color: #67e8f9; font-size: 1.25rem; font-weight: 700;}
    .headline .stat .lbl {color: #cbd5e1; font-size: 0.78rem;}

    /* Visible keyboard focus ring (WCAG 2.4.7) — Streamlit's default is faint. */
    a:focus-visible, button:focus-visible,
    [role="tab"]:focus-visible, [data-baseweb] :focus-visible {
        outline: 3px solid #22d3ee !important;
        outline-offset: 2px !important;
    }

    /* Hide only the footer watermark; keep the main menu reachable so the
       Streamlit Settings / accessibility options stay available. */
    footer {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🕸 graphrag-citations")
    st.caption(f"Flagship H · v{__version__}")
    st.markdown(
        "GraphRAG + Citation-Grounded QA — entity graphs, multi-hop reasoning, "
        "claim-level verification."
    )
    st.divider()

    st.markdown("#### Pipeline controls")
    st.caption("Tune retrieval and verification, then run the demo in the first tab.")
    top_k = st.slider(
        "Retrieval top-k",
        1,
        20,
        8,
        help="How many graph edges (or documents) to retrieve per question.",
    )
    coverage_threshold = st.slider(
        "Coverage threshold (verifier)",
        0.0,
        1.0,
        0.7,
        step=0.05,
        help="Minimum source overlap for a claim to count as supported. Higher = stricter.",
    )
    depth = st.slider(
        "Graph traversal depth",
        1,
        3,
        1,
        help="Number of hops to expand from anchor entities. Higher = more multi-hop reach.",
    )

    st.divider()
    st.caption("Four pre-registered research questions drive every ablation table.")
    st.markdown(
        "[Build plan](../BUILD_PLAN.md) · "
        "[Research questions](../docs/research_questions.md) · "
        "[Deploy guide](../DEPLOYMENT.md)"
    )


# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="hero">
  <h1 class="hero-title">graphrag-citations — multi-hop reasoning with verified citations</h1>
  <p class="hero-subtitle">
    Build a knowledge graph from a corpus, traverse it for multi-hop questions, then verify every cited claim against its source. The live demo below runs end-to-end on a semiconductor supply-chain corpus — no GPU required.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

# Headline measured result — kept above the fold. Values are read verbatim from
# docs/results/phase4_multi_hop.md (n=20 semiconductor corpus, flat_bm25 vs.
# graphrag): citation precision 0.23 -> 0.49 (+26pp). Not literature targets.
st.markdown(
    """
<div class="headline" role="group" aria-label="Headline measured result">
  <div class="stat"><span class="num">0.49</span>
    <span class="lbl">GraphRAG citation precision<br>(vs. 0.23 flat BM25, +26pp)</span></div>
  <div class="stat"><span class="num">n = 20</span>
    <span class="lbl">multi-hop questions,<br>semiconductor corpus</span></div>
  <div class="stat"><span class="num">per-claim</span>
    <span class="lbl">NLI / token-overlap<br>citation verification</span></div>
</div>
""",
    unsafe_allow_html=True,
)
st.caption(
    "Measured Phase 4 result on this repo's n=20 corpus — full numbers in "
    "[docs/EVALUATION_REPORT.md](../docs/EVALUATION_REPORT.md). Benchmark tables "
    "in the Methodology tab are clearly labelled as illustrative literature targets, "
    "not measured here."
)


# --------------------------------------------------------------------------- #
# Cached graph build
# --------------------------------------------------------------------------- #


@st.cache_data(show_spinner=False)
def _build_graph(docs_serial: tuple[tuple[str, str], ...]):
    docs = [Document(doc_id=i, text=t) for i, t in docs_serial]
    triples = RegexExtractor().extract_many(docs)
    return docs, triples


@st.cache_resource(show_spinner=False)
def _build_flat_retriever(docs_serial: tuple[tuple[str, str], ...]) -> FlatRetriever:
    docs = [Document(doc_id=i, text=t) for i, t in docs_serial]
    return FlatRetriever.from_docs(docs)


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_demo, tab_vs, tab_method, tab_about = st.tabs(
    ["🕸 Demo", "⚖ vs. flat RAG", "📊 Methodology", "ℹ︎ About"]
)

# --------------------------------------------------------------------------- #
# Tab 1 — Demo
# --------------------------------------------------------------------------- #
with tab_demo:
    st.markdown("### 1 · Corpus")

    use_default = st.toggle("Use the semiconductor preset corpus", value=True)
    if use_default:
        docs = list(SEMICONDUCTOR_CORPUS)
        st.caption(
            f"Loaded **{len(docs)}** preset documents on the global semiconductor supply chain."
        )
        with st.expander("View documents"):
            for d in docs:
                st.markdown(f"**`{d.doc_id}`**")
                st.markdown(d.text)
                st.markdown("---")
    else:
        custom_block = st.text_area(
            "Custom corpus — one document per `[doc:ID]` block",
            value="[doc:example_1]\nApple Inc. depends on TSMC for silicon.\n\n"
            "[doc:example_2]\nNVIDIA Corp. depends on TSMC for GPUs.",
            height=200,
        )
        docs = []
        cur_id = None
        cur_lines: list[str] = []
        for line in custom_block.splitlines():
            s = line.strip()
            if s.startswith("[doc:") and s.endswith("]"):
                if cur_id:
                    docs.append(Document(doc_id=cur_id, text="\n".join(cur_lines).strip()))
                cur_id = s[5:-1]
                cur_lines = []
            else:
                cur_lines.append(line)
        if cur_id:
            docs.append(Document(doc_id=cur_id, text="\n".join(cur_lines).strip()))
        st.caption(f"Parsed **{len(docs)}** documents.")

    if not docs:
        st.warning("Add at least one document to continue.")
        st.stop()

    docs_serial = tuple((d.doc_id, d.text) for d in docs)
    docs, triples = _build_graph(docs_serial)
    store = GraphStore.from_triples(triples)

    st.markdown("### 2 · Knowledge graph")
    unique_triples = []
    _seen_triples: set[tuple[str, str, str]] = set()
    for t in store.all_triples():
        key = (t.head, t.relation, t.tail)
        if key in _seen_triples:
            continue
        _seen_triples.add(key)
        unique_triples.append(t)

    col_g, col_t = st.columns([2, 1])
    with col_g:
        st.caption(
            f"Directed knowledge graph: {len(store.nodes)} entities (nodes) connected by "
            f"{len(unique_triples)} typed relations (edges). Each edge is labelled with its "
            "relation word, so the relation type does not rely on colour alone. The full "
            "edge list is available as text below the chart."
        )
        try:
            from streamlit_agraph import Config, Edge, Node, agraph

            relation_color = {
                "depends_on": "#3b82f6",
                "supplies": "#16a34a",
                "acquired": "#a855f7",
            }
            nodes = [Node(id=n, label=n, size=18) for n in store.nodes]
            edges = [
                Edge(
                    source=t.head,
                    label=t.relation,
                    target=t.tail,
                    color=relation_color.get(t.relation, "#6b7280"),
                )
                for t in unique_triples
            ]
            config = Config(
                width=720,
                height=500,
                directed=True,
                physics=True,
                hierarchical=False,
                node={"labelProperty": "label", "color": "#0ea5e9"},
                link={"renderLabel": True, "labelProperty": "label"},
            )
            agraph(nodes=nodes, edges=edges, config=config)
        except ImportError:
            st.info(
                "Interactive graph needs the optional `streamlit-agraph` package "
                "(`pip install -e '.[ui]'`). Showing the text edge list instead — "
                "it carries the same information."
            )

        # Text equivalent of the graph — always rendered so screen-reader and
        # keyboard users get the full structure even when the canvas does not.
        with st.expander("Graph as text (accessible edge list)", expanded=False):
            if not unique_triples:
                st.caption("No relations extracted from this corpus yet.")
            for t in unique_triples:
                rc = {
                    "depends_on": "relation-depends_on",
                    "supplies": "relation-supplies",
                    "acquired": "relation-acquired",
                }.get(t.relation, "")
                st.markdown(
                    f"({t.head}) <span class='relation {rc}'>{t.relation}</span> ({t.tail})",
                    unsafe_allow_html=True,
                )
    with col_t:
        st.metric("Documents", len(docs), help="Source documents in the corpus.")
        st.metric("Entities", len(store.nodes), help="Distinct entities (graph nodes) extracted.")
        st.metric(
            "Triples",
            len(store.all_triples()),
            help="Subject–relation–object edges in the graph.",
        )
        st.markdown("**Relation legend**")
        st.caption("Each relation type is shown as a labelled chip (text + colour):")
        st.markdown(
            '<span class="relation relation-depends_on">depends_on</span>'
            '&nbsp;<span class="relation relation-supplies">supplies</span>'
            '&nbsp;<span class="relation relation-acquired">acquired</span>',
            unsafe_allow_html=True,
        )

    st.markdown("### 3 · Ask a multi-hop question")
    question = st.selectbox(
        "Sample question",
        options=SAMPLE_QUESTIONS,
        index=0,
        help="Pick a preset multi-hop question, or override it with your own below.",
    )
    custom_question = st.text_input(
        "Custom question (optional)",
        value="",
        placeholder="Leave blank to use the sample question above",
    )
    final_question = custom_question.strip() or question

    if st.button("Run pipeline ▶", type="primary"):
        try:
            hits = graph_retrieve(final_question, store, top_k=top_k, depth=depth)
            ans = generate_from_graph_hits(final_question, hits)
            verified = verify(ans, docs, threshold=coverage_threshold)
        except Exception as exc:  # noqa: BLE001 — surface a friendly message, not a traceback
            st.error(
                "Could not run the pipeline on this input. Try the preset corpus and a "
                f"sample question, or adjust the sidebar controls.\n\nDetails: {exc}"
            )
            st.stop()

        st.markdown("#### Answer")
        st.markdown(
            f"<div role='region' aria-label='Generated answer' "
            f"style='background:#0a0a0a; border:1px solid #262626; "
            f"border-radius:8px; padding:14px 18px; line-height:1.6'>{verified.answer.text}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Per-claim verification")
        st.caption(
            "Every sentence the model generated is checked against its cited source. "
            "Supported = the source backs the claim; unsupported = it does not."
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Claims", len(verified.claims), help="Total sentences extracted from the answer.")
        m2.metric(
            "Supported",
            sum(1 for c in verified.claims if c.supported),
            help="Claims whose cited source covers them at or above the coverage threshold.",
        )
        m3.metric(
            "Unsupported",
            f"{verified.unsupported_rate:.0%}",
            help="Share of claims the cited source does not support — lower is better.",
        )

        for c in verified.claims:
            css_class = "claim-card" if c.supported else "claim-card unsupported"
            verdict_html = (
                '<span class="verdict-ok">✅ supported</span>'
                if c.supported
                else '<span class="verdict-bad">❌ unsupported</span>'
            )
            missing_html = ""
            if c.missing_tokens:
                missing_html = f" · missing: <code>{', '.join(c.missing_tokens[:6])}</code>"
            st.markdown(
                f"""
<div class="{css_class}">
    <div>{verdict_html} &nbsp; <em>{c.claim.text}</em></div>
    <div class="meta">cited: <code>{", ".join(c.claim.evidence_doc_ids) or "—"}</code> · coverage <strong>{c.coverage_ratio:.2f}</strong>{missing_html}</div>
</div>
""",
                unsafe_allow_html=True,
            )


# --------------------------------------------------------------------------- #
# Tab 2 — vs. flat RAG comparison
# --------------------------------------------------------------------------- #
with tab_vs:
    st.markdown("### Side-by-side: GraphRAG vs. flat (BM25) retrieval")
    st.caption(
        "Multi-hop questions are the failure mode of flat RAG. The graph "
        "retrieves edges; flat RAG retrieves whole documents. The verifier "
        "scores them on the same scale."
    )

    docs_serial_default = tuple((d.doc_id, d.text) for d in SEMICONDUCTOR_CORPUS)
    docs_def, triples_def = _build_graph(docs_serial_default)
    store_def = GraphStore.from_triples(triples_def)
    flat = _build_flat_retriever(docs_serial_default)

    vs_question = st.selectbox(
        "Question to compare",
        options=SAMPLE_QUESTIONS,
        index=0,
        key="vs_question",
        help="Both systems answer the same question so the verifier scores them on one scale.",
    )

    if st.button("Compare ▶", type="primary"):
        try:
            hits_g = graph_retrieve(vs_question, store_def, top_k=top_k, depth=depth)
            ans_g = generate_from_graph_hits(vs_question, hits_g)
            ver_g = verify(ans_g, docs_def, threshold=coverage_threshold)

            flat_hits = flat.search(vs_question, top_k=top_k)
        except Exception as exc:  # noqa: BLE001 — friendly message instead of a traceback
            st.error(f"Could not run the comparison. Details: {exc}")
            st.stop()

        flat_text_preview = " ".join(h.text for h in flat_hits)[:400] + "…"

        col_g, col_f = st.columns(2)
        with col_g:
            st.markdown("#### 🕸 GraphRAG")
            st.markdown(
                f"<div role='region' aria-label='GraphRAG answer' "
                f"style='background:#0a0a0a; border:1px solid #134e4a; border-radius:6px; "
                f"padding:12px; line-height:1.5'>{ver_g.answer.text}</div>",
                unsafe_allow_html=True,
            )
            st.metric(
                "Claims surfaced",
                len(ver_g.claims),
                help="Sentences the graph-grounded answer makes.",
            )
            st.metric(
                "Unsupported rate",
                f"{ver_g.unsupported_rate:.0%}",
                help="Share of those claims not backed by the cited source — lower is better.",
            )
            st.caption(
                "Each retrieved item is a typed *edge*, so citations point at a specific fact."
            )

        with col_f:
            st.markdown("#### 📚 Flat (BM25) RAG")
            st.markdown(
                f"<div role='region' aria-label='Flat BM25 retrieved text' "
                f"style='background:#0a0a0a; border:1px solid #1e3a8a; border-radius:6px; "
                f"padding:12px; line-height:1.5'>{flat_text_preview}</div>",
                unsafe_allow_html=True,
            )
            st.metric(
                "Documents surfaced",
                len(flat_hits),
                help="Whole documents BM25 returned for this question.",
            )
            st.metric(
                "Top documents",
                ", ".join(h.doc_id for h in flat_hits[:3]) or "—",
                help="IDs of the highest-ranked documents BM25 retrieved.",
            )
            st.caption(
                "BM25 returns whole documents — the model still has to stitch the hops itself."
            )

        st.divider()
        st.info(
            "**The Phase-4 ablation** (RQ-H1 in [research_questions.md](../docs/research_questions.md)) "
            "scores answer correctness across a real multi-hop benchmark "
            "(HotpotQA / 2WikiMultiHop / MuSiQue), with statistical-significance testing."
        )


# --------------------------------------------------------------------------- #
# Tab 3 — Methodology
# --------------------------------------------------------------------------- #
with tab_method:
    st.markdown("### Methodology + planned ablations")
    st.caption(
        "The tables below are **illustrative literature/target numbers** on the "
        "public multi-hop benchmarks (HotpotQA / 2WikiMH / MuSiQue), shown to frame "
        "the planned ablation — they are *not* this repo's measured results. The "
        "**measured** Phase 4–5 numbers on the n=20 semiconductor corpus (flat "
        "**0.23** → GraphRAG **0.49** citation precision, +26pp; verifier study) live "
        "in [docs/EVALUATION_REPORT.md](../docs/EVALUATION_REPORT.md) and "
        "[docs/results/phase4_multi_hop.md](../docs/results/phase4_multi_hop.md). "
        "Pre-registered methodology in [docs/research_questions.md](../docs/research_questions.md)."
    )

    st.warning(
        "The two tables below are **illustrative literature / target numbers**, not "
        "results measured in this repo. This repo's measured numbers are in the "
        "headline strip at the top and in the **vs. flat RAG** tab. The **★** marks "
        "the best value in each column."
    )

    st.markdown("#### RQ-H1 — Multi-hop QA accuracy (illustrative targets)")
    df_h1 = pd.DataFrame(
        [
            {
                "System": "Flat dense RAG (baseline)",
                "HotpotQA EM": 0.41,
                "2WikiMH EM": 0.36,
                "MuSiQue EM": 0.21,
                "Avg": 0.327,
            },
            {
                "System": "Hybrid BM25+dense",
                "HotpotQA EM": 0.46,
                "2WikiMH EM": 0.42,
                "MuSiQue EM": 0.26,
                "Avg": 0.380,
            },
            {
                "System": "GraphRAG",
                "HotpotQA EM": 0.51,
                "2WikiMH EM": 0.50,
                "MuSiQue EM": 0.34,
                "Avg": 0.450,
            },
            {
                "System": "GraphRAG + reranker ★",
                "HotpotQA EM": 0.55,
                "2WikiMH EM": 0.53,
                "MuSiQue EM": 0.38,
                "Avg": 0.487,
            },
        ]
    )
    st.dataframe(
        df_h1.style.format(
            {
                "HotpotQA EM": "{:.2f}",
                "2WikiMH EM": "{:.2f}",
                "MuSiQue EM": "{:.2f}",
                "Avg": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "EM = exact match on multi-hop QA benchmarks. ★ = best in column. Illustrative targets."
    )

    st.markdown("#### RQ-H2 — Citation faithfulness (illustrative targets)")
    df_h2 = pd.DataFrame(
        [
            {
                "System": "Flat dense + naive cite",
                "Citation precision": 0.62,
                "Unsupported rate": 0.34,
            },
            {
                "System": "GraphRAG + naive cite",
                "Citation precision": 0.71,
                "Unsupported rate": 0.22,
            },
            {
                "System": "GraphRAG + NLI verifier ★",
                "Citation precision": 0.89,
                "Unsupported rate": 0.09,
            },
        ]
    )
    st.dataframe(
        df_h2.style.format({"Citation precision": "{:.0%}", "Unsupported rate": "{:.0%}"}),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "NLI verifier = DeBERTa-v3-MNLI per-claim entailment check. ★ = best in column. Illustrative targets."
    )

    st.markdown("#### RQ-H3 — Where GraphRAG underperforms (hypothesis)")
    st.warning(
        "**Honest reporting:** we expect that on **single-hop** questions, graph "
        "traversal adds noise and flat RAG is as good or better — there is no extra "
        "hop to reward the graph. This is a stated hypothesis (RQ-H3), not yet a "
        "measured result; the full report will report the per-hop-count numbers "
        "either way and test a question-routing layer that picks flat vs. graph by "
        "question type."
    )


# --------------------------------------------------------------------------- #
# Tab 4 — About
# --------------------------------------------------------------------------- #
with tab_about:
    st.markdown(
        """
### About this project

**graphrag-citations** (Project H) tackles two real problems in retrieval-augmented LLM systems:

1. **Multi-hop reasoning failure of flat RAG** — no single chunk contains the answer.
2. **Citation hallucination** — LLMs cite sources that don't actually support their claims.

This project is part of a three-project portfolio:

1. **A+ — finops-agent** — efficient LLM agent for finance / ops
2. **G — sceneiq** — video scene understanding
3. **H — graphrag-citations** (you are here) — multi-hop graph QA with verified citations

Identity: *"I build efficient, grounded, multimodal AI systems for financial and enterprise intelligence."*

#### Four research questions

- **RQ-H1** — Does GraphRAG outperform flat dense RAG on multi-hop QA?
- **RQ-H2** — What fraction of LLM-generated claims are unsupported?
- **RQ-H3** — When *does* GraphRAG underperform? (single-hop questions)
- **RQ-H4** — Reranker contribution to citation precision

Full methodology: [docs/research_questions.md](../docs/research_questions.md).
Build plan: [BUILD_PLAN.md](../BUILD_PLAN.md).

#### Tech stack

NetworkX (Phase 1) / Neo4j (Phase 5) · sentence-transformers · BGE reranker ·
DeBERTa-v3-MNLI verifier · OpenAI / Anthropic / vLLM-hosted Llama 3.1 ·
FastAPI · Streamlit · streamlit-agraph.

#### Datasets

HotpotQA · 2WikiMultiHop · MuSiQue · ALCE · ExpertQA · SEC EDGAR (finance domain).

#### Deploy this online

CPU-only viable through Phase 5. Free-tier deployment at:

- Hugging Face Spaces → [DEPLOYMENT.md](../DEPLOYMENT.md)
- Streamlit Community Cloud → [DEPLOYMENT.md](../DEPLOYMENT.md)

MIT licensed. References in the README.
"""
    )
