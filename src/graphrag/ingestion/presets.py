"""Curated preset corpora for the demo.

Realistic-style language describing the 2024–2026 semiconductor supply chain.
All synthetic — no proprietary text. Used to seed the dashboard so the demo
shows multi-hop questions against a non-trivial graph immediately.
"""

from __future__ import annotations

from collections.abc import Sequence

from graphrag.ingestion.loader import Document

SEMICONDUCTOR_CORPUS: Sequence[Document] = (
    Document(
        doc_id="aapl_10k_2024",
        text=(
            "Apple Inc. depends on TSMC for advanced silicon manufacturing across its "
            "iPhone and Mac product lines. Apple Inc. acquired Beats Electronics in a "
            "prior fiscal year, expanding its audio hardware portfolio. Apple is also "
            "a customer of Samsung Electronics for OLED displays."
        ),
    ),
    Document(
        doc_id="nvda_q3_call_2025",
        text=(
            "NVIDIA Corp. depends on TSMC for GPU production at the leading process "
            "nodes used in the Blackwell platform. NVIDIA Corp. depends on SK hynix "
            "for high-bandwidth memory. ASML Holding is a supplier to TSMC. NVIDIA "
            "Corp. acquired Mellanox Technologies in an earlier fiscal year."
        ),
    ),
    Document(
        doc_id="amd_10k_2024",
        text=(
            "AMD depends on TSMC for advanced packaging and silicon manufacturing of "
            "EPYC, Ryzen, and Instinct accelerator products. AMD acquired Xilinx and "
            "Pensando in prior fiscal years to broaden its data-center portfolio."
        ),
    ),
    Document(
        doc_id="qcom_news_2026",
        text=(
            "Qualcomm Incorporated depends on TSMC for next-generation Snapdragon "
            "chipsets. Qualcomm Incorporated also relies on Samsung Electronics as a "
            "secondary foundry partner for select tiers. Applied Materials supplies "
            "deposition equipment to Samsung Electronics."
        ),
    ),
    Document(
        doc_id="tsmc_supplier_brief",
        text=(
            "ASML Holding is the supplier to TSMC for extreme-ultraviolet (EUV) "
            "lithography systems. Applied Materials is a supplier to TSMC for "
            "deposition and etch equipment. Tokyo Electron is also a supplier to TSMC."
        ),
    ),
    Document(
        doc_id="samsung_announcement",
        text=(
            "Samsung Electronics announced a multi-year wafer-fabrication agreement "
            "with Tesla. Samsung Electronics is a supplier to Apple for OLED "
            "displays. ASML Holding is a supplier to Samsung Electronics for advanced "
            "lithography tools."
        ),
    ),
    Document(
        doc_id="intc_news",
        text=(
            "Intel Corporation depends on ASML Holding for advanced lithography "
            "equipment used in Intel 18A. Intel Corporation acquired Mobileye in a "
            "prior fiscal year and remains a majority shareholder following its IPO."
        ),
    ),
    Document(
        doc_id="meta_news_2026",
        text=(
            "Meta Platforms depends on TSMC for custom AI accelerators and on NVIDIA "
            "Corp. for GPU clusters that train its frontier models. Meta Platforms "
            "acquired CTRL-labs in a prior year to expand its neural-interface team."
        ),
    ),
)


SAMPLE_QUESTIONS = [
    "Which companies depend on TSMC?",
    "Who supplies TSMC?",
    "Which companies have Samsung Electronics as a supplier or partner?",
    "Which companies depend on ASML Holding?",
    "Which companies has Intel Corporation acquired?",
    "Which companies depend on NVIDIA Corp.?",
]
