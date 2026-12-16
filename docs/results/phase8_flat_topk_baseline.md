# Phase 8 — flat top-k citation baseline

> Archived run from September 12, 2026. The generator is outside this checkout.
> n=500, seed=0. Raw rows in [`phase8_flat_topk_baseline.json`](phase8_flat_topk_baseline.json).

Each question has two gold paragraphs. For m distinct citations, precision is at most min(2, m) / m. The retriever sometimes returns fewer than k documents.

The raw JSON retains a substring diagnostic. The question itself contained the answer in 52 of 500 examples, so the tables omit that metric.

## Aggregates

| Variant | Recall | Citation precision |
|---|---:|---:|
| **flat_top1** | 0.356 | 0.712 (500/500 cited) |
| **flat_top2** | 0.529 | 0.529 (500/500 cited) |
| **flat_top3** | 0.612 | 0.409 (500/500 cited) |
| **flat_top8** | 0.864 | 0.221 (500/500 cited) |
| **graphrag_title_link** | 0.564 | 0.521 (356/500 cited) |
| **router_title_link_flat_top1** | 0.663 | 0.569 (500/500 cited) |
| **router_title_link_flat_top2** | 0.717 | 0.524 (500/500 cited) |
| **router_title_link_flat_top3** | 0.743 | 0.490 (500/500 cited) |
| **router_title_link_flat_top8** | 0.808 | 0.432 (500/500 cited) |

## Paired bootstrap differences (first named variant minus second)

| Comparison | Citation precision | Retrieval recall |
|---|---:|---:|
| graphrag_title_link_minus_flat_top1 | -19.1pp [-24.1, -14.0] | +20.8pp [+16.7, +24.9] |
| graphrag_title_link_minus_flat_top2 | -0.8pp [-5.0, +3.4] | +3.5pp [-1.1, +8.1] |
| graphrag_title_link_minus_flat_top3 | +11.2pp [+7.4, +14.9] | -4.8pp [-9.4, -0.3] |
| graphrag_title_link_minus_flat_top8 | +30.0pp [+26.4, +33.7] | -30.0pp [-34.1, -25.9] |
| router_title_link_flat_top1_minus_flat_top1 | -14.3pp [-18.2, -10.4] | +30.7pp [+27.7, +33.8] |
| router_title_link_flat_top2_minus_flat_top2 | -0.5pp [-3.6, +2.6] | +18.8pp [+15.8, +21.9] |
| router_title_link_flat_top3_minus_flat_top3 | +8.1pp [+5.4, +10.9] | +13.1pp [+10.2, +16.1] |
| router_title_link_flat_top8_minus_flat_top8 | +21.1pp [+18.3, +24.0] | -5.6pp [-8.0, -3.1] |

Citation precision is conditional on questions with at least one citation
(`graphrag_title_link` cites on 356/500, every flat and router variant on 500/500).
