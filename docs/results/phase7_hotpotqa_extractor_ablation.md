# Phase 7 — HotpotQA extractor ablation

> Controlled, deterministic **n=500** run (seed=0)
> on HotpotQA distractor dev. Raw predictions, citations, graph diagnostics, and sampled
> ids are in [`phase7_hotpotqa_extractor_ablation.json`](phase7_hotpotqa_extractor_ablation.json). No LLM or API calls.

## End-to-end results

| Variant | Accuracy | Recall | Citation precision | Unsupported | Latency ms |
|---|---:|---:|---:|---:|---:|
| **flat_bm25** | 0.584 | 0.864 | 0.221 (500/500 cited) | 0.000 | 0.16 |
| **graphrag_regex** | 0.032 | 0.003 | 0.156 (16/500 cited) | 0.022 | 0.02 |
| **graphrag_title_link** | 0.496 | 0.564 | 0.521 (356/500 cited) | 0.000 | 0.66 |

## Extraction coverage and connectivity

| Extractor | Mean triples | Question anchor rate | Doc provenance coverage | Gold-title node coverage | Gold docs connected | Mean title links |
|---|---:|---:|---:|---:|---:|---:|
| **regex** | 0.21 | 0.032 | 0.019 | 0.005 | 0.000 | 0.00 |
| **title_link** | 16.06 | 0.712 | 1.000 | 1.000 | 0.684 | 6.14 |

`title_link` creates one truthful document anchor per title and cross-document edges only
when one context paragraph explicitly names another paragraph title. Consequently, title-node
coverage is not evidence that the two gold documents are connected; the separate `Gold docs
connected` column measures that stricter condition.

## Paired bootstrap deltas (right minus left)

| Comparison | Citation precision | Substring accuracy | Retrieval recall |
|---|---:|---:|---:|
| graphrag_regex_minus_flat_bm25 | -6.5pp [-22.1, +12.6] | -55.2pp [-59.8, -50.8] | -86.1pp [-88.1, -84.1] |
| graphrag_title_link_minus_flat_bm25 | +30.0pp [+26.4, +33.7] | -8.8pp [-14.2, -3.6] | -30.0pp [-34.0, -26.0] |
| graphrag_title_link_minus_graphrag_regex | +36.5pp [+16.9, +52.3] | +46.4pp [+42.0, +50.8] | +56.1pp [+52.3, +59.8] |

Intervals are paired percentile-bootstrap 95% CIs over the same questions. Citation precision
is conditional on questions where each system emits at least one citation; cited-question counts
are shown in the first table. The deterministic generator emits semantic relation triples for
the regex graph and source evidence spans for title-link provenance edges. Accuracy and recall
remain separate: precise citations on the answered subset do not imply complete evidence retrieval.
