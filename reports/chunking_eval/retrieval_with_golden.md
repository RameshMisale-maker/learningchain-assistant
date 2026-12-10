# Chunking retrieval evaluation (with_golden)

76 questions with evidence; hybrid search + cross-encoder re-ranking (production settings); only the chunking differs.

| strategy | units | avg_unit_tokens | hit@1 | hit@3 | hit@5 | hit@10 | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 | context_precision | context_recall | context_tokens | n_retrieval | n_ranking |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| production_current | 1239 | 99.5 | 0.618 | 0.776 | 0.855 | 0.908 | 0.555 | 0.694 | 0.779 | 0.835 | 0.718 | 0.714 | 0.311 | 0.63 | 437.0 | 5 | 6 |
| fixed_512_15 | 231 | 434.2 | 0.566 | 0.776 | 0.816 | 0.868 | 0.501 | 0.697 | 0.757 | 0.821 | 0.669 | 0.657 | 0.326 | 0.575 | 890.0 | 2 | 12 |
| fixed_512_0 | 212 | 419.3 | 0.671 | 0.763 | 0.803 | 0.855 | 0.595 | 0.694 | 0.753 | 0.819 | 0.733 | 0.718 | 0.329 | 0.586 | 821.0 | 4 | 11 |
| fixed_256_15 | 436 | 234.8 | 0.579 | 0.711 | 0.816 | 0.882 | 0.518 | 0.64 | 0.752 | 0.842 | 0.674 | 0.662 | 0.31 | 0.57 | 544.0 | 2 | 12 |
| fixed_256_0 | 388 | 229.1 | 0.618 | 0.75 | 0.816 | 0.895 | 0.526 | 0.683 | 0.745 | 0.847 | 0.702 | 0.701 | 0.326 | 0.581 | 520.0 | 4 | 10 |
| structure_recursive | 810 | 113.3 | 0.513 | 0.763 | 0.816 | 0.868 | 0.443 | 0.671 | 0.728 | 0.784 | 0.636 | 0.625 | 0.283 | 0.555 | 327.0 | 5 | 9 |
| contextual_header | 822 | 191.0 | 0.526 | 0.724 | 0.803 | 0.855 | 0.46 | 0.622 | 0.724 | 0.784 | 0.647 | 0.641 | 0.266 | 0.563 | 359.0 | 6 | 9 |
| fixed_1024_15 | 132 | 732.6 | 0.513 | 0.684 | 0.737 | 0.842 | 0.475 | 0.651 | 0.699 | 0.8 | 0.608 | 0.626 | 0.27 | 0.481 | 1109.0 | 1 | 19 |

## Search modes (Recall@5)

| strategy | dense | BM25 | hybrid | hybrid + rerank |
|---|---|---|---|---|
| production_current | 0.684 | 0.636 | 0.736 | 0.779 |
| fixed_512_15 | 0.652 | 0.705 | 0.757 | 0.757 |
| fixed_512_0 | 0.567 | 0.72 | 0.714 | 0.753 |
| fixed_256_15 | 0.62 | 0.674 | 0.714 | 0.752 |
| fixed_256_0 | 0.59 | 0.659 | 0.685 | 0.745 |
| structure_recursive | 0.583 | 0.624 | 0.685 | 0.728 |
| contextual_header | 0.595 | 0.587 | 0.629 | 0.724 |
| fixed_1024_15 | 0.662 | 0.653 | 0.737 | 0.699 |

## Is the difference bigger than noise? (paired bootstrap, Recall@5, vs production_current)

| strategy | difference | 95% interval | within noise |
|---|---|---|---|
| fixed_512_15 | +0.022 | -0.058 .. +0.110 | yes |
| fixed_512_0 | +0.026 | -0.068 .. +0.124 | yes |
| fixed_256_15 | +0.027 | -0.050 .. +0.106 | yes |
| fixed_256_0 | +0.034 | -0.047 .. +0.118 | yes |
| structure_recursive | +0.051 | -0.018 .. +0.120 | yes |
| contextual_header | +0.056 | -0.012 .. +0.131 | yes |
| fixed_1024_15 | +0.080 | -0.023 .. +0.187 | yes |

## Strategies not run

- **contextual_llm_summary**: needs one LLM summary per document (81 documents, ~150k tokens) - the free Groq quota is kept for the generation and judge runs; contextual_header is the no-LLM version
- **proposition**: needs an LLM pass over the whole corpus (~105k input + more output tokens), beyond the free Groq daily quota (200k tokens per model) together with the generation runs
