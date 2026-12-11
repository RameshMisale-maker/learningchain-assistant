# Chunking retrieval evaluation (with_golden)

76 questions with evidence; hybrid search + cross-encoder re-ranking (production settings); only the chunking differs.

| strategy | units | avg_unit_tokens | hit@1 | hit@3 | hit@5 | hit@10 | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 | context_precision | context_recall | context_tokens | n_retrieval | n_ranking |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| production_current | 1239 | 99.5 | 0.487 | 0.711 | 0.829 | 0.908 | 0.43 | 0.643 | 0.754 | 0.835 | 0.636 | 0.655 | 0.287 | 0.618 | 425.0 | 5 | 8 |
| structure_recursive_header | 810 | 140.6 | 0.474 | 0.724 | 0.816 | 0.882 | 0.411 | 0.651 | 0.75 | 0.824 | 0.62 | 0.645 | 0.288 | 0.618 | 345.0 | 4 | 10 |
| fixed_512_0 | 212 | 419.3 | 0.474 | 0.737 | 0.776 | 0.855 | 0.411 | 0.668 | 0.727 | 0.819 | 0.613 | 0.632 | 0.3 | 0.573 | 746.0 | 4 | 13 |
| fixed_256_15 | 436 | 234.8 | 0.461 | 0.658 | 0.789 | 0.882 | 0.413 | 0.588 | 0.726 | 0.829 | 0.596 | 0.602 | 0.291 | 0.557 | 518.0 | 2 | 14 |
| contextual_header | 822 | 191.0 | 0.408 | 0.684 | 0.789 | 0.855 | 0.355 | 0.599 | 0.706 | 0.777 | 0.575 | 0.591 | 0.255 | 0.559 | 361.0 | 6 | 10 |
| fixed_512_15 | 231 | 434.2 | 0.408 | 0.711 | 0.763 | 0.855 | 0.357 | 0.625 | 0.705 | 0.808 | 0.568 | 0.581 | 0.289 | 0.536 | 787.0 | 2 | 16 |
| fixed_256_0 | 388 | 229.1 | 0.434 | 0.697 | 0.763 | 0.895 | 0.355 | 0.63 | 0.699 | 0.847 | 0.587 | 0.617 | 0.299 | 0.555 | 498.0 | 4 | 14 |
| structure_recursive | 810 | 113.3 | 0.421 | 0.75 | 0.776 | 0.868 | 0.357 | 0.664 | 0.689 | 0.778 | 0.576 | 0.581 | 0.264 | 0.542 | 330.0 | 5 | 12 |
| fixed_1024_15 | 132 | 732.6 | 0.329 | 0.618 | 0.697 | 0.829 | 0.297 | 0.579 | 0.66 | 0.793 | 0.486 | 0.532 | 0.233 | 0.455 | 919.0 | 1 | 22 |

## Search modes (Recall@5)

| strategy | dense | BM25 | hybrid | hybrid + rerank |
|---|---|---|---|---|
| production_current | 0.63 | 0.618 | 0.716 | 0.754 |
| structure_recursive_header | 0.625 | 0.634 | 0.707 | 0.75 |
| fixed_512_0 | 0.554 | 0.654 | 0.674 | 0.727 |
| fixed_256_15 | 0.569 | 0.635 | 0.622 | 0.726 |
| contextual_header | 0.57 | 0.587 | 0.597 | 0.706 |
| fixed_512_15 | 0.617 | 0.678 | 0.718 | 0.705 |
| fixed_256_0 | 0.531 | 0.633 | 0.62 | 0.699 |
| structure_recursive | 0.578 | 0.578 | 0.668 | 0.689 |
| fixed_1024_15 | 0.583 | 0.653 | 0.71 | 0.66 |

## Is the difference bigger than noise? (paired bootstrap, Recall@5, vs production_current)

| strategy | difference | 95% interval | within noise |
|---|---|---|---|
| structure_recursive_header | +0.005 | -0.043 .. +0.054 | yes |
| fixed_512_0 | +0.028 | -0.073 .. +0.128 | yes |
| fixed_256_15 | +0.029 | -0.057 .. +0.119 | yes |
| contextual_header | +0.048 | -0.023 .. +0.121 | yes |
| fixed_512_15 | +0.050 | -0.049 .. +0.151 | yes |
| fixed_256_0 | +0.055 | -0.025 .. +0.143 | yes |
| structure_recursive | +0.065 | -0.002 .. +0.135 | yes |
| fixed_1024_15 | +0.095 | -0.018 .. +0.204 | yes |

## Strategies not run

- **contextual_llm_summary**: needs one LLM summary per document (81 documents, ~150k tokens) - the free Groq quota is kept for the generation and judge runs; contextual_header is the no-LLM version
- **proposition**: needs an LLM pass over the whole corpus (~105k input + more output tokens), beyond the free Groq daily quota (200k tokens per model) together with the generation runs
