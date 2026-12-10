# Chunking retrieval evaluation (documents)

76 questions with evidence; hybrid search + cross-encoder re-ranking (production settings); only the chunking differs.

| strategy | units | avg_unit_tokens | hit@1 | hit@3 | hit@5 | hit@10 | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 | context_precision | context_recall | context_tokens | n_retrieval | n_ranking |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| production_current | 1239 | 99.5 | 0.684 | 0.842 | 0.895 | 0.908 | 0.604 | 0.74 | 0.81 | 0.847 | 0.77 | 0.75 | 0.355 | 0.674 | 491.0 | 5 | 3 |
| fixed_512_15 | 231 | 434.2 | 0.632 | 0.789 | 0.855 | 0.921 | 0.538 | 0.718 | 0.8 | 0.866 | 0.724 | 0.705 | 0.357 | 0.608 | 1083.0 | 2 | 9 |
| fixed_256_0 | 388 | 229.1 | 0.645 | 0.789 | 0.868 | 0.921 | 0.552 | 0.722 | 0.798 | 0.874 | 0.734 | 0.735 | 0.359 | 0.62 | 576.0 | 3 | 7 |
| fixed_512_0 | 212 | 419.3 | 0.724 | 0.789 | 0.842 | 0.882 | 0.635 | 0.727 | 0.798 | 0.848 | 0.772 | 0.758 | 0.347 | 0.592 | 1015.0 | 2 | 10 |
| fixed_256_15 | 436 | 234.8 | 0.632 | 0.763 | 0.855 | 0.921 | 0.553 | 0.682 | 0.791 | 0.874 | 0.724 | 0.702 | 0.331 | 0.577 | 615.0 | 2 | 9 |
| contextual_header | 822 | 191.0 | 0.592 | 0.776 | 0.868 | 0.895 | 0.492 | 0.69 | 0.781 | 0.823 | 0.699 | 0.687 | 0.302 | 0.594 | 360.0 | 5 | 5 |
| fixed_1024_15 | 132 | 732.6 | 0.605 | 0.737 | 0.816 | 0.868 | 0.549 | 0.704 | 0.772 | 0.824 | 0.69 | 0.687 | 0.311 | 0.514 | 1397.0 | 0 | 14 |
| structure_recursive | 810 | 113.3 | 0.539 | 0.763 | 0.855 | 0.882 | 0.456 | 0.671 | 0.761 | 0.804 | 0.66 | 0.646 | 0.308 | 0.582 | 339.0 | 5 | 6 |
| recursive_256_15 | 445 | 215.6 | 0.632 | 0.776 | 0.816 | 0.895 | 0.541 | 0.717 | 0.757 | 0.847 | 0.718 | 0.7 | 0.329 | 0.579 | 572.0 | 3 | 11 |
| structure | 822 | 116.6 | 0.566 | 0.763 | 0.855 | 0.882 | 0.478 | 0.669 | 0.757 | 0.799 | 0.673 | 0.646 | 0.295 | 0.564 | 351.0 | 5 | 6 |
| fixed_1024_0 | 126 | 705.6 | 0.605 | 0.711 | 0.803 | 0.895 | 0.546 | 0.679 | 0.755 | 0.859 | 0.685 | 0.706 | 0.285 | 0.467 | 1408.0 | 0 | 15 |
| semantic_p90 | 638 | 139.3 | 0.553 | 0.737 | 0.829 | 0.908 | 0.477 | 0.661 | 0.752 | 0.842 | 0.668 | 0.67 | 0.3 | 0.562 | 508.0 | 3 | 10 |
| parent_child | 1571 | 59.0 | 0.605 | 0.75 | 0.789 | 0.908 | 0.53 | 0.663 | 0.727 | 0.839 | 0.692 | 0.687 | 0.309 | 0.582 | 512.0 | 4 | 12 |
| sentence_windows_5 | 1292 | 85.1 | 0.566 | 0.789 | 0.829 | 0.868 | 0.431 | 0.654 | 0.711 | 0.784 | 0.675 | 0.637 | 0.321 | 0.554 | 289.0 | 5 | 8 |
| sentence_window_retrieval | 5139 | 16.3 | 0.526 | 0.671 | 0.737 | 0.842 | 0.445 | 0.581 | 0.66 | 0.761 | 0.615 | 0.288 | 0.323 | 0.487 | 290.0 | 3 | 17 |

## Search modes (Recall@5)

| strategy | dense | BM25 | hybrid | hybrid + rerank |
|---|---|---|---|---|
| production_current | 0.731 | 0.675 | 0.76 | 0.81 |
| fixed_512_15 | 0.683 | 0.686 | 0.778 | 0.8 |
| fixed_256_0 | 0.639 | 0.681 | 0.743 | 0.798 |
| fixed_512_0 | 0.616 | 0.692 | 0.737 | 0.798 |
| fixed_256_15 | 0.643 | 0.643 | 0.732 | 0.791 |
| contextual_header | 0.61 | 0.602 | 0.646 | 0.781 |
| fixed_1024_15 | 0.723 | 0.704 | 0.752 | 0.772 |
| structure_recursive | 0.62 | 0.621 | 0.705 | 0.761 |
| recursive_256_15 | 0.664 | 0.66 | 0.765 | 0.757 |
| structure | 0.599 | 0.584 | 0.693 | 0.757 |
| fixed_1024_0 | 0.688 | 0.709 | 0.764 | 0.755 |
| semantic_p90 | 0.635 | 0.683 | 0.724 | 0.752 |
| parent_child | 0.633 | 0.623 | 0.74 | 0.727 |
| sentence_windows_5 | 0.529 | 0.566 | 0.662 | 0.711 |
| sentence_window_retrieval | 0.511 | 0.472 | 0.582 | 0.66 |

## Is the difference bigger than noise? (paired bootstrap, Recall@5, vs production_current)

| strategy | difference | 95% interval | within noise |
|---|---|---|---|
| fixed_512_15 | +0.010 | -0.074 .. +0.099 | yes |
| fixed_256_0 | +0.012 | -0.068 .. +0.090 | yes |
| fixed_512_0 | +0.012 | -0.083 .. +0.107 | yes |
| fixed_256_15 | +0.018 | -0.066 .. +0.101 | yes |
| contextual_header | +0.029 | -0.037 .. +0.096 | yes |
| fixed_1024_15 | +0.037 | -0.061 .. +0.140 | yes |
| structure_recursive | +0.048 | -0.026 .. +0.120 | yes |
| recursive_256_15 | +0.053 | -0.032 .. +0.143 | yes |
| structure | +0.052 | -0.021 .. +0.124 | yes |
| fixed_1024_0 | +0.055 | -0.048 .. +0.158 | yes |
| semantic_p90 | +0.057 | -0.024 .. +0.142 | yes |
| parent_child | +0.083 | +0.021 .. +0.152 | no |
| sentence_windows_5 | +0.098 | +0.018 .. +0.184 | no |
| sentence_window_retrieval | +0.150 | +0.049 .. +0.252 | no |

## Strategies not run

- **contextual_llm_summary**: needs one LLM summary per document (81 documents, ~150k tokens) - the free Groq quota is kept for the generation and judge runs; contextual_header is the no-LLM version
- **proposition**: needs an LLM pass over the whole corpus (~105k input + more output tokens), beyond the free Groq daily quota (200k tokens per model) together with the generation runs
