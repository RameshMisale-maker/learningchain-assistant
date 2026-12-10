# Chunking retrieval evaluation (structure_check)

76 questions with evidence; hybrid search + cross-encoder re-ranking (production settings); only the chunking differs.

| strategy | units | avg_unit_tokens | hit@1 | hit@3 | hit@5 | hit@10 | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 | context_precision | context_recall | context_tokens | n_retrieval | n_ranking |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| structure_recursive_header | 810 | 140.6 | 0.658 | 0.803 | 0.895 | 0.921 | 0.569 | 0.722 | 0.825 | 0.868 | 0.747 | 0.743 | 0.329 | 0.635 | 344.0 | 3 | 5 |
| production_current | 1239 | 99.5 | 0.684 | 0.842 | 0.895 | 0.908 | 0.604 | 0.74 | 0.81 | 0.847 | 0.77 | 0.75 | 0.355 | 0.674 | 491.0 | 5 | 3 |
| structure_header | 822 | 140.2 | 0.645 | 0.803 | 0.895 | 0.921 | 0.565 | 0.722 | 0.799 | 0.851 | 0.738 | 0.724 | 0.342 | 0.641 | 364.0 | 3 | 5 |

## Search modes (Recall@5)

| strategy | dense | BM25 | hybrid | hybrid + rerank |
|---|---|---|---|---|
| structure_recursive_header | 0.705 | 0.669 | 0.754 | 0.825 |
| production_current | 0.731 | 0.675 | 0.76 | 0.81 |
| structure_header | 0.684 | 0.641 | 0.715 | 0.799 |

## Is the difference bigger than noise? (paired bootstrap, Recall@5, vs structure_recursive_header)

| strategy | difference | 95% interval | within noise |
|---|---|---|---|
| production_current | +0.016 | -0.034 .. +0.070 | yes |
| structure_header | +0.027 | -0.026 .. +0.083 | yes |

## Strategies not run

- **contextual_llm_summary**: needs one LLM summary per document (81 documents, ~150k tokens) - the free Groq quota is kept for the generation and judge runs; contextual_header is the no-LLM version
- **proposition**: needs an LLM pass over the whole corpus (~105k input + more output tokens), beyond the free Groq daily quota (200k tokens per model) together with the generation runs
