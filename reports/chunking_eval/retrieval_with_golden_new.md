# Chunking retrieval evaluation (with_golden_new)

76 questions with evidence; hybrid search + cross-encoder re-ranking (production settings); only the chunking differs.

| strategy | units | avg_unit_tokens | hit@1 | hit@3 | hit@5 | hit@10 | recall@1 | recall@3 | recall@5 | recall@10 | mrr | ndcg@10 | context_precision | context_recall | context_tokens | n_retrieval | n_ranking |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| structure_recursive_header | 810 | 140.6 | 0.605 | 0.776 | 0.829 | 0.882 | 0.536 | 0.695 | 0.763 | 0.824 | 0.704 | 0.705 | 0.305 | 0.618 | 346.0 | 4 | 9 |

## Search modes (Recall@5)

| strategy | dense | BM25 | hybrid | hybrid + rerank |
|---|---|---|---|---|
| structure_recursive_header | 0.664 | 0.634 | 0.738 | 0.763 |

## Strategies not run

- **contextual_llm_summary**: needs one LLM summary per document (81 documents, ~150k tokens) - the free Groq quota is kept for the generation and judge runs; contextual_header is the no-LLM version
- **proposition**: needs an LLM pass over the whole corpus (~105k input + more output tokens), beyond the free Groq daily quota (200k tokens per model) together with the generation runs
