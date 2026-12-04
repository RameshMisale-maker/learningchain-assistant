# Sapphirus Assistant - Evaluation Report

Generated: 2026-12-04T06:11:00+00:00  
K = 5  
Configuration: llm=openai/gpt-oss-120b, embedding=sentence_transformers:BAAI/bge-small-en-v1.5, reranker=cross_encoder, vector_store=chroma

> Knowledge: Combined assistant: Sapphirus Systems company information (services, products, offices, careers) and LearningChain product help. The test set is small,
> so treat these numbers as indicative and grow it with real user questions over time.

## Metrics by knowledge base

| Metric | overall | company | products | faq_exact | faq_paraphrase | multi_part | multi_article | comparison | exact_detail | conflict | ambiguous | missing_answer | misleading | out_of_scope |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| questions | 183 | 18 | 20 | 18 | 18 | 4 | 3 | 2 | 6 | 1 | 3 | 5 | 5 | 14 |
| routing_accuracy | 0.995 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 | 1.000 | 1.000 |
| recall_at_k | 0.969 | 1.000 | 1.000 | 0.778 | 0.944 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a | 1.000 | n/a |
| precision_at_k | 0.743 | 0.611 | 0.720 | 0.778 | 0.400 | 0.850 | 0.733 | 0.600 | 0.467 | 0.400 | 1.000 | n/a | 0.480 | n/a |
| precision_at_k_labels | 0.654 | 0.378 | 0.490 | 0.722 | 0.389 | 0.600 | 0.733 | 0.600 | 0.400 | 0.400 | 1.000 | n/a | 0.240 | n/a |
| precision_sent | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| mrr | 0.904 | 0.926 | 0.850 | 0.778 | 0.775 | 0.875 | 0.833 | 0.667 | 1.000 | 1.000 | 1.000 | n/a | 0.800 | n/a |
| ndcg_at_k | 0.918 | 0.921 | 0.900 | 0.778 | 0.812 | 0.940 | 0.898 | 0.750 | 0.981 | 0.920 | 1.000 | n/a | 0.881 | n/a |
| context_precision | 0.895 | 0.870 | 0.861 | 0.778 | 0.761 | 0.920 | 0.861 | 0.667 | 0.956 | 0.833 | 1.000 | n/a | 0.834 | n/a |
| context_recall | 0.960 | 1.000 | 0.975 | 0.778 | 0.944 | 0.875 | 1.000 | 0.750 | 1.000 | 1.000 | n/a | n/a | 1.000 | n/a |
| faithfulness | 0.997 | 1.000 | 0.988 | 1.000 | 1.000 | 1.000 | 1.000 | 0.848 | 1.000 | 1.000 | n/a | n/a | 1.000 | n/a |
| answer_relevancy | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| answer_relevancy_embedding | 0.759 | 0.731 | 0.806 | 0.784 | 0.817 | 0.832 | 0.823 | 0.860 | 0.796 | 0.807 | n/a | n/a | 0.780 | n/a |
| relevancy_unscored | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| correctness | 0.845 | 0.871 | 0.763 | 0.781 | 0.441 | 0.901 | 0.706 | 0.824 | 0.629 | 0.064 | n/a | 1.000 | 0.886 | 1.000 |
| hallucination_rate | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| unanswered_rate | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | n/a |
| out_of_scope_refusal_rate | 1.000 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 1.000 | n/a | 1.000 |
| retrieval_failures | 5 | 0 | 0 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| golden_direct_answers | 85 | 0 | 6 | 18 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| latency_p50_ms | 535.200 | 4815.150 | 2913.900 | 269.500 | 4146.150 | 10088.400 | 5984.200 | 5804.200 | 3124.550 | 3011.400 | 1791.600 | 11410.600 | 5269.400 | 532.900 |
| latency_p95_ms | 22678.110 | 23086.030 | 26940.755 | 470.560 | 24608.710 | 25157.805 | 6372.550 | 6420.070 | 20800.575 | 3011.400 | 3119.100 | 20221.260 | 23640.220 | 8457.330 |
| avg_prompt_tokens | 1583.607 | 3177.056 | 2399.850 | 0.000 | 2779.556 | 3476.500 | 3698.667 | 3616.500 | 3743.667 | 4017.000 | 0.000 | 3747.800 | 3956.800 | 434.857 |
| avg_completion_tokens | 60.191 | 91.444 | 107.150 | 0.000 | 85.500 | 114.750 | 263.667 | 298.000 | 111.833 | 163.000 | 0.000 | 177.600 | 173.000 | 17.929 |
| avg_cost_usd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| total_cost_usd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Confusion matrices

### 1. Destination: where the question should go vs. where it went

Rows = expected, columns = actual. `refuse` = out of scope, access denied, not in knowledge base or clarification. The diagonal is correct.

| Expected \ Actual | company | products | refuse | Total |
|---|---|---|---|---|
| **company** | **20** | 0 | 0 | 20 |
| **products** | 2 | **139** | 0 | 141 |
| **refuse** | 0 | 0 | **22** | 22 |
| **Total** | 22 | 139 | 22 | 183 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| company | 0.909 | 1.000 | 0.952 | 20 |
| products | 1.000 | 0.986 | 0.993 | 141 |
| refuse | 1.000 | 1.000 | 1.000 | 22 |

Accuracy **0.989** · Macro F1 **0.982** · Weighted F1 **0.989**

### 2. Answer vs. refuse decision

Positive = the bot answered.

| | Bot answered | Bot refused |
|---|---|---|
| **Should answer** | TP = 161 | FN = 0 (missed answer) |
| **Should refuse** | FP = 0 (answered when it shouldn't) | TN = 22 |

Precision **1.000** · Recall **1.000** · F1 **1.000** · Accuracy **1.000** · Specificity (correct refusals) **1.000**


## Metric definitions

- **Recall@K**: question has at least one relevant source in the top K retrieved chunks.
- **Precision@K**: share of the top K chunks that are relevant: they match a label OR state the expected key facts. **precision_at_k_labels** = label matches only (the definition before 3 Dec 2026). Fixed K counts empty slots against questions whose answer exists in only 1-2 passages.
- **precision_sent**: share of the passages actually given to the model (or the approved answer returned) that are relevant. Since 4 Dec 2026 passages scoring below 0.4 x the best re-rank score are not sent, so this can differ from precision@K.
- **MRR**: 1 / rank of the first relevant chunk. **NDCG@K**: rank-discounted relevance.
- **Context precision**: RAGAS-style average precision of relevant chunks in the ranked context.
- **Context recall**: share of expected key facts present in the retrieved context.
- **Faithfulness**: share of answer sentences supported by the sources (lexical grounding check; numbers must match).
- **Answer relevancy** (since 4 Dec 2026): the LLM writes the question the answer replies to; score = embedding similarity of that question with the real one (RAGAS method). **answer_relevancy_embedding** = question-vs-answer similarity (the definition before 4 Dec 2026).
- **Correctness**: 0.8 x key-fact coverage + 0.2 x token F1 vs. expected answer (out-of-scope: 1 if correctly refused).
- **Hallucination rate**: answered questions with unsupported numbers or faithfulness < 0.5.
- **Unanswered rate**: in-scope questions that were refused / clarified.

## Failures and issues

| ID | Question | Expected KB | Routed | Type | Correctness |
|---|---|---|---|---|---|
| C05 | In which city is your headquarters? | company | company | generated | 0.440 |
| P01 | What makes LearningChain certificates tamper-proof? | products | products | generated | 0.019 |
| P02 | Why should a university pick LearningChain? | products | products | generated | 0.000 |
| P03 | How does LearningChain fit into a university's process? | products | company|products | generated | 0.430 |
| F01x | What is LearningChain? | products | products | golden_direct | 0.072 |
| F01p | Can you describe the LearningChain product? | products | products | generated | 0.070 |
| F03x | Why do we need LearningChain? | products | products | golden_direct | 0.033 |
| F03p | What is the purpose of LearningChain for colleges? | products | products | generated | 0.088 |
| F04p | How does blockchain stop someone from altering my certificates? | products | company|products | generated | 0.084 |
| F05p | On which cloud platform is LearningChain data kept? | products | company|products | generated | 0.125 |
| F10p | Why is verifying with LearningChain quicker than manual checks? | products | products | generated | 0.133 |
| F11p | What document format can I upload to LearningChain? | products | products | generated | 0.133 |
| F12p | For how many years is blockchain data valid in LearningChain? | products | company|products | generated | 0.143 |
| F13x | Can we integrate LearningChain with other existing applications? | products | company|products | golden_direct | 0.053 |
| F13p | Is integration with our existing software possible? | products | company|products | generated | 0.057 |
| F15x | What is the difference between LearningChain and DigiLocker? | products | products | golden_direct | 0.043 |
| F15p | Compare DigiLocker with LearningChain | products | products | generated | 0.047 |
| F16p | How do students receive and share their certificates? | products | products | generated | 0.145 |
| F18p | Are there recurring charges to keep certificates on the blockchain? | products | products | generated | 0.150 |
| MA2 | What are the two ways to change a LearningChain password - when I know | products | products | generated | 0.432 |
| ED3 | How many steps does a verifier complete to verify a student certificat | products | products | generated | 0.067 |
| ED5 | What happens to a certificate after it is revoked? | products | products | generated | 0.150 |
| CF1 | What are the LearningChain password rules? | products | products | generated | 0.064 |
| AM1 | How do I configure it? | products | nan | clarification | n/a |
| AQ-007p | Which items are under the Reports menu? | products | products | generated | 0.080 |
