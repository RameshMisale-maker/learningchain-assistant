# Sapphirus Assistant - Evaluation Report

Generated: 2026-12-03T09:16:24+00:00  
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
| mrr | 0.905 | 0.935 | 0.850 | 0.778 | 0.775 | 0.875 | 0.833 | 0.667 | 1.000 | 1.000 | 1.000 | n/a | 0.800 | n/a |
| ndcg_at_k | 0.919 | 0.928 | 0.900 | 0.778 | 0.809 | 0.940 | 0.898 | 0.750 | 0.981 | 0.920 | 1.000 | n/a | 0.881 | n/a |
| context_precision | 0.895 | 0.879 | 0.861 | 0.778 | 0.756 | 0.920 | 0.861 | 0.667 | 0.956 | 0.833 | 1.000 | n/a | 0.834 | n/a |
| context_recall | 0.960 | 1.000 | 0.975 | 0.778 | 0.944 | 0.875 | 1.000 | 0.750 | 1.000 | 1.000 | n/a | n/a | 1.000 | n/a |
| faithfulness | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.967 | 1.000 | 1.000 | 1.000 | n/a | n/a | 1.000 | n/a |
| answer_relevancy | 0.749 | 0.739 | 0.802 | 0.784 | 0.826 | 0.844 | 0.814 | 0.849 | 0.696 | 0.811 | n/a | n/a | 0.714 | n/a |
| correctness | 0.840 | 0.834 | 0.761 | 0.781 | 0.486 | 0.919 | 0.705 | 0.837 | 0.611 | 0.064 | n/a | 1.000 | 0.705 | 1.000 |
| hallucination_rate | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| unanswered_rate | 0.018 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 | 0.000 | 0.000 | 0.000 | 0.200 | n/a |
| out_of_scope_refusal_rate | 1.000 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 1.000 | n/a | 1.000 |
| retrieval_failures | 5 | 0 | 0 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| golden_direct_answers | 85 | 0 | 6 | 18 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| latency_p50_ms | 548.000 | 3273.100 | 1458.550 | 265.300 | 4550.750 | 8861.450 | 5687.000 | 9294.350 | 9078.950 | 32312.200 | 407.600 | 9102.900 | 4701.800 | 579.100 |
| latency_p95_ms | 25322.300 | 25999.355 | 151860.135 | 502.380 | 22780.025 | 24019.685 | 7226.990 | 11207.525 | 19713.125 | 32312.200 | 688.850 | 28890.740 | 28100.120 | 11879.450 |
| avg_prompt_tokens | 1545.689 | 3165.833 | 2412.150 | 0.000 | 2786.833 | 3476.500 | 3698.667 | 3616.500 | 3152.167 | 4017.000 | 0.000 | 3034.800 | 3956.800 | 434.857 |
| avg_completion_tokens | 56.623 | 96.111 | 104.100 | 0.000 | 86.833 | 102.750 | 286.333 | 245.500 | 90.833 | 153.000 | 0.000 | 152.400 | 111.400 | 16.714 |
| avg_cost_usd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| total_cost_usd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Confusion matrices

### 1. Destination: where the question should go vs. where it went

Rows = expected, columns = actual. `refuse` = out of scope, access denied, not in knowledge base or clarification. The diagonal is correct.

| Expected \ Actual | company | products | refuse | Total |
|---|---|---|---|---|
| **company** | **19** | 0 | 1 | 20 |
| **products** | 2 | **137** | 2 | 141 |
| **refuse** | 0 | 0 | **22** | 22 |
| **Total** | 21 | 137 | 25 | 183 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| company | 0.905 | 0.950 | 0.927 | 20 |
| products | 1.000 | 0.972 | 0.986 | 141 |
| refuse | 0.880 | 1.000 | 0.936 | 22 |

Accuracy **0.973** · Macro F1 **0.950** · Weighted F1 **0.973**

### 2. Answer vs. refuse decision

Positive = the bot answered.

| | Bot answered | Bot refused |
|---|---|---|
| **Should answer** | TP = 158 | FN = 3 (missed answer) |
| **Should refuse** | FP = 0 (answered when it shouldn't) | TN = 22 |

Precision **1.000** · Recall **0.981** · F1 **0.991** · Accuracy **0.984** · Specificity (correct refusals) **1.000**


## Metric definitions

- **Recall@K**: question has at least one relevant source in the top K retrieved chunks.
- **Precision@K**: share of the top K chunks that are relevant: they match a label OR state the expected key facts. **precision_at_k_labels** = label matches only (the definition before 3 Dec 2026).
- **MRR**: 1 / rank of the first relevant chunk. **NDCG@K**: rank-discounted relevance.
- **Context precision**: RAGAS-style average precision of relevant chunks in the ranked context.
- **Context recall**: share of expected key facts present in the retrieved context.
- **Faithfulness**: share of answer sentences supported by the sources (lexical grounding check; numbers must match).
- **Answer relevancy**: embedding similarity between question and answer.
- **Correctness**: 0.8 x key-fact coverage + 0.2 x token F1 vs. expected answer (out-of-scope: 1 if correctly refused).
- **Hallucination rate**: answered questions with unsupported numbers or faithfulness < 0.5.
- **Unanswered rate**: in-scope questions that were refused / clarified.

## Failures and issues

| ID | Question | Expected KB | Routed | Type | Correctness |
|---|---|---|---|---|---|
| C05 | In which city is your headquarters? | company | company | generated | 0.440 |
| C16 | Where can I see current job openings? | company | company | generated | 0.031 |
| P01 | What makes LearningChain certificates tamper-proof? | products | products | generated | 0.020 |
| P02 | Why should a university pick LearningChain? | products | products | generated | 0.000 |
| P03 | How does LearningChain fit into a university's process? | products | company|products | generated | 0.436 |
| F01x | What is LearningChain? | products | products | golden_direct | 0.072 |
| F01p | Can you describe the LearningChain product? | products | products | generated | 0.070 |
| F03x | Why do we need LearningChain? | products | products | golden_direct | 0.033 |
| F03p | What is the purpose of LearningChain for colleges? | products | products | generated | 0.085 |
| F04p | How does blockchain stop someone from altering my certificates? | products | company|products | generated | 0.083 |
| F05p | On which cloud platform is LearningChain data kept? | products | company|products | generated | 0.125 |
| F07p | Why can't a LearningChain QR code be faked like an ordinary one? | products | products | generated | 0.083 |
| F10p | Why is verifying with LearningChain quicker than manual checks? | products | products | generated | 0.113 |
| F12p | For how many years is blockchain data valid in LearningChain? | products | company|products | generated | 0.143 |
| F13x | Can we integrate LearningChain with other existing applications? | products | company|products | golden_direct | 0.053 |
| F13p | Is integration with our existing software possible? | products | company|products | generated | 0.040 |
| F15x | What is the difference between LearningChain and DigiLocker? | products | products | golden_direct | 0.043 |
| F15p | Compare DigiLocker with LearningChain | products | products | generated | 0.031 |
| F18p | Are there recurring charges to keep certificates on the blockchain? | products | products | generated | 0.150 |
| MA2 | What are the two ways to change a LearningChain password - when I know | products | products | generated | 0.432 |
| ED3 | How many steps does a verifier complete to verify a student certificat | products | products | refusal | 0.000 |
| ED5 | What happens to a certificate after it is revoked? | products | products | generated | 0.150 |
| CF1 | What are the LearningChain password rules? | products | products | generated | 0.064 |
| AM1 | How do I configure it? | products |  | clarification | n/a |
| ML5 | Which of Sapphirus's offices in Bangalore handles LearningChain suppor | company | company | refusal | 0.000 |
| AQ-015p | In how many ways can an admin approve records? | products | company|products | refusal | 0.000 |
