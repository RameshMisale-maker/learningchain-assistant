# Sapphirus Assistant - Evaluation Report

Generated: 2026-12-09T05:45:11+00:00  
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
| precision_at_k | 0.747 | 0.611 | 0.720 | 0.778 | 0.422 | 0.850 | 0.733 | 0.600 | 0.467 | 0.400 | 1.000 | n/a | 0.520 | n/a |
| precision_at_k_labels | 0.657 | 0.378 | 0.490 | 0.722 | 0.411 | 0.600 | 0.733 | 0.600 | 0.400 | 0.400 | 1.000 | n/a | 0.240 | n/a |
| precision_sent | 0.808 | 0.863 | 0.740 | 0.778 | 0.480 | 0.950 | 0.689 | 0.583 | 0.522 | 0.400 | 1.000 | n/a | 0.507 | n/a |
| mrr | 0.904 | 0.926 | 0.850 | 0.778 | 0.775 | 0.875 | 0.833 | 0.667 | 1.000 | 1.000 | 1.000 | n/a | 0.800 | n/a |
| ndcg_at_k | 0.917 | 0.925 | 0.900 | 0.778 | 0.805 | 0.940 | 0.898 | 0.750 | 0.981 | 0.920 | 1.000 | n/a | 0.857 | n/a |
| context_precision | 0.893 | 0.879 | 0.861 | 0.778 | 0.747 | 0.920 | 0.861 | 0.667 | 0.956 | 0.833 | 1.000 | n/a | 0.784 | n/a |
| context_recall | 0.960 | 1.000 | 0.975 | 0.778 | 0.944 | 0.875 | 1.000 | 0.750 | 1.000 | 1.000 | n/a | n/a | 1.000 | n/a |
| faithfulness | 0.998 | 1.000 | 0.986 | 1.000 | 0.995 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a | n/a | 1.000 | n/a |
| answer_relevancy | 0.756 | 0.780 | 0.842 | 0.847 | 0.886 | n/a | 0.000 | n/a | 0.000 | n/a | n/a | n/a | n/a | n/a |
| answer_relevancy_embedding | 0.737 | 0.728 | 0.805 | 0.784 | 0.814 | 0.835 | 0.521 | 0.729 | 0.628 | 0.626 | n/a | n/a | 0.781 | n/a |
| relevancy_unscored | 69 | 15 | 14 | 0 | 13 | 4 | 2 | 2 | 5 | 1 | 0 | 0 | 5 | 0 |
| correctness | 0.855 | 0.877 | 0.762 | 0.781 | 0.531 | 0.797 | 0.557 | 0.617 | 0.707 | 0.872 | n/a | 1.000 | 0.853 | 1.000 |
| hallucination_rate | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| unanswered_rate | 0.012 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.333 | 0.000 | 0.167 | 0.000 | 0.000 | 0.000 | 0.000 | n/a |
| out_of_scope_refusal_rate | 1.000 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 1.000 | n/a | 1.000 |
| retrieval_failures | 5 | 0 | 0 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| golden_direct_answers | 85 | 0 | 6 | 18 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| latency_p50_ms | 1436.800 | 4495.050 | 3013.250 | 288.900 | 4759.450 | 10179.600 | 5972.600 | 5295.600 | 2447.800 | 2084.800 | 1855.800 | 2489.500 | 4597.700 | 102.450 |
| latency_p95_ms | 22094.840 | 25083.315 | 25210.880 | 538.485 | 23401.460 | 25185.680 | 9319.880 | 5877.180 | 3612.925 | 2084.800 | 3069.540 | 6760.440 | 5369.240 | 2924.250 |
| avg_prompt_tokens | 925.186 | 3251.833 | 2473.350 | 0.000 | 2786.222 | 2659.750 | 88.333 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 18.071 |
| avg_completion_tokens | 31.803 | 94.278 | 102.400 | 0.000 | 91.111 | 77.000 | 20.333 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 4.714 |
| avg_cost_usd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| total_cost_usd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Confusion matrices

### 1. Destination: where the question should go vs. where it went

Rows = expected, columns = actual. `refuse` = out of scope, access denied, not in knowledge base or clarification. The diagonal is correct.

| Expected \ Actual | company | products | refuse | Total |
|---|---|---|---|---|
| **company** | **20** | 0 | 0 | 20 |
| **products** | 1 | **138** | 2 | 141 |
| **refuse** | 0 | 0 | **22** | 22 |
| **Total** | 21 | 138 | 24 | 183 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| company | 0.952 | 1.000 | 0.976 | 20 |
| products | 1.000 | 0.979 | 0.989 | 141 |
| refuse | 0.917 | 1.000 | 0.957 | 22 |

Accuracy **0.984** · Macro F1 **0.974** · Weighted F1 **0.984**

### 2. Answer vs. refuse decision

Positive = the bot answered.

| | Bot answered | Bot refused |
|---|---|---|
| **Should answer** | TP = 159 | FN = 2 (missed answer) |
| **Should refuse** | FP = 0 (answered when it shouldn't) | TN = 22 |

Precision **1.000** · Recall **0.988** · F1 **0.994** · Accuracy **0.989** · Specificity (correct refusals) **1.000**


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
| C05 | In which city is your headquarters? | company | company | generated | 0.436 |
| P01 | What makes LearningChain certificates tamper-proof? | products | products | generated | 0.028 |
| P02 | Why should a university pick LearningChain? | products | products | generated | 0.000 |
| P03 | How does LearningChain fit into a university's process? | products | company|products | generated | 0.440 |
| F01x | What is LearningChain? | products | products | golden_direct | 0.072 |
| F01p | Can you describe the LearningChain product? | products | products | generated | 0.068 |
| F03x | Why do we need LearningChain? | products | products | golden_direct | 0.033 |
| F03p | What is the purpose of LearningChain for colleges? | products | products | generated | 0.085 |
| F04p | How does blockchain stop someone from altering my certificates? | products | company|products | generated | 0.079 |
| F05p | On which cloud platform is LearningChain data kept? | products | company|products | generated | 0.125 |
| F07p | Why can't a LearningChain QR code be faked like an ordinary one? | products | products | generated | 0.090 |
| F10p | Why is verifying with LearningChain quicker than manual checks? | products | products | generated | 0.103 |
| F11p | What document format can I upload to LearningChain? | products | products | generated | 0.133 |
| F13x | Can we integrate LearningChain with other existing applications? | products | company|products | golden_direct | 0.053 |
| F13p | Is integration with our existing software possible? | products | company|products | generated | 0.065 |
| F15x | What is the difference between LearningChain and DigiLocker? | products | products | golden_direct | 0.043 |
| F15p | Compare DigiLocker with LearningChain | products | products | generated | 0.035 |
| MP4 | What is the Sapphirus head office address and what email can I write t | company | company | extractive | 0.457 |
| MA2 | What are the two ways to change a LearningChain password - when I know | products | products | refusal | 0.000 |
| CP2 | Compare LearningChain certificates with DigiLocker certificates. | products | products | extractive | 0.408 |
| ED3 | How many steps does a verifier complete to verify a student certificat | products | products | refusal | 0.000 |
| AM1 | How do I configure it? | products |  | clarification | n/a |
| AQ-015p | In how many ways can an admin approve records? | products | company|products | extractive | 0.000 |
