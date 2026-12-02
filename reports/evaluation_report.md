# Sapphirus Assistant - Evaluation Report

Generated: 2026-12-02T09:44:55+00:00  
K = 5  
Configuration: llm=openai/gpt-oss-120b, embedding=sentence_transformers:BAAI/bge-small-en-v1.5, reranker=cross_encoder, vector_store=chroma

> Knowledge: Combined assistant: Sapphirus Systems company information (services, products, offices, careers) and LearningChain product help. The test set is small,
> so treat these numbers as indicative and grow it with real user questions over time.

## Metrics by knowledge base

| Metric | overall | company | products | faq_exact | faq_paraphrase | multi_part | multi_article | comparison | exact_detail | conflict | ambiguous | missing_answer | misleading | out_of_scope |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| questions | 183 | 18 | 20 | 18 | 18 | 4 | 3 | 2 | 6 | 1 | 3 | 5 | 5 | 14 |
| routing_accuracy | 0.995 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 | 1.000 | 1.000 |
| recall_at_k | 0.920 | 0.944 | 0.800 | 0.722 | 0.944 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a | 1.000 | n/a |
| precision_at_k | 0.654 | 0.389 | 0.440 | 0.722 | 0.422 | 0.700 | 0.733 | 0.700 | 0.467 | 0.600 | 1.000 | n/a | 0.240 | n/a |
| mrr | 0.840 | 0.844 | 0.592 | 0.722 | 0.775 | 0.750 | 0.833 | 0.667 | 1.000 | 1.000 | 1.000 | n/a | 0.667 | n/a |
| ndcg_at_k | 0.859 | 0.847 | 0.655 | 0.722 | 0.821 | 0.840 | 0.898 | 0.772 | 0.968 | 0.906 | 1.000 | n/a | 0.751 | n/a |
| context_precision | 0.832 | 0.793 | 0.593 | 0.722 | 0.780 | 0.767 | 0.861 | 0.683 | 0.931 | 0.806 | 1.000 | n/a | 0.657 | n/a |
| context_recall | 0.950 | 0.972 | 0.925 | 0.778 | 0.944 | 0.875 | 1.000 | 0.750 | 1.000 | 1.000 | n/a | n/a | 1.000 | n/a |
| faithfulness | 0.999 | 1.000 | 1.000 | 1.000 | 0.994 | 1.000 | 0.958 | 1.000 | 1.000 | 1.000 | n/a | 1.000 | 1.000 | 1.000 |
| answer_relevancy | 0.752 | 0.737 | 0.809 | 0.784 | 0.816 | 0.821 | 0.815 | 0.860 | 0.790 | 0.626 | n/a | n/a | 0.782 | n/a |
| correctness | 0.820 | 0.832 | 0.716 | 0.781 | 0.535 | 0.909 | 0.709 | 0.839 | 0.731 | 0.872 | n/a | 0.200 | 0.862 | 0.857 |
| hallucination_rate | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| unanswered_rate | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | n/a |
| out_of_scope_refusal_rate | 0.684 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.200 | n/a | 0.857 |
| retrieval_failures | 13 | 1 | 4 | 5 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| golden_direct_answers | 84 | 0 | 6 | 18 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| latency_p50_ms | 964.100 | 2727.550 | 2462.150 | 213.000 | 2595.400 | 5178.750 | 5729.400 | 17474.200 | 2452.150 | 1433.400 | 922.700 | 2498.800 | 2880.400 | 50.650 |
| latency_p95_ms | 14025.510 | 18507.090 | 22065.770 | 2006.530 | 23479.335 | 5781.860 | 6042.690 | 21606.460 | 7070.750 | 1433.400 | 2142.740 | 5147.860 | 3019.080 | 1757.470 |
| avg_prompt_tokens | 1064.743 | 3170.222 | 2240.850 | 0.000 | 2763.611 | 3484.000 | 3664.333 | 3834.500 | 1770.667 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| avg_completion_tokens | 42.617 | 97.944 | 106.100 | 0.000 | 91.722 | 105.750 | 302.667 | 284.500 | 60.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| avg_cost_usd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| total_cost_usd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Confusion matrices

### 1. Destination: where the question should go vs. where it went

Rows = expected, columns = actual. `refuse` = out of scope, access denied, not in knowledge base or clarification. The diagonal is correct.

| Expected \ Actual | company | products | refuse | Total |
|---|---|---|---|---|
| **company** | **20** | 0 | 0 | 20 |
| **products** | 2 | **139** | 0 | 141 |
| **refuse** | 3 | 2 | **17** | 22 |
| **Total** | 25 | 141 | 17 | 183 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| company | 0.800 | 1.000 | 0.889 | 20 |
| products | 0.986 | 0.986 | 0.986 | 141 |
| refuse | 1.000 | 0.773 | 0.872 | 22 |

Accuracy **0.962** · Macro F1 **0.915** · Weighted F1 **0.962**

### 2. Answer vs. refuse decision

Positive = the bot answered.

| | Bot answered | Bot refused |
|---|---|---|
| **Should answer** | TP = 161 | FN = 0 (missed answer) |
| **Should refuse** | FP = 6 (answered when it shouldn't) | TN = 16 |

Precision **0.964** · Recall **1.000** · F1 **0.982** · Accuracy **0.967** · Specificity (correct refusals) **0.727**


## Metric definitions

- **Recall@K**: question has at least one relevant source in the top K retrieved chunks.
- **Precision@K**: share of the top K chunks that are relevant.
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
| P01 | What makes LearningChain certificates tamper-proof? | products | products | generated | 0.025 |
| P02 | Why should a university pick LearningChain? | products | products | extractive | 0.000 |
| P09 | I can't remember my password, what do I do? | products | products | generated | 0.474 |
| P11 | How does an admin register new users? | products | company|products | golden_direct | 0.114 |
| F01x | What is LearningChain? | products | products | golden_direct | 0.072 |
| F01p | Can you describe the LearningChain product? | products | products | generated | 0.070 |
| F03x | Why do we need LearningChain? | products | products | golden_direct | 0.024 |
| F03p | What is the purpose of LearningChain for colleges? | products | products | generated | 0.136 |
| F04p | How does blockchain stop someone from altering my certificates? | products | company|products | generated | 0.100 |
| F05p | On which cloud platform is LearningChain data kept? | products | company|products | generated | 0.125 |
| F07p | Why can't a LearningChain QR code be faked like an ordinary one? | products | products | generated | 0.072 |
| F10p | Why is verifying with LearningChain quicker than manual checks? | products | products | generated | 0.141 |
| F11p | What document format can I upload to LearningChain? | products | products | generated | 0.133 |
| F13x | Can we integrate LearningChain with other existing applications? | products | company|products | golden_direct | 0.053 |
| F13p | Is integration with our existing software possible? | products | company|products | generated | 0.048 |
| F15x | What is the difference between LearningChain and DigiLocker? | products | products | golden_direct | 0.043 |
| F15p | Compare DigiLocker with LearningChain | products | products | generated | 0.027 |
| MA2 | What are the two ways to change a LearningChain password - when I know | products | products | generated | 0.439 |
| ED3 | How many steps does a verifier complete to verify a student certificat | products | products | generated | 0.067 |
| AM1 | How do I configure it? | products |  | clarification | n/a |
| MS2 | What uptime SLA does LearningChain guarantee? | none|products | products | extractive | 0.000 |
| MS3 | Does LearningChain support Aadhaar-based identity verification? | none|products | company|products | extractive | 0.000 |
| MS4 | How many universities currently use LearningChain? | none|products | products | extractive | 0.000 |
| MS5 | Does Sapphirus offer a 24x7 phone support line? | none|company | company | extractive | 0.000 |
| AQ-015p | In how many ways can an admin approve records? | products | company|products | extractive | 0.000 |
| O05 | What is the current share price of Sapphirus? | none|company |  | restricted | 0.000 |
| O11 | In which year was Sapphirus founded? | none|company | company | extractive | 0.000 |
