# Performance Scorecard and Evaluation Methodology

This document keeps three kinds of evidence **strictly separate**:

1. **Official published benchmarks**: numbers the vendor publishes for its own model. Quoted as published, with the
   source. They are **not comparable across vendors** (each uses its own harness, settings and benchmark versions).
2. **Independently measured in this project**: numbers measured on this chatbot with its 88-question test set (10 Dec
   2026). Only the models the project actually ran have them (Groq `gpt-oss-120b` / `gpt-oss-20b`).
3. **Engineering assessment**: ratings out of 10 for this RAG use case, produced with the scoring method below. They
   are **an informed estimate, not a measurement**, and should be replaced by measured numbers (section 5) before a
   final decision.

## 1. Independently measured in this project (10 Dec 2026)

Test set: `datasets/evaluation_dataset/chunking_golden.csv`, with 88 questions (76 with exact evidence text). It mixes
single-fact, multi-hop, list / table, rephrased and 11 unanswerable questions, and includes 10 real failing questions
from screenshots.

### 1a. Retrieval (structure-aware chunking + hybrid search + MiniLM reranker, all local, no LLM)

| Metric | Value |
|---|---|
| Recall@5 / Hit@5 / MRR / nDCG@10 | 0.825 / 0.895 / 0.747 / 0.743 |
| Context tokens sent to the LLM | 344 per question (retrieved passages only) |
| Embedding model | `BAAI/bge-small-en-v1.5` (local) |

Source: `reports/chunking_eval/retrieval_structure_check.md` (17 strategies compared in `retrieval_documents.md`).

### 1b. Generation: `openai/gpt-oss-120b` on Groq

| Test | Judge | Correctness | Faithfulness | Relevance | Hallucination | Correct decline (unanswerable) | Notes |
|---|---|---|---|---|---|---|---|
| Correct evidence given directly (88 q) | `gpt-oss-20b` | 0.954 | 0.989 | – | – | 100% | Citations 1.0. 2 failures, both over-cautious declines |
| Live chatbot end to end (75 of 88 q, interim) | `gemini-3.5-flash-lite` | 0.820 | 0.980 | 0.947 | 2.7% | 71% | Wrong declines on answerable questions: 13%. 4 rubric overrides |

Measured speed on the Groq **free** tier: ~37 output tokens/s (including reasoning) and a median of 3.3 s per answer
for direct generation. The live chatbot's median is 11.6 s, but that **includes free-tier rate-limit waits and
retries**, so it is **not** a model speed figure. Groq's own published speed for `gpt-oss-120b` is ~500 tok/s on paid
capacity.

Judge quality was checked by hand on 15 verdicts: **13 of 15 agreed**. One judge error was too harsh and one too
lenient; the lenient one (a decline scored as correct) is now corrected in code. Details:
`reports/e2e_eval/spot_check.json`.

The end-to-end numbers are **interim**: 13 LearningChain answers were made while the Groq free daily budget was
exhausted and are being re-run. The final figures will be in `reports/Chunking_RAG_Evaluation.pdf`.

## 2. Official published benchmarks (selected; vendor-reported)

| Model | Published figures | Source |
|---|---|---|
| `claude-opus-5-5` | Terminal-Bench 4.0 66.4%; HLE (with tools) 67.7%; OSWorld 2.1 81.8%; GDPval-AA v2.1 Elo 1846 | https://www.anthropic.com/news/claude-opus-5-5 |
| `claude-sonnet-5-5` | Terminal-Bench 4.0 70.6%; HLE (tools) 64.5%; OSWorld 2.1 80.1%; GDPval-AA 1844 | https://www.anthropic.com/claude-sonnet-5-5 |
| `claude-haiku-5-5` | HLE 45.9% (no tools) / 57.4% (tools); OSWorld 2.1 72.4%; GDPval-AA 1620 | https://www.anthropic.com/claude-haiku-5-5 |
| `gpt-6-astra` | GPQA Diamond 96.0%; internal hallucination benchmark 4.2% (GPT-5.6 Sol 12.2%) | https://openai.com/index/gpt-6-astra/ |
| `gpt-6.1-terra` | Terminal-Bench 4.0 50.3% (max effort); internal factuality error rate 16.7% (low effort) / 4.3% (max effort) | https://openai.com/index/introducing-gpt-6-1-terra/ |
| `gpt-6-luna` | DeepSWE v1.1 66.6% (max) | https://openai.com/index/introducing-gpt-6-sol-and-luna/ |
| `gemini-4-carbon` / `gemini-4-neon` | AA Index v5.0 59 / 61; Carbon OSWorld-2.1 81.5% | https://deepmind.google/technologies/gemini/ |
| `gemini-4-hydrogen` | OSWorld-2.1 77.6%; HLE-Diamond 58.8% | same |
| `deepseek-v4-pro` | GPQA Diamond 90.1; SWE Verified 80.6; MMLU-Pro 87.5 | https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro |
| `openai/gpt-oss-120b` | MMLU 90.0; SWE-bench Verified 62.4 (Groq page); GPQA Diamond 80.81 (HF card) | https://huggingface.co/openai/gpt-oss-120b |
| `openai/gpt-oss-20b` | MMLU 85.3 (Groq); GPQA Diamond 58.59 (HF card) | https://huggingface.co/openai/gpt-oss-20b |
| Muse Spark Open | GPQA Diamond 89.0; HLE (tools) 61.0 | https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B |
| Speed (hosts) | Groq `gpt-oss-120b` ~500 tok/s, `gpt-oss-20b` ~1,000 tok/s; Cerebras `gpt-oss-120b` ~3,000 tok/s | console.groq.com; inference-docs.cerebras.ai |

Not published by any of the big three: time to first token, tokens/s, RAG-specific faithfulness scores. Google
publishes no hallucination evaluation for Gemini 4. Full benchmark tables: `llm_inventory.md`.

## 3. Engineering assessment: scoring method

Each criterion is rated 0–10 for **this use case**: grounded answers from ~125k tokens of company and product
documents, short answers, English, a strict "answer only from the sources" prompt.

| Criterion | Weight | How it is rated |
|---|---|---|
| Answer accuracy / RAG performance | 25% | Published reasoning and agentic benchmarks (tier within the vendor's line-up), instruction following, long-context handling. Measured numbers override this where available. |
| Faithfulness / hallucination resistance | 20% | Vendor factuality and hallucination evals where published; refusal behaviour; measured faithfulness where available |
| Reasoning capability | 10% | Published reasoning benchmarks (GPQA, HLE, Terminal-Bench); model tier |
| Cost efficiency | 20% | Cost per request on the measured workload (`production_cost_analysis.md`): the cheapest model gets 10, scaled logarithmically |
| Latency / throughput | 10% | Host-published speed where available; vendor latency class ("Fastest / Fast / Moderate"); model size |
| Reliability, scalability, compliance | 15% | Public SLA, rate-limit headroom, data-residency options, certifications, data-use policy (`api_provider_comparison.md`) |

**Overall = weighted score, rounded to 0.5.** A frontier model can therefore score *lower* overall than a mid-tier model:
for short grounded answers the extra reasoning rarely changes the answer, but it multiplies cost.

## 4. Scorecard (engineering assessment unless stated)

| Model | Accuracy / RAG | Faithfulness | Reasoning | Cost efficiency | Latency | Reliability / compliance | **Overall** | Evidence |
|---|---|---|---|---|---|---|---|---|
| `claude-sonnet-5-5` | 9 | 8.5 | 9 | 6 | 8 | 8.5 | **8.5** | Published + assessment |
| `gpt-6.2-sol` | 9 | 8 | 9 | 6 | 7 | 8.5 | **8.5** | Published + assessment |
| `gpt-6.1-terra` | 8.5 | 8 | 8 | 7.5 | 8 | 8.5 | **8.5** | Published factuality + assessment |
| `claude-haiku-5-5` | 8 | 7.5 | 7 | 10 | 9.5 | 8.5 | **8.5** | Published + assessment |
| `gpt-6-luna` | 7.5 | 7 | 6.5 | 10 | 9.5 | 9 (India residency) | **8.5** | Published + assessment |
| `claude-opus-5-5` | 9 | 9 | 9.5 | 4.5 | 6.5 | 8.5 | **8.0** | Published + assessment |
| `gemini-4-hydrogen` | 8 | 7.5 | 8 | 7 | 8 | 7.5 | **8.0** | Published + assessment |
| `openai/gpt-oss-120b` (Groq) | 7.5 | **8.5 (measured 0.98)** | 7.5 | 8.5 | 8.5 | 6 (no SLA) | **7.5** | **Measured** + published |
| `mistral-large-4-0` | 8 | 7.5 | 8 | 8 | 7 | 7.5 (EU) | **7.5** | Assessment |
| `mistral-small-4-0` | 7 | 6.5 | 6.5 | 9.5 | 8.5 | 7.5 | **7.5** | Assessment |
| `gemini-4-carbon` / `gpt-6.2-astra` / `claude-fable-5-2` | 9 | 9 | 10 | 2–4.5 | 5–6.5 | 8.5 | **7.5** | Published + assessment |
| `gemini-3.5-flash-lite` | 7 | 6.5 | 6 | 9 | 9.5 | 7 | **7.0** | Assessment |
| `grok-4.7` / `grok-4.3` | 8 / 7.5 | 7 | 8.5 / 7.5 | 7 / 8 | 7.5 | 6.5 | **7.0** | Assessment |
| `qwen4-max` | 8 | 7 | 8.5 | 7.5 | 7 | 6.5 | **7.0** | Assessment |
| `openai/gpt-oss-20b` (Groq) | 6.5 | 6.5 | 6 | 9.5 | 9 | 6 | **6.5** | Measured (as fallback) |
| `deepseek-v4-pro` / `deepseek-flash` | 8 / 7.5 | 7.5 / 7 | 9 / 8 | 8 / 8.5 | 7 | **3** (data in PRC, training) | **6.5 / 6.0** | Published + assessment |

## 5. Recommended benchmark method (using this project's harness)

The project already has everything needed to replace the assessment above with measurements:

1. **Fix the test set**: `datasets/evaluation_dataset/chunking_golden.csv` (88 questions, exact evidence). Add new
   failing questions from users over time; keep 10–15% unanswerable.
2. **Hold retrieval fixed**: structure-aware chunks, hybrid search, MiniLM reranker (today's live setup), so only the
   LLM changes.
3. **Prompt-only test per candidate LLM** (isolates the model from retrieval):
   `python scripts/chunking_eval.py generate --modes oracle --generator anthropic:claude-sonnet-5-5 --judge groq:openai/gpt-oss-20b`
   (any `groq:` / `anthropic:` model; the judge must differ from the generator). Measures correctness, faithfulness,
   citation accuracy, completeness and abstention.
4. **End-to-end per candidate**: switch the model in `.env` (`LLM_PROVIDER` / `ANTHROPIC_MODEL` / `OPENAI_MODEL` +
   `OPENAI_BASE_URL`), then `python scripts/e2e_eval.py --label <model>`. A Gemini Flash judge grades 8 answers per
   request (free tier: 20 requests per model per day). Traces in `logs/traces/` give TTFT, total latency and tokens.
5. **Repeat 3 times** and report the mean and spread; treat differences smaller than the spread as a tie (the
   retrieval harness already reports a paired-bootstrap 95% interval).
6. **Decide with a fixed rule**: drop models below 0.90 correctness on the prompt-only test or above 3% hallucination;
   then rank by end-to-end correctness, then faithfulness, then cost per request, then p95 latency.
7. **Run on paid keys**: free tiers distort latency and fail mid-run (seen on 10 Dec), which makes the run invalid
   (`summary.valid` is false when any answer was made with the LLM unavailable).
