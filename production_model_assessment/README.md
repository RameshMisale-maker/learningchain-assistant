# Production LLM & Embedding Model Assessment: Sapphirus / LearningChain RAG Chatbot

**Date:** 10 December 2026 · **Prices:** official provider pages read on 2026-12-10 · **Exchange rate:** ₹92.4109 / USD
(RBI / FBIL reference, 09-Dec-2026) · **Audience:** AI/ML engineering team and management

No chatbot code or configuration was changed for this assessment.

## Executive summary

- **Today the chatbot runs on free components:** Groq's free tier (`openai/gpt-oss-120b`, falling back to
  `gpt-oss-20b`), local embeddings (`BAAI/bge-small-en-v1.5`), a local reranker and self-hosted Chroma. The code is
  configured for Claude Opus 5.5 first, but the Anthropic account has no credit. **The free LLM tier cannot carry
  production:** on 10 Dec it ran out of its daily token budget after ~70 answers.
- **Retrieval is not the cost or quality bottleneck.** Structure-aware chunking + hybrid search + the local reranker
  reach Recall@5 0.825 at $0 per query. Measured answer quality with `gpt-oss-120b` is good: correctness 0.95 when given
  the right evidence, faithfulness 0.98 end to end, hallucination 2.7%.
- **The LLM is ~100% of the variable cost.** A real answer prompt here is **~3,850 tokens** (the system prompt alone is
  ~2,500), almost double the 2,000-token planning assumption. That makes **prompt caching** of the fixed system prompt
  the single biggest saving (~45%).
- **Recommendation: Claude Sonnet 5.5 as the primary model, Groq `gpt-oss-120b` on a paid Developer plan as the
  fallback, and the current local retrieval stack unchanged.** About **$1,070 / month (₹98,880) at 100,000 requests**,
  or ~$595 with prompt caching. If budget is the constraint, **Claude Haiku 5.5 or GPT-6 Luna cost ~$54 / month
  (₹4,944) at 100,000 requests**; validate on the test set first.
- **Do not** use DeepSeek's API for company data (stored in the PRC, may be used for training), the Gemini free tier
  (trains on data with human review), or any free tier for production traffic.

## 1. Current architecture (verified from the code, 10 Dec 2026)

| Component | What the brief assumed | What the code actually uses | Where |
|---|---|---|---|
| LLM provider / model | Claude Sonnet 4.5 (Anthropic) | `LLM_PROVIDER=anthropic`, `ANTHROPIC_MODEL=claude-opus-5-5`, but **no credit**, so the failover chain answers with **Groq `openai/gpt-oss-120b`**, then `gpt-oss-20b`. Claude Sonnet 4.5 itself was **retired on 2026-11-30**. | `.env`, `backend/generation/llm_client.py`, `failover.py` |
| API integration | – | Anthropic SDK (`anthropic>=0.75`) plus the OpenAI SDK against Groq's OpenAI-compatible endpoint (`OPENAI_BASE_URL=https://api.groq.com/openai/v1`); streaming; JSON structured replies; temperature 0; reasoning effort "low" for Claude | `llm_client.py` |
| Embedding model | OpenAI `text-embedding-3-small` | **`BAAI/bge-small-en-v1.5`**, 384 dimensions, local (sentence-transformers). `text-embedding-3-small` is only the code default. | `.env`, `ingestion/embedding.py` |
| Vector database | – | **ChromaDB** (persistent, one collection per KB, versioned with a quality gate) plus in-memory **BM25** | `ingestion/vector_store.py`, `backend/indexing/versions.py` |
| Chunking | Parent-child | **Structure-aware** (`structure_recursive`, ~900 characters, 150 overlap, document + heading path in the searched text) for both knowledge bases since 10 Dec 2026. Parent-child was used for LearningChain until then. | `config/knowledge_bases.yaml`, `ingestion/chunking.py` |
| Retrieval | – | Hybrid: top 40 by meaning + top 40 by BM25 keyword, relative score fusion (0.5 / 0.5), multi-query (up to 4 phrasings), role-based access filter, routing by knowledge base | `backend/retrieval/hybrid.py` |
| Reranking | – | Local cross-encoder `ms-marco-MiniLM-L-6-v2`: top 5, min score 0.15, cut-off at 0.4 × best, near-duplicates skipped | `backend/retrieval/reranker.py` |
| Approved answers | – | 188 approved Q&A rows (company 19, products 16, FAQ 107, additional Q&A 46): returned word for word at match score ≥ 0.78, otherwise used as context | `backend/retrieval/golden_matcher.py` |
| Prompt engineering | – | System prompt with grounding rules (answer only from the sources, cite [S#], decline politely, count rules); separate prompts for query clean-up, follow-up rewriting, splitting multi-part questions, general concepts | `prompts/*.txt` |
| Token management | – | Context ≤ 9,000 characters (≤ 6,000 when widening to a whole article); output ≤ 900 tokens (1,500 for step-by-step answers); history: last 4 turns in full, older turns as short summaries, ≤ 8,000 characters; token budget 40k tokens per user and 150k per product per 24 h | `config/settings.py` |
| Grounding | – | Lexical support check, an extractive no-LLM fallback with safety checks, citation validation | `backend/generation/grounding.py` |
| API key management | – | Keys only in a git-ignored `.env` on the backend (never sent to browsers); per-provider keys; `.env.example` documents every setting | `.env.example` |
| Observability | – | Per-question JSONL traces, Prometheus metrics, cost per answer, alerts | `backend/observability/` |

## 2. Final recommendations

| # | Category | Recommendation | Why | Limitations |
|---|---|---|---|---|
| 1 | Best overall LLM | **`claude-sonnet-5-5`** ($2 / $10) | Top-tier published results (Terminal-Bench 4.0 70.6%, OSWorld 2.1 80.1%) at a mid price; 1M context with no long-context surcharge; "Fast" latency class; SOC 2, ISO 27001 / 42001 | No public SLA and no EU / India residency on the direct API (use Bedrock / Vertex); not yet measured on this test set |
| 2 | Best budget LLM | **`claude-haiku-5-5`** or **`gpt-6-luna`** ($0.10 / $0.50) | ~1/20 of Sonnet's cost; fastest latency class. Luna is the only model with in-India processing | Weaker reasoning: check multi-hop and list questions on the test set before switching |
| 3 | Best enterprise LLM | **`claude-opus-5-5` on Amazon Bedrock** (or `gpt-6.2-sol` on Azure) | 99.9% contractual SLA, AWS / Azure data controls, regional endpoints (Mumbai pricing listed) | 2× Sonnet's cost; partner platforms set their own prices (+10% regional); confirm in-region model availability |
| 4 | Best low-latency LLM | **`gpt-oss-120b` on Cerebras** (~3,000 tok/s published) or Groq (~500 tok/s) | Fastest published speeds; open weights; already measured here (faithfulness 0.98) | No public SLA; Cerebras offers few models; quality below closed mid-tier models |
| 5 | Best reasoning model | **`gpt-6.2-astra`** / **`claude-fable-5-2`** ($8 / $40) | Highest published reasoning results (e.g. GPT-6 Astra GPQA Diamond 96.0%) | 40× Haiku's cost; not needed for short grounded answers; Fable requires 30-day data retention |
| 6 | Best embedding (overall) | **`gemini-embedding-2`** (API; 69.9 MMTEB; text + PDF + image) | Highest published multilingual score among API models; multimodal; batch at $0.10 / 1M | Paid tier needed (the free tier trains on data); switching requires re-embedding |
| 7 | Best budget embedding | **keep `bge-small-en-v1.5`** (local, $0); next candidate `Qwen3-Embedding-0.6B` (Apache-2.0) | Already gives Recall@5 0.825 on this corpus at zero cost; Qwen3-0.6B is free and stronger on paper | English-only; scores on different MTEB versions are not comparable: measure before switching |
| 8 | Best multilingual embedding | **`Qwen3-Embedding-8B`** (open, 70.58 MMTEB) or **`gemini-embedding-2`** (API) | Highest published multilingual scores; 100+ languages | The 8B model needs a GPU; test Hindi / Telugu content specifically |
| 9 | Best API provider | **Anthropic direct** for this chatbot; **Bedrock / Vertex** when an SLA or residency is required | Model quality, data policy (no training, deletion within 30 days), certifications | No free tier; monthly spend caps per tier; no SLA on the direct API |
| 10 | **Best combination for this chatbot** | **`claude-sonnet-5-5` + `gpt-oss-120b` (Groq paid) fallback + `bge-small-en-v1.5` + MiniLM reranker + Chroma** | Best quality per rupee for grounded Q&A; no retrieval change; uses the existing failover chain | ~$1,070 / month at 100k requests (~$595 with caching). Run the benchmark (`performance_scorecard.md` §5) on paid keys before go-live |

## 3. Suggested next steps

1. Buy a small paid allowance (for example $20 Anthropic credit, plus the Groq Developer plan) and run the benchmark in
   `performance_scorecard.md` §5 for `claude-sonnet-5-5`, `claude-haiku-5-5`, `gpt-6-luna` and `gpt-oss-120b`. That
   replaces the assessment ratings with measurements.
2. Correct the price settings in `.env`: Groq `gpt-oss-120b` is now $0.33 / $0.71 (`OPENAI_PRICE_*`), and the Claude
   prices still show Sonnet 4.5's $3 / $15 (`LLM_PRICE_*`).
3. Add prompt caching for the system prompt (~45% saving).
4. Decide whether EU / India data residency is required. If yes, plan option A (Bedrock / Vertex / Azure).

## 4. Documents in this folder

| File | Contents |
|---|---|
| `llm_inventory.md` | All current LLMs (13 providers / hosts): exact model ids, status, context, prices (input / cached / output / batch), published speed and benchmarks, deployment, deprecations; shortlist with ratings |
| `embedding_inventory.md` | Embedding models (43), rerankers (13), vector databases (6); MTEB as published, with its version; best model per use case |
| `api_provider_comparison.md` | Free vs paid vs enterprise vs self-hosted; free-tier limits, rate limits, billing, SLA, enterprise options, data privacy, EU / India residency, limitations (15 providers) |
| `production_cost_analysis.md` | Monthly cost for 10k–1M requests, 3 workloads, every shortlisted model, USD and INR; embedding, reranker and vector DB costs; totals |
| `performance_scorecard.md` | Measured results from this project, published benchmarks and the engineering assessment, kept separate; scoring method; benchmark procedure |
| `production_architecture_recommendations.md` | Five model combinations; migration and compatibility; provider-independent design |
| `model_comparison.xlsx` | Sheets: About, LLMs, Embeddings, API Providers, Monthly Cost Calculator (live formulas, editable inputs), Performance Ratings, Recommended Combinations |
| `build_assessment.py` | Regenerates the cost tables and the workbook from the price data (update prices, rerun) |

## 5. Assumptions and limitations

- **Prices change often.** Several changed in the weeks before this report: Groq `gpt-oss` prices rose around
  2026-12-01, and Gemini 3.8 Flash doubles on 2027-01-01. Re-verify before contracting. Prices that are not publicly
  listed (Cohere Command / Embed / Rerank) are marked and excluded from totals.
- **Ratings out of 10 are an engineering assessment, not benchmarks.** Only `gpt-oss-120b` / `gpt-oss-20b` were
  measured on this chatbot. Vendor benchmark numbers are not comparable across vendors.
- **No absolute speed figures** are published by OpenAI, Anthropic or Google; the speeds shown come from Groq and
  Cerebras or from this project's measurements (free-tier latency includes rate-limit waits).
- **The MTEB leaderboard could not be read directly**; embedding scores are as self-reported on model cards, with the
  version stated.
- **Infrastructure and monitoring costs are not priced** (no VM quotes were verified); enter your quote in the
  calculator.
- **Some rows come from search summaries of official pages or third-party sources**; they are marked in the
  inventories (e.g. Groq Developer-plan limits, some SLA rows).
- **The end-to-end quality numbers are interim** (75 of 88 questions). The rest were blocked by the Groq free daily
  limit and are being re-run.
