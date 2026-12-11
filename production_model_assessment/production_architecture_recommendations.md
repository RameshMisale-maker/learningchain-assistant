# Production Architecture Recommendations

Model combinations, migration and compatibility, and how to keep providers switchable. Costs use the measured
workload (3,850 input + 300 output tokens per request) at official prices on 2026-12-10; INR at ₹92.4109 / USD.

## 1. Five complete model combinations

### A. Premium enterprise RAG

| | |
|---|---|
| LLM | `claude-opus-5-5`, through **Amazon Bedrock or Google Vertex** for a contractual SLA (99.9% / 99.5%) and regional processing (Mumbai is listed on both; confirm the model is available in-region) |
| Fallback | `gpt-6.2-sol` (Azure AI Foundry, 99.9% SLA) |
| Embedding | `gemini-embedding-2` (69.9 MMTEB, multimodal PDF input, $0.20 / 1M) or `voyage-4-large` ($0.12 / 1M) |
| Reranker | Cohere `rerank-v3.5` on Bedrock ($2 per 1,000 queries) or `bge-reranker-v2-m3` self-hosted |
| Vector DB | Pinecone Standard ($50 / month minimum) or pgvector on managed Postgres |
| LLM cost | $214 (10k) · $2,140 (100k) · $21,400 (1M requests / month); about 45% less with prompt caching |
| Pros | Strongest reasoning in the shortlist, contractual SLA, enterprise data controls, regional residency through the cloud |
| Cons | 20× the cost of Haiku 5.5 for the same short grounded answers; Bedrock / Vertex set their own prices (+10% regional) |
| Best for | Regulated content, high-stakes answers, customers that require an SLA and in-country processing |

### B. Balanced production RAG (**recommended for this chatbot**)

| | |
|---|---|
| LLM | `claude-sonnet-5-5` (Anthropic direct; Bedrock if residency or an SLA is required) |
| Fallback | `openai/gpt-oss-120b` on **Groq Developer (paid)**, already wired up through `LLM_FAILOVER_ENABLED` |
| Embedding | `BAAI/bge-small-en-v1.5` (current, local, $0). Benchmark `Qwen3-Embedding-0.6B` and `text-embedding-3-small` with `scripts/chunking_eval.py` and switch only if Recall@5 improves |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (current, local, $0) |
| Vector DB | Chroma (current); Qdrant Cloud free tier if a managed store is wanted |
| LLM cost | $107 (10k) · $1,070 (100k) · $10,700 (1M); with prompt caching $59.50 · $595 · $5,950 |
| Pros | Top-tier answer quality at mid price; 1M context with no long-context surcharge; strong certifications (SOC 2, ISO 27001, ISO 42001); no change to the current retrieval stack |
| Cons | No public SLA on the direct API; no EU / India residency on the direct API (use Bedrock / Vertex for that) |
| Best for | Company and product Q&A with grounded, cited answers: this project |

### C. Budget-friendly production RAG

| | |
|---|---|
| LLM | `claude-haiku-5-5` **or** `gpt-6-luna` (both $0.10 / $0.50 per 1M). `gpt-6-luna` is the only model with **in-India processing** (OpenAI India endpoint) |
| Fallback | `openai/gpt-oss-20b` (Groq, $0.17 / $0.36) |
| Embedding / reranker / vector DB | current local stack ($0) |
| LLM cost | **$5.35 (10k) · $53.50 (100k) · $535 (1M)** |
| Pros | About 1/20 of the cost of Sonnet; fastest latency class; adequate for FAQ-style answers |
| Cons | Weaker on multi-hop and list questions (the categories where this chatbot is weakest today); measure before switching |
| Best for | High-volume FAQ traffic; a starting point when budget is the constraint |

### D. High-volume / low-latency RAG

| | |
|---|---|
| LLM | `gpt-oss-120b` on **Cerebras** (~3,000 tok/s published, $0.35 / $0.75) or Groq Developer (~500 tok/s, $0.33 / $0.71) |
| Fallback | `gemini-3.5-flash-lite` ($0.30 / $2.50, Vertex 99.5% SLA) |
| Embedding | `text-embedding-3-small` or `voyage-4-lite` ($0.02 / 1M): offloads CPU from the app servers at high query volume |
| Reranker | Voyage `rerank-3-lite` ($0.02 / 1M tokens, ~$0.0004 per request) or local MiniLM on more cores |
| Vector DB | Qdrant Cloud / Pinecone (horizontal scaling) |
| LLM cost | $15.70 (10k) · $157 (100k) · $1,570 (1M) |
| Pros | Very fast streaming; open-weight model (can move to self-hosting later); low cost |
| Cons | No public SLA on Groq / Cerebras; Cerebras offers only 2 public models; quality below the closed mid-tier models |
| Best for | Large public traffic where speed matters more than the last few points of accuracy |

### E. Open-source / self-hosted RAG

| | |
|---|---|
| LLM | `gpt-oss-120b` (Apache-2.0; fits on one 80 GB GPU) or `mistral-small-4-0` (Apache-2.0, 119B / 6B active) via vLLM / SGLang |
| Fallback | `gpt-oss-20b` (runs in 16 GB of GPU memory) |
| Embedding | `Qwen3-Embedding-0.6B` (Apache-2.0, 70.70 MTEB Eng v2) or `bge-m3` (MIT, multilingual) |
| Reranker | `bge-reranker-v2-m3` (Apache-2.0) |
| Vector DB | Chroma or Qdrant OSS |
| Cost | GPU hosting only (not priced here: get a cloud or on-premises quote; one 80 GB GPU node for 120b, or a 16–24 GB GPU for 20b) |
| Pros | Data never leaves your infrastructure; no per-token cost; no vendor rate limits |
| Cons | You run GPUs, scaling, patching and monitoring; quality below the frontier closed models; licences differ (check Muse / Jina non-commercial terms) |
| Best for | Strict data-sovereignty requirements, or very high steady volume where GPU cost is lower than API cost |

## 2. Migration and compatibility assessment

| Question | Answer for this codebase |
|---|---|
| Can the LLM be replaced without changing the RAG architecture? | **Yes.** Generation goes through `backend/generation/llm_client.py`: an `AnthropicClient`, plus an `OpenAIClient` that works with any OpenAI-compatible endpoint (OpenAI, Groq, Azure, Together, Fireworks, Cerebras, Mistral, DeepSeek, xAI, Gemini's OpenAI endpoint). Switching is a `.env` change (`LLM_PROVIDER`, `ANTHROPIC_MODEL` or `OPENAI_MODEL` + `OPENAI_BASE_URL`). Re-run the evaluation after any switch: prompts tuned for one model can be too strict or too loose on another (seen on 10 Dec: `gpt-oss-120b` declined 2 answerable questions even with the evidence given). |
| Can the embedding model be replaced without rebuilding the vector database? | **No.** Vectors from different models live in different spaces and cannot be mixed or compared. Every document must be **re-embedded** with the new model. |
| Do embedding dimensions affect compatibility? | Yes, but it is the **model**, not only the dimension count, that must match: two 1024-dimension models are still incompatible. Matryoshka models (OpenAI 3-series, Gemini, Voyage 4, Qwen3, Cohere v4/v5) can shorten vectors, but query and documents must use the same model and size. Collections are created per model, so Chroma handles a new dimension without code changes. |
| Does a different embedding model require complete re-embedding? | **Yes**, but here it is cheap and safe: the whole corpus is ~125k tokens ($0.0025–$0.025 on a paid API, minutes locally), and the project already **builds a new index version and promotes it only after a quality gate** (`python -m ingestion.cli build-version`, `promote`, `rollback`; `backend/indexing/versions.py`). Re-run `scripts/chunking_eval.py retrieval` to confirm recall before promoting. |
| Does switching API providers need code changes? | Not for OpenAI-compatible providers or Anthropic (configuration only). A provider with a different API shape (e.g. Gemini's native API, Cohere's native API, Bedrock's Converse API) needs one new client class implementing `complete()` / `stream()`. Bedrock and Vertex Claude can also be reached through Anthropic's SDK clients for those platforms. |
| Is a unified adapter architecture recommended? | **Yes, and it already exists:** one `LLMClient` interface, provider classes, a failover chain with circuit breakers (`backend/generation/failover.py`), an `Embedder` interface with `sentence_transformers` / `openai` / `local_hash` back ends, and a `Reranker` interface (`cross_encoder` / `lexical` / `none`). |

## 3. Provider-independent design (what to keep, what to add)

Already in place:

```
.env / config                         backend
-------------------------------       -----------------------------------------------
LLM_PROVIDER=anthropic|openai    ->   get_llm() -> FailoverLLM [Anthropic, OpenAI-compatible, secondary]
ANTHROPIC_MODEL / OPENAI_MODEL   ->   per-model price settings -> cost per answer (metrics dashboard)
OPENAI_BASE_URL (Groq, Azure..)  ->   circuit breaker + rate-limit cool-down + fallback model
EMBEDDING_BACKEND / _MODEL       ->   Embedder interface -> versioned index (build, quality gate, promote, rollback)
RERANKER_BACKEND / _MODEL        ->   Reranker interface
```

Recommended additions (small, configuration-level):

1. **Update price settings when providers change prices**: e.g. Groq `gpt-oss-120b` is now $0.33 / $0.71
   (`OPENAI_PRICE_INPUT_PER_1M` / `OUTPUT`); the Claude price settings in `.env` still show the old Sonnet 4.5 list price
   ($3 / $15). Wrong prices make the cost dashboard and token budget wrong.
2. **Enable prompt caching for the fixed system prompt**: about 45% off the LLM bill on the measured workload. For
   Claude this needs a small code change (a `cache_control` marker on the system prompt in `AnthropicClient`; not
   present today). OpenAI, Groq and DeepSeek bill repeated prompt prefixes at their cached-input price per their docs;
   check the `cached_tokens` usage field after enabling.
3. **Use a paid key for the fallback provider.** The Groq free tier (8K tokens per minute, 200K per day) cannot carry
   production traffic when the primary fails.
4. **Add a native client only when needed** (Bedrock Converse or Vertex) for the enterprise option A. The interface
   stays the same.
5. **Evaluate every model or embedding change** with `scripts/chunking_eval.py` and `scripts/e2e_eval.py` before
   switching (method in `performance_scorecard.md`).
