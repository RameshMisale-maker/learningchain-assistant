# Embedding Model Inventory

Production embedding models, rerankers and vector databases. Read on official pages on **2026-12-10**.

**How to read this document**

- **MTEB scores are self-reported** on the cited model card or vendor page. The live MTEB leaderboard could not be read
  (it loads its tables with JavaScript), so no number here comes from it. **Versions are not comparable**: MTEB v1
  English (56 datasets), MTEB English v2 and MMTEB (multilingual) are different test sets. Compare like with like.
- **Latency:** no embedding provider publishes latency. On CPU, the current `bge-small-en-v1.5` embeds a query in
  milliseconds; the full index (810 chunks) builds in seconds to minutes.
- **Ratings marked \*** are an engineering assessment (method in `performance_scorecard.md`), not benchmarks.
- **What the brief assumed vs what the code uses:** the code's *default* is OpenAI `text-embedding-3-small`, but `.env`
  sets `EMBEDDING_BACKEND=sentence_transformers` with **`BAAI/bge-small-en-v1.5`** (384 dimensions, local, free), and the
  index was built with it.

## 1. Shortlist

| Provider | Model | Dimensions | Max input tokens | $/1M tokens | Batch | Multilingual | Licence | MTEB (as published, version) | Semantic search* | Retrieval* | Domain adaptability* | Overall* | Deployment | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OpenAI | `text-embedding-3-small` | 1536 (configurable) | 8192 | 0.02 | not listed | Yes (no list) | Closed | 62.3 'MTEB' (OpenAI, version not stated) | 7 | 7 | 7 | 7.5 | API, Azure | https://developers.openai.com/api/docs/guides/embeddings |
| OpenAI | `text-embedding-3-large` | 3072 (configurable) | 8192 | 0.13 | not listed | Yes (no list) | Closed | 64.6 'MTEB' (OpenAI, version not stated) | 8 | 8 | 7.5 | 7.5 | API, Azure | https://developers.openai.com/api/docs/guides/embeddings |
| Google | `gemini-embedding-2` | 3072 (128-3072) | 8192 | 0.2 | $0.10 | 100+ | Closed | 69.9 MMTEB multilingual mean (Google) | 9 | 9 | 8.5 | 8.5 | Gemini API (paid tier for privacy), Vertex | https://aistudio.google.com/docs/embeddings |
| Google | `gemini-embedding-001` | 3072 (128-3072) | 2048 | 0.15 | $0.075 | Multilingual | Closed | 68.4 MMTEB multilingual mean (Google) | 8.5 | 8.5 | 8 | 7.5 | Gemini API, Vertex (retires 2028-05-14) | https://aistudio.google.com/docs/embeddings |
| Voyage AI | `voyage-4-large` | 1024 (256-2048) | 32000 | 0.12 | 33% off | Multilingual | Closed | not published | 8.5 | 8.5 | 8.5 | 8.0 | API, MongoDB Atlas | https://docs.voyageai.com/docs/pricing |
| Voyage AI | `voyage-4` | 1024 (256-2048) | 32000 | 0.06 | 33% off | Multilingual | Closed | not published | 8 | 8 | 8 | 8.0 | API | https://docs.voyageai.com/docs/pricing |
| Voyage AI | `voyage-4-lite` | 1024 (256-2048) | 32000 | 0.02 | 33% off | not stated | Closed | not published | 7 | 7 | 7 | 7.5 | API | https://docs.voyageai.com/docs/pricing |
| Mistral | `mistral-embed` | 1024 | 8000 | 0.1 | ~$0.05 (50% rule) | not stated | Closed | not published | 7 | 7 | 6.5 | 6.5 | API (EU endpoint) | https://docs.mistral.ai/inference/embeddings/text-embeddings |
| Amazon | `amazon.titan-embed-text-v2:0` | 1024 (512/256) | 8192 | 0.02 | n/p | 100+ (preview) | Closed | not published | 7 | 7 | 6.5 | 6.5 | Bedrock (price from AWS blog - verify) | https://aws.amazon.com/blogs/machine-learning/get-started-with-amazon-titan-text-embeddings-v2-a-new-state-of-the-art-embeddings-model-on-amazon-bedrock/ |
| Cohere | `embed-v5.0-pro / -fast` | 2048 (Matryoshka) | 128000 | not publicly listed | n/p | 100+ | Closed | not published | 8 | 8 | 8 | 7.0 | API, Foundry, SageMaker (price not publicly listed) | https://docs.cohere.com/docs/cohere-embed |
| BAAI | `bge-small-en-v1.5 (CURRENT)` | 384 | 512 | 0.0 | local | English | Open (MIT) | 62.17 MTEB v1 English avg; 51.68 retrieval | 6.5 | 6.5 | 6.5 | 7.0 | Local CPU | https://huggingface.co/BAAI/bge-small-en-v1.5 |
| BAAI | `bge-m3` | 1024 (dense+sparse+multi-vector) | 8192 | 0.0 | local | 100+ | Open (MIT) | no aggregate on card | 7.5 | 7.5 | 7.5 | 7.5 | Local (GPU recommended) | https://huggingface.co/BAAI/bge-m3 |
| Alibaba | `Qwen3-Embedding-0.6B` | 1024 (MRL) | 32000 | 0.0 | local | 100+ | Open (Apache-2.0) | 64.33 MMTEB; 70.70 MTEB Eng v2 | 7.5 | 7.5 | 7.5 | 8.0 | Local (CPU possible, GPU better) | https://huggingface.co/Qwen/Qwen3-Embedding-8B |
| Alibaba | `Qwen3-Embedding-8B` | 4096 (MRL) | 32000 | 0.0 | local | 100+ | Open (Apache-2.0) | 70.58 MMTEB; 75.22 MTEB Eng v2 | 9 | 9 | 8.5 | 8.0 | Local GPU (8B) | https://huggingface.co/Qwen/Qwen3-Embedding-8B |
| Google | `embeddinggemma-2` | 768 (512/256/128) | 8192 | 0.0 | local | 100+ | Open (Apache-2.0) | 61.36 MMTEB v2; 68.46 MTEB Eng v2 | 7 | 7 | 7 | 7.5 | Local CPU/GPU | https://gemma.ai/models/embeddinggemma/model-card-v2/ |
| Nomic | `nomic-embed-text-v1.5` | 768 (MRL) | 8192 | 0.0 | local | English | Open (Apache-2.0) | 62.28 'MTEB' (56-task English era) | 6.5 | 6.5 | 6.5 | 6.5 | Local | https://huggingface.co/nomic-ai/nomic-embed-text-v1.5 |

## 2. Which embedding model for which job

| Use case | Recommended | Why | Watch out for |
|---|---|---|---|
| Company knowledge-base chatbot (this project, ~125k tokens, English) | Keep `bge-small-en-v1.5` now; test `Qwen3-Embedding-0.6B` or `text-embedding-3-small` | Retrieval is already good (Recall@5 0.825) and re-embedding is cheap, so only switch if the project's own benchmark improves | A bigger MTEB score does not guarantee better recall on your documents: measure with `scripts/chunking_eval.py` |
| Product documentation chatbot | `voyage-4` or `gemini-embedding-2` (API); `Qwen3-Embedding-0.6B` (local) | Long inputs (32K / 8K tokens), strong general retrieval | Voyage publishes no MTEB score; Gemini's free tier may use your data |
| Large PDF collections | `gemini-embedding-2` (multimodal: text, image, PDF) or `voyage-4-large` | Native PDF / image input and large token limits avoid lossy text extraction | Cost scales with corpus: 50M tokens ≈ $10 (Gemini) / $6 (Voyage) one-time |
| Multilingual (Hindi, Telugu, etc.) | `Qwen3-Embedding-8B` (open, 70.58 MMTEB) or `gemini-embedding-2` (69.9 MMTEB) | Highest published multilingual scores | The 8B model needs a GPU; check language coverage on your own data |
| Technical documentation / code | `voyage-code-4`, `codestral-embed`, `gemini-embedding-2` (84.0 MTEB code) | Code-tuned | Not needed for this chatbot's content |
| Enterprise RAG (compliance, SLA) | `gemini-embedding-2` / `text-embedding-3-large` on Vertex or Azure; Titan v2 on Bedrock | Cloud SLA (99.5–99.9%), regional residency, enterprise contracts | Lock-in: changing the model means re-embedding everything |

## 3. Full research tables (embeddings, rerankers, vector databases)


All pages were read on **2026-12-10**. Only official sources were used: provider pricing and docs pages, Hugging Face model cards, and vendor model pages.

- "not published" means the official page checked does not give the figure.
- "unverified" means I could not confirm the figure on an official page.
- MTEB scores are **as self-reported on the cited page**. The live MTEB leaderboard (huggingface.co/spaces/mteb/leaderboard and mteb-leaderboard.hf.space) loads its tables with JavaScript, so the fetch tool returned no table rows. No figure below comes from the leaderboard itself.
- Scores from different MTEB versions cannot be compared. MTEB v1 English (56 datasets) is not the same as MTEB English v2, and neither is the same as MMTEB (Multilingual).

---

### Part A: Embedding models

#### A1. Hosted API models

| Provider | Model ID | Status | Dims (default; configurable) | Max input tokens | Price USD / 1M tokens (standard; batch) | Languages | Open weight / licence | MTEB score (version) | Latency | Source (read 2026-12-10) |
|---|---|---|---|---|---|---|---|---|---|---|
| OpenAI | `text-embedding-3-large` | Current. No retirement notice. | 3072; `dimensions` param shortens it (e.g. 256, 1024) | 8192 | $0.13; batch: not listed (Batch endpoint "Supported") | Multilingual. No language list on page. | Closed, API only | 64.6% "MTEB". OpenAI's own figure. Version not stated (it is the 2024 MTEB v1 English average). | not published | https://developers.openai.com/api/docs/pricing ; https://developers.openai.com/api/docs/guides/embeddings ; https://developers.openai.com/api/docs/models/text-embedding-3-large |
| OpenAI | `text-embedding-3-small` | Current | 1536; `dimensions` param | 8192 | $0.02; batch: not listed | Not listed | Closed, API only | 62.3% "MTEB" (version not stated) | not published | same as above |
| OpenAI | `text-embedding-ada-002` | Legacy. Still priced. | 1536 (not stated on page) | 8192 | $0.10; batch: not listed | Not listed | Closed | 61.0% "MTEB" (version not stated) | not published | same as above |
| Google (Gemini API / AI Studio) | `gemini-embedding-2` | Stable (docs). Updated April 2026. Multimodal: text, image, video, audio, PDF. | 3072; 128 to 3072 via `output_dimensionality` (recommended 768/1536/3072). Truncated outputs are auto-normalized. | 8192 | Text $0.20; batch $0.10. Free tier on standard. | 100+ | Closed | **69.9 MTEB (Multilingual) Mean (Task)**; 84.0 MTEB (Code) Mean (Task). Source: DeepMind model page. | not published | https://aistudio.google.com/docs/pricing ; https://aistudio.google.com/docs/embeddings ; https://deepmind.google/models/gemini/embedding/ |
| Google (Gemini API / Vertex) | `gemini-embedding-001` | Stable. Updated June 2025. Text only. | 3072; 128 to 3072. Normalize manually below 3072. | 2048 | $0.15; batch $0.075. Free tier on standard. | Multilingual (Vertex language list) | Closed | **68.4 MTEB (Multilingual) Mean (Task)** (DeepMind page). The embeddings doc also lists scores by dimension: 3072 n/a; 2048 = 68.16, 1536 = 68.17, 768 = 67.99, 512 = 67.55, 256 = 66.19, 128 = 63.31. The doc does not say which model these are for. | not published | same as above ; https://docs.cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-text-embeddings |
| Google Vertex | `text-embedding-005` | Listed. Google says gemini-embedding-001 is "designed to replace" it. | up to 768 | 2048 | Vertex price not checked (unverified) | English | Closed | not published | not published | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-text-embeddings |
| Google Vertex | `text-multilingual-embedding-002` | Listed. Replacement: gemini-embedding-001. | up to 768 | 2048 | unverified | Multilingual | Closed | not published | not published | same |
| Cohere | `embed-v5.0-pro` | Latest (Embed 5) | 2048; Matryoshka 256/512/768/1024/1536/2048; float/int8/binary | 128k | **Not on cohere.com/pricing** (no figures shown). Third-party blogs report $0.12 (unverified). | 100+ | Not stated. About 2.4B params. Cohere API, Model Vault, Microsoft Foundry, SageMaker, OpenRouter. | not published | not published | https://docs.cohere.com/docs/cohere-embed ; https://docs.cohere.com/docs/models ; https://cohere.com/pricing |
| Cohere | `embed-v5.0-fast` | Latest. Same embedding space as Pro (index with Pro, query with Fast). | same as Pro | 128k | Not on official page. Third-party blogs report $0.08 (unverified). | 100+ | Not stated. About 1B params. | not published | not published (marketed as "low latency") | same |
| Cohere | `embed-v4.0` | Listed under "Latest". No deprecation. Text plus images. | 1536; 256/512/1024/1536 | 128k | Not on official page. Third-party blogs report $0.12 text (unverified). | Not specified on page | Closed | not published | not published | same |
| Cohere | `embed-english-v3.0` / `embed-english-light-v3.0` | Listed. No deprecation date (v2 retired 2026-04-04). | 1024 / 384 | 512 | Not on official page. AWS Bedrock example: $0.0001 per 1k tokens = $0.10/1M (Bedrock, unverified as list rate). | English | Closed | not published | not published | https://docs.cohere.com/docs/cohere-embed ; https://docs.cohere.com/docs/deprecations ; https://aws.amazon.com/bedrock/pricing/ |
| Cohere | `embed-multilingual-v3.0` / `embed-multilingual-light-v3.0` | Listed | 1024 / 384 | 512 | as above | 100+ | Closed | not published | not published | same |
| Voyage AI | `voyage-4-large` | Current | 1024; 256/512/2048 | 32,000 | $0.12; batch 33% off. 200M free tokens. | Multilingual | Closed | not published (Voyage does not report MTEB) | not published | https://docs.voyageai.com/docs/pricing ; https://docs.voyageai.com/docs/embeddings |
| Voyage AI | `voyage-4` | Current | 1024; 256/512/2048 | 32,000 | $0.06; batch 33% off; 200M free | Multilingual | Closed | not published. The DeepMind page lists voyage-3.5 at 58.5 MMTEB (Google's figure). | not published | same |
| Voyage AI | `voyage-4-lite` | Current | 1024; 256/512/2048 | 32,000 | $0.02; batch 33% off; 200M free | Not stated | Closed | not published | not published | same |
| Voyage AI | `voyage-code-4` / `voyage-context-4` | Current | 1024; 256/512/2048 | 32,000 | $0.12 each; batch 33% off | Not stated | Closed | not published | not published | same |
| Voyage AI | `voyage-finance-2` / `voyage-law-2` | Current | 1024 | 32,000 / 16,000 | $0.12; 50M free | Not stated | Closed | not published | not published | same |
| Voyage AI | `voyage-3.5`, `voyage-3.5-lite`, `voyage-3-large` | Legacy. Still accessible. No free tokens. | 1024; 256/512/2048 | 32,000 | $0.06 / $0.02 / $0.18 | 3.5 and 3-large: multilingual | Closed | not published | not published | same |
| Mistral | `mistral-embed` (`mistral-embed-2312`) | GA | 1024 (fixed) | 8K | $0.10; batch: page says batch is 50% off in general, so $0.05 (derived, not shown per model) | Not stated | Closed | not published | not published | https://docs.mistral.ai/models/mistral-embed-23-12 ; https://docs.mistral.ai/inference/embeddings/text-embeddings ; https://docs.mistral.ai/inference/pricing ; https://mistral.ai/pricing |
| Mistral | `codestral-embed` (`codestral-embed-2505`) | GA | 1536 default; any n up to 3072; int8/uint8/binary | 8K | $0.15; batch about $0.075 (derived from the general 50% rule) | Code | Closed | not published | not published | https://docs.mistral.ai/models/codestral-embed-25-05 ; https://docs.mistral.ai/inference/embeddings/code-embeddings |
| Amazon (Bedrock) | `amazon.titan-embed-text-v2:0` | Active (on-demand and provisioned) | 1024; 512, 256 | 8,192 (50,000 chars) | $0.02 (= $0.00002 per 1k, from an AWS ML blog; the Bedrock pricing page section did not render, so unverified as current) | English-optimized, plus about 100 languages ("100+ in preview") | Closed | not published | not published | https://docs.aws.amazon.com/bedrock/latest/userguide/titan-embedding-models.html ; https://aws.amazon.com/blogs/machine-learning/get-started-with-amazon-titan-text-embeddings-v2-a-new-state-of-the-art-embeddings-model-on-amazon-bedrock/ |
| Amazon | Nova 2 Multimodal Embeddings | Exists | unverified | unverified | unverified | unverified | Closed | 63.8 MMTEB Mean (Task), labelled "self-reported" on Google's DeepMind page | not published | https://deepmind.google/models/gemini/embedding/ |
| Jina AI (API) | `jina-embeddings-v5-text-small` | Current | 1024; Matryoshka 32/64/128/256/512/768/1024 | 32,768 | API pricing is token-based, but jina.ai shows no per-1M price. Free key with free tokens (amount not stated). Enterprise sales via Elastic. | 119+ | Open weights, **CC BY-NC 4.0** (commercial use: contact Jina). 677M params. | **71.7 MTEB English v2 avg; 67.7 MMTEB** (model card) | not published | https://huggingface.co/jinaai/jina-embeddings-v5-text-small ; https://jina.ai/embeddings/ |
| Jina AI | `jina-embeddings-v5-text-nano` | Current | Matryoshka down to 32 | 8,192 | as above | 15 named languages | Open (licence not checked, unverified). 239M params. | not checked | not published | https://jina.ai/embeddings/ |
| Jina AI | `jina-embeddings-v5-omni-small` / `-omni-nano` | Current (multimodal) | 1024 / 768 | 32,768 / 8,192 | as above | Multilingual | unverified | not checked | not published | https://jina.ai/embeddings/ |
| Jina AI | `jina-embeddings-v4` | Older. API free but throttled ("not for production"). | not stated | 32,768 | free (throttled) | not stated | Qwen Research License (non-commercial). 3.8B params. | not checked | not published | https://jina.ai/embeddings/ |
| Jina AI | `jina-embeddings-v3` | Older | 1024 (unverified; HF card too large to fetch) | 8,192 | token-based | 89 | Licence unverified | not checked | not published | https://jina.ai/embeddings/ |

#### A2. Open-weight / local models (free to self-host; cost is your own compute)

| Model ID (HF) | Status | Dims (default; MRL) | Max tokens | Languages | Licence | Params | Benchmark score (version, as on the card) | Hosted price, if any | Source (read 2026-12-10) |
|---|---|---|---|---|---|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | Maintained | 384 | 512 | English | MIT (commercial use OK) | about 33M (not on card, unverified) | **62.17 MTEB v1 English avg (56 datasets); 51.68 Retrieval (15)** | n/a | https://huggingface.co/BAAI/bge-small-en-v1.5 |
| `BAAI/bge-base-en-v1.5` | Maintained | 768 | 512 | English | MIT | unverified | **63.55 avg (56); 53.25 Retrieval** (MTEB v1 English) | n/a | same card (table) |
| `BAAI/bge-large-en-v1.5` | Maintained | 1024 | 512 | English | MIT | unverified | **64.23 avg (56); 54.29 Retrieval** (MTEB v1 English) | n/a | same card (table) |
| `BAAI/bge-m3` | Maintained | 1024 (dense, sparse and multi-vector) | 8192 | 100+ | MIT | not stated (about 568M, unverified) | No aggregate MTEB on card. Per-task only (e.g. ArguAna 54.04, MTEB v1.12.75). MIRACL shown only as an image. Nomic's card lists BGE-M3 MIRACL 69.20. | n/a | https://huggingface.co/BAAI/bge-m3 |
| `Qwen/Qwen3-Embedding-0.6B` | Current | 1024; MRL yes | 32K | 100+ | Apache-2.0 | 0.6B | **64.33 MMTEB mean (task); 70.70 MTEB English v2 mean; 61.83 Eng v2 retrieval; 66.33 C-MTEB** | n/a | https://huggingface.co/Qwen/Qwen3-Embedding-8B (comparison table) |
| `Qwen/Qwen3-Embedding-4B` | Current | 2560; MRL | 32K | 100+ | Apache-2.0 | 4B | **69.45 MMTEB; 74.60 Eng v2; 68.46 Eng v2 retrieval** | n/a | same |
| `Qwen/Qwen3-Embedding-8B` | Current | 4096; MRL | 32K | 100+ | Apache-2.0 | 8B | **70.58 MMTEB mean (task)**, ranked No. 1 on 2025-06-05. 70.88 MMTEB retrieval; **75.22 Eng v2**; 69.44 Eng v2 retrieval; 73.84 C-MTEB. | n/a | same |
| `google/embeddinggemma-2` | Current | 768; 512/256/128 | 8,192 | 100+ | Apache 2.0 | 740M total (130M text backbone) | **61.36 MMTEB v2; 68.46 MTEB English v2; 78.68 MTEB code v1** (768d) | n/a | https://gemma.ai/models/embeddinggemma/model-card-v2/ |
| `voyageai/voyage-4-nano` | Open weights. Shares the voyage-4 embedding space. | 2048; 1024/512/256 | 32,000 | Multilingual | Apache 2.0 | about 0.3B | not published (card links to a Voyage blog) | n/a | https://huggingface.co/voyageai/voyage-4-nano ; https://docs.voyageai.com/docs/embeddings |
| `nomic-ai/nomic-embed-text-v1.5` | Maintained | 768; 512/256/128/64 | 8192 | English | Apache-2.0 | about 0.1B | **62.28 "MTEB"** at 768d (version not stated; 56-task English era). 256d = 61.04. | Nomic API price not checked | https://huggingface.co/nomic-ai/nomic-embed-text-v1.5 |
| `nomic-ai/nomic-embed-text-v2-moe` | Current | 768; down to 256 | 512 | about 100 | Apache-2.0 | 475M (305M active) | BEIR 52.86; MIRACL 65.80; MTEB not published | n/a | https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | Current | 1024; MRL 256 | 8192 | 74 | Apache-2.0 | 568M (303M non-embedding) | BEIR(15) NDCG@10 **55.6**; MIRACL(4) 55.8; CLEF focused 52.9 / full 54.3. At 256d: 54.3 / 54.3 / 51.9 / 53.4. Aggregate MTEB not on card. | Weaviate hosts m-v2.0 at $0.040/1M | https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0 |
| `Snowflake/snowflake-arctic-embed-m-v2.0` | Current | unverified | unverified | multilingual | Apache-2.0 (unverified) | unverified | not checked | Weaviate $0.040/1M | https://weaviate.io/pricing |
| `intfloat/multilingual-e5-large` | Maintained (2023) | 1024 | 512 | about 100 (94 in metadata) | MIT | not stated | Mr. TyDi avg MRR@10 **70.5**. MTEB aggregate not on card. | Pinecone hosted: $0.08/1M | https://huggingface.co/intfloat/multilingual-e5-large ; https://www.pinecone.io/pricing/ |
| `intfloat/multilingual-e5-large-instruct` | Maintained | 1024 | 512 | about 100 (94 in metadata) | MIT | not stated | Per-task only. Aggregate not published on card. | n/a | https://huggingface.co/intfloat/multilingual-e5-large-instruct |
| Pinecone-hosted `llama-text-embed-v2` | Hosted only | unverified | unverified | unverified | n/a | n/a | not checked | $0.16/1M (Pinecone) | https://www.pinecone.io/pricing/ |

---

### Part B: Rerankers

| Model | Status | Price | Max tokens | Languages | Licence / deploy | Published benchmark | Source (read 2026-12-10) |
|---|---|---|---|---|---|---|---|
| Cohere `rerank-v5.0-pro` | Latest. Cohere recommends it for new projects. Context Focus, calibrated scores. | **Not on cohere.com/pricing.** Third-party blogs report $2.50 per 1k searches (unverified). A search is 1 query with up to 100 docs. | 32k | Multilingual | Closed. API. | not published | https://docs.cohere.com/docs/models ; https://cohere.com/pricing |
| Cohere `rerank-v5.0-fast` | Latest | Third-party blogs report $1.00 per 1k searches (unverified) | 32k | Multilingual | Closed | not published | same |
| Cohere `rerank-v4.0-pro` / `-fast` | "Previous generation" | Third-party blogs report $2.50 / $2.00 per 1k (unverified). Pinecone hosts `cohere-rerank-4-fast` at $2 per 1k rerank units (official Pinecone page). | 32k | Multilingual | Closed | not published | https://docs.cohere.com/docs/rerank ; https://www.pinecone.io/pricing/ |
| Cohere `rerank-v3.5` | Legacy (inferred) | **$2.00 per 1k queries on AWS Bedrock** (official AWS page) | 4k | Same languages as embed-multilingual-v3 | Closed | not published | https://aws.amazon.com/bedrock/pricing/ ; https://docs.cohere.com/docs/rerank |
| Voyage `rerank-3` | Current, recommended | $0.05 per 1M tokens; batch 33% off; 200M free | 32,000 (query + doc); query up to 8,000 | Not stated | Closed | not published | https://docs.voyageai.com/docs/reranker ; https://docs.voyageai.com/docs/pricing |
| Voyage `rerank-3-lite` | Current | $0.02 per 1M; 200M free | 32,000 | Not stated | Closed | not published | same |
| Voyage `rerank-2.5` / `-2.5-lite` | Older. Still accessible. | $0.05 / $0.02 per 1M (no free tokens) | 32,000 | Multilingual | Closed | not published | same |
| Jina `jina-reranker-v3.5` | Current (successor to v3) | Jina API token-based. No per-1M price published on jina.ai. | 131K context | Multilingual (no list) | **CC BY-NC 4.0**. Also on AWS and Azure. 0.6B (Qwen3-0.6B). | nDCG@10: BEIR **63.20**, MIRACL 74.11, RTEB 70.95, Struct-IR 48.3 | https://huggingface.co/jinaai/jina-reranker-v3.5 |
| Jina `jina-reranker-v3` | Superseded by v3.5 | as above | 131K; 64 docs per call | Multilingual | CC BY-NC 4.0; 0.6B | BEIR 61.94; MIRACL 66.83; MKQA 67.92; CoIR 70.64 (v3.5 card lists BEIR 62.10) | https://huggingface.co/jinaai/jina-reranker-v3 |
| `BAAI/bge-reranker-v2-m3` | Maintained | Free locally. Pinecone hosted: $2 per 1k requests (500 per month free on Starter). | Not stated on card (example uses 512) | Multilingual | Apache-2.0; 0.6B (bge-m3 backbone) | Charts only (BEIR, CMTEB-retrieval, MIRACL). No numbers in text. | https://huggingface.co/BAAI/bge-reranker-v2-m3 ; https://www.pinecone.io/pricing/ |
| `cross-encoder/ms-marco-MiniLM-L6-v2` (project's current reranker) | Maintained | Free (local) | Not stated on card (512 is the usual BERT limit, unverified) | English | Apache-2.0; 22.7M params | **NDCG@10 TREC DL19 74.30; MRR@10 MS MARCO dev 39.01; 1800 docs/sec on V100** | https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 |
| `mixedbread-ai/mxbai-rerank-large-v2` | Current (open) | Free locally. Mixedbread's own pricing page has no standalone rerank API price (only search+rerank at $7.50 per 1k queries). | "Long-context", no number | 100+ (109 in metadata) | Apache-2.0; about 1.5B to 2B | BEIR avg **57.49**; Multilingual 29.79; Chinese 84.16; Code 32.05; latency 0.89 s (A100) | https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2 ; https://www.mixedbread.com/pricing |
| `mixedbread-ai/mxbai-rerank-base-v2` | Current (open) | Free locally | as above | as above | Apache-2.0 (per large-v2 card table, unverified on its own card) | BEIR 55.57; latency 0.67 s (A100) | same |
| Pinecone `pinecone-rerank-v0` | Hosted | $2 per 1k requests (Standard/Enterprise only) | unverified | unverified | Closed | not checked | https://www.pinecone.io/pricing/ |

---

### Part C: Vector databases

| DB | Pricing model | Free tier | Paid entry | Source (read 2026-12-10) |
|---|---|---|---|---|
| Pinecone | Serverless usage: storage $0.33/GB-mo, read units $16 to $18 per 1M, write units $4 to $4.50 per 1M (Standard). Monthly minimums apply. | Starter: 2 GB, 1M RU/mo, 2M WU/mo, 5 indexes, 5M embedding tokens/mo, 500 bge-reranker requests/mo. Hard caps. | Builder $20/mo flat; Standard $50/mo minimum; Enterprise $500/mo minimum | https://www.pinecone.io/pricing/ |
| Qdrant Cloud | Usage-based, billed hourly (vCPU, RAM, disk, backups) | Free forever: 1 node, 0.5 vCPU, 1 GB RAM, 4 GB disk | Standard: usage-based, no list price shown (calculator). Premium has a minimum spend. Hybrid and Private: contact sales. OSS is self-hostable. | https://qdrant.tech/pricing/ |
| Weaviate Cloud | Vector dimensions (from $0.00465 per 1M on Flex) + storage (from $0.12/GiB) + backup | Free sandbox: 100k objects, 1 GB RAM, 10 GB disk, 1 collection, no backups | Flex from $45/mo; Premium by contract | https://weaviate.io/pricing |
| Zilliz Cloud (managed Milvus) | Serverless (vCU-based, rates not shown on page) or Dedicated | Free: 5 GB storage, 2.5M vCU/mo, 5 collections | Dedicated Standard from $126/mo; Enterprise from $197/mo. Per-1M-vector (768d): from $63 performance / $16 capacity / $5 tiered. Milvus OSS is self-hostable. | https://zilliz.com/pricing |
| pgvector (on managed Postgres, e.g. Supabase) | Extension is free. You pay for the Postgres instance. | Supabase Free: 500 MB DB per project, 2 active projects, pauses after 1 week idle | Supabase Pro from $25/mo (includes $10 compute credit, 8 GB disk, then $0.125/GB). pgvector v1.0.0. HNSW index limits: vector up to 2,000 dims, halfvec up to 4,000 dims. pgvector inclusion is not mentioned on Supabase's pricing page. | https://supabase.com/pricing ; https://github.com/pgvector/pgvector |
| Chroma | Self-hosted OSS: free. Chroma Cloud usage: write $2.50/GiB, storage $0.33/GiB-mo, query $0.0075/TiB, network $0.09/GiB. | Starter: $0 plus usage, $5 free credits per month | Team $250/mo (includes $100 credits); Enterprise custom | https://www.trychroma.com/pricing |

Licence notes, not verified on the pages above: Chroma OSS is Apache-2.0 and pgvector uses the PostgreSQL licence. The pages I read did not name either licence.

