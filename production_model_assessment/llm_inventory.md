# LLM Inventory

Production LLMs from OpenAI, Anthropic, Google, xAI, DeepSeek, Mistral, Alibaba Qwen, Cohere, Meta, Microsoft and the
open-model hosts (Groq, Cerebras, Together, Fireworks, Azure, Bedrock). All prices and specs were read on official pages
on **2026-12-10**; every row names its source.

**How to read this document**

- **Status classes:** *GA / stable / active* = current production; *preview* = may change or be withdrawn;
  *deprecated* = still callable with a shutdown date; *retired* = gone. Only GA models are in the shortlist.
- **Time to first token and tokens/s:** OpenAI, Anthropic and Google publish **no absolute speed figures**, only relative
  claims ("30% faster"). Groq and Cerebras publish speeds for their hosted open models (Groq `gpt-oss-120b` ~500 tok/s,
  Cerebras ~3,000 tok/s). Speeds measured in this project are in `performance_scorecard.md`.
- **Ratings marked \*** are an **engineering assessment** for this RAG use case (method in `performance_scorecard.md`).
  They are **not** official benchmark results. Official benchmark numbers are quoted as published in the full tables
  below, and they are not comparable across vendors (different harnesses and settings).
- **What the brief assumed vs what the code uses:** the brief mentions "Claude Sonnet 4.5"; that model was **retired on
  2026-11-30** (Anthropic deprecations page). The code is configured for `claude-opus-5-5`, but the Anthropic account
  has no credit, so the live chatbot actually answers with **Groq `openai/gpt-oss-120b`**, falling back to `gpt-oss-20b`.

## 1. Production shortlist (GA models, for the cost and recommendation work)

| Provider | Model id | Category | Status | Context | Input $/1M | Cached $/1M | Output $/1M | Batch | Deployment | Reasoning* | RAG* | Factual* | Halluc. resist.* | Overall* | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OpenAI | `gpt-6.2-astra` | large / reasoning | GA flagship | 1.05M | 8.0 | 0.4 | 40.0 | 50% off | API, Azure | 10 | 9 | 9 | 9 | 7.5 | https://developers.openai.com/api/docs/pricing |
| OpenAI | `gpt-6.2-sol` | medium-large / reasoning | GA flagship | 1.05M | 2.0 | 0.1 | 10.0 | 50% off | API, Azure | 9 | 9 | 9 | 8 | 8.5 | https://developers.openai.com/api/docs/pricing |
| OpenAI | `gpt-6.1-terra` | medium / reasoning | GA flagship | 1.05M | 1.0 | 0.05 | 5.0 | 50% off | API, Azure | 8 | 8.5 | 8.5 | 8 | 8.5 | https://developers.openai.com/api/docs/pricing |
| OpenAI | `gpt-6-luna` | small | GA flagship | 1.05M | 0.1 | 0.01 | 0.5 | 50% off | API, Azure, India residency | 6.5 | 7.5 | 7 | 7 | 8.5 | https://developers.openai.com/api/docs/pricing |
| OpenAI | `gpt-5.4-mini` | small | GA (previous gen) | 400K | 0.75 | 0.075 | 4.5 | 50% off | API, Azure | 6.5 | 7 | 7 | 7 | 6.0 | https://developers.openai.com/api/docs/pricing |
| Anthropic | `claude-fable-5-2` | large / reasoning | Active (>= 2027-11-09) | 1M | 8.0 | 0.2 | 40.0 | 50% off | API, Bedrock, Vertex, Foundry | 10 | 9 | 9 | 9 | 7.5 | https://platform.claude.com/docs/en/about-claude/pricing |
| Anthropic | `claude-opus-5-5` | large / reasoning | Active (>= 2027-09-22) | 1M | 4.0 | 0.2 | 20.0 | 50% off | API, Bedrock, Vertex, Foundry | 9.5 | 9 | 9 | 9 | 8.0 | https://platform.claude.com/docs/en/about-claude/pricing |
| Anthropic | `claude-sonnet-5-5` | medium | Active (>= 2027-09-28) | 1M | 2.0 | 0.1 | 10.0 | 50% off | API, Bedrock, Vertex, Foundry | 9 | 9 | 8.5 | 8.5 | 8.5 | https://platform.claude.com/docs/en/about-claude/pricing |
| Anthropic | `claude-haiku-5-5` | small | Active (>= 2027-10-07) | 1M | 0.1 | 0.01 | 0.5 | 50% off (<=100K prompt) | API, Bedrock, Vertex, Foundry | 7 | 8 | 7.5 | 7.5 | 8.5 | https://platform.claude.com/docs/en/about-claude/pricing |
| Google | `gemini-4-carbon` | large / reasoning | Stable (2026-11-10) | 1.05M | 4.0 | 0.2 | 20.0 | 50% off | Gemini API, Vertex | 9.5 | 8.5 | 8.5 | 8 | 7.5 | https://aistudio.google.com/docs/pricing |
| Google | `gemini-4-neon` | large | Stable (2026-11-18) | 1.05M | 3.0 | 0.15 | 15.0 | 50% off | Gemini API, Vertex | 9 | 8.5 | 8.5 | 8 | 7.5 | https://aistudio.google.com/docs/pricing |
| Google | `gemini-4-hydrogen` | medium | Stable (2026-11-12) | 1.05M | 1.5 | 0.075 | 7.5 | 50% off | Gemini API (free tier), Vertex | 8 | 8 | 8 | 7.5 | 8.0 | https://aistudio.google.com/docs/pricing |
| Google | `gemini-3.8-flash` | medium | Stable; price doubles 2027-01-01 | 1.05M | 1.5 | 0.15 | 7.5 | 50% off | Gemini API (free tier), Vertex | 7.5 | 7.5 | 7.5 | 7 | 6.5 | https://aistudio.google.com/docs/pricing |
| Google | `gemini-3.5-flash-lite` | small | Stable | 1.05M | 0.3 | 0.03 | 2.5 | 50% off | Gemini API (free tier), Vertex | 6 | 7 | 6.5 | 6.5 | 7.0 | https://aistudio.google.com/docs/pricing |
| xAI | `grok-4.7` | large / reasoning | GA | 500K | 2.0 | 0.5 | 6.0 | 20% off | API, Azure | 8.5 | 8 | 7.5 | 7 | 7.0 | https://docs.grok.com/docs/models |
| xAI | `grok-4.3` | medium / reasoning | GA | 1M | 1.25 | 0.2 | 2.5 | 20% off | API, Azure | 7.5 | 7.5 | 7 | 7 | 7.0 | https://docs.grok.com/docs/models |
| DeepSeek | `deepseek-flash (V4.1-Flash-1017)` | medium-large, open (MIT) | GA | 1M | 0.3 | 0.006 | 1.2 | off-peak 50% | API (data in PRC), open weights, Together, Fireworks | 8 | 7.5 | 7.5 | 7 | 6.0 | https://api-docs.deepseek.com/quick_start/pricing |
| DeepSeek | `deepseek-v4-pro` | large reasoning, open (MIT) | GA | 1M | 1.32 | 0.044 | 3.96 | off-peak 50% | API (data in PRC), open weights, Azure | 9 | 8 | 8 | 7.5 | 6.5 | https://api-docs.deepseek.com/quick_start/pricing |
| Mistral | `mistral-large-4-0` | large, open weights | GA (v26.10) | 1M | 0.7 | 0.07 | 2.1 | 50% off | API (EU endpoint), Azure, self-host | 8 | 8 | 7.5 | 7.5 | 7.5 | https://docs.mistral.ai/inference/pricing |
| Mistral | `mistral-small-4-0` | medium, Apache-2.0 | GA (v26.03) | 256K | 0.15 | n/p | 0.6 | 50% off | API, self-host, NIM | 6.5 | 7 | 6.5 | 6.5 | 7.5 | https://docs.mistral.ai/inference/pricing |
| Alibaba | `qwen4-max` | large reasoning | GA | 1M | 1.5 | 0.15 | 4.5 | 50% (Beijing only) | Model Studio Intl, Together, Fireworks | 8.5 | 8 | 7.5 | 7 | 7.0 | https://www.alibabacloud.com/help/en/model-studio/model-pricing |
| Alibaba | `qwen3.8-flash` | small | GA | 1M | 0.15 | 0.015 | 0.47 | n/p | Model Studio Intl, Together | 6 | 6.5 | 6.5 | 6 | 6.5 | https://www.alibabacloud.com/help/en/model-studio/model-pricing |
| Cohere | `command-a-plus-05-2026` | large MoE, open (Apache-2.0) | GA | 128K | 0.8 | n/p | 3.2 | n/p | Azure (Cohere price not listed), self-host | 7.5 | 8 | 7.5 | 7.5 | 7.0 | https://prices.azure.com (Azure retail prices API, eastus2 Global) |
| Groq (OpenAI open weights) | `openai/gpt-oss-120b` | large reasoning, Apache-2.0 | Production (CURRENT) | 131K | 0.33 | 0.17 | 0.71 | 50% off (Developer) | Groq, Cerebras, Azure, Bedrock, self-host | 7.5 | 7.5 | 7.5 | 7.5 | 7.5 | https://console.groq.com/docs/model/openai/gpt-oss-120b |
| Groq (OpenAI open weights) | `openai/gpt-oss-20b` | small reasoning, Apache-2.0 | Production (CURRENT fallback) | 131K | 0.17 | 0.09 | 0.36 | 50% off (Developer) | Groq, Bedrock, self-host (16 GB GPU) | 6 | 6.5 | 6.5 | 6.5 | 6.5 | https://console.groq.com/docs/model/openai/gpt-oss-20b |
| Cerebras (OpenAI open weights) | `gpt-oss-120b` | large reasoning, Apache-2.0 | GA | 131K (paid) | 0.35 | n/p | 0.75 | n/p | Cerebras | 7.5 | 7.5 | 7.5 | 7.5 | 7.5 | https://inference-docs.cerebras.ai/models/openai-oss |
| Meta (via Together) | `Muse Spark Open 816B-A42B` | large reasoning, open (Muse licence) | GA (2026-10-15) | 1M | 1.25 | 0.15 | 4.25 | Spot 50% (Fireworks) | Together, Fireworks, self-host (multi-GPU) | 8.5 | 8 | 7.5 | 7.5 | 7.0 | https://www.together.ai/pricing |
| Microsoft (Azure) | `Phi-4` | small, open (MIT) | GA | n/p | 0.125 | n/p | 0.5 | n/p | Azure, self-host | 5.5 | 6 | 6 | 6 | 6.0 | https://prices.azure.com (Azure retail prices API, eastus2 Global) |

Notes:
- `claude-haiku-5-5` costs $0.10 / $0.50 for prompts of 100K tokens or less (always true here) and $0.50 / $2.50 above.
- `gemini-3.8-flash` is shown at its **2027-01-01** price ($1.50 / $7.50); it is $0.75 / $3.75 until 2026-12-31.
- Groq **raised** `gpt-oss` prices around 2026-12-01 (120b: from $0.15 / $0.60 to **$0.33 / $0.71**). `.env`
  `OPENAI_PRICE_*` / `LLM_PRICE_*` should be updated so the cost dashboard stays correct.
- Excluded from the shortlist: models shutting down within ~3 months (OpenAI `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `o3`
  on **2026-12-11**; `gpt-4o` / `gpt-4.1` snapshots on 2027-01-14; `gemini-4-argon` on 2026-12-15; `claude-opus-4-5` on
  2027-01-22), and Groq's Llama models (shut down 2026-08-16).

## 2. Full inventory: OpenAI, Anthropic, Google


All pages were read on **2026-12-10**. Prices are in USD per 1M tokens. Only official provider pages were used (openai.com, developers.openai.com, anthropic.com, platform.claude.com, aistudio.google.com, deepmind.google, cloud.google.com, learn.microsoft.com). "unverified" means the official page did not give the value. "not published" means the provider gives no such figure.

Main source URLs (each row also names its URL):
- OA-PRICE = https://developers.openai.com/api/docs/pricing (platform.openai.com/docs/pricing redirects here)
- OA-MODEL = https://developers.openai.com/api/docs/models/<model-id> (one page per model)
- OA-ALL = https://developers.openai.com/api/docs/models/all
- OA-DEP = https://developers.openai.com/api/docs/deprecations
- AN-MODELS = https://platform.claude.com/docs/en/about-claude/models/overview
- AN-PRICE = https://platform.claude.com/docs/en/about-claude/pricing
- AN-DEP = https://platform.claude.com/docs/en/about-claude/model-deprecations
- G-PRICE = https://aistudio.google.com/docs/pricing (ai.google.dev/gemini-api/docs/pricing redirects here)
- G-MODEL = https://aistudio.google.com/docs/models/<model-code>
- G-MODELS = https://aistudio.google.com/docs/models
- G-DEP = https://aistudio.google.com/docs/deprecations
- VTX = https://cloud.google.com/vertex-ai/generative-ai/pricing (now titled "Gemini platform pricing")

---

### 1. OpenAI

#### 1a. Current models: specs and Standard prices

All models in this table support the Chat Completions, Responses and Batch endpoints (per OA-MODEL). Context windows of 1,050,000 tokens have a 922,000-token max input where the page says so. Long context means more than 272K input tokens: input and cached-input prices double and output costs 1.5x for the whole request.

| Model id | Family | Category | Status | Context / max input | Max output | Knowledge cutoff | Input | Cached input | Output | Long ctx (>272K) in / cached / out | Batch in / cached / out | Other tiers | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-6.2-astra | GPT-6.2 | large / reasoning flagship (no `none` effort) | GA (flagship) | 1,050,000 / 922,000 | 128,000 | 2026-05-18 | 8.00 | 0.40 (30-min cache write $10) | 40.00 | 16.00 / 0.80 / 60.00 | 4.00 / 0.20 / 20.00 | Fast 16/0.80/80; Ultrafast 3x Standard until 2027-02-28; no Flex listed | OA-PRICE; OA-MODEL gpt-6.2-astra |
| gpt-6.2-sol | GPT-6.2 | medium-large / reasoning (no `none` effort) | GA (flagship) | 1,050,000 / 922,000 | 128,000 | 2026-06-01 | 2.00 | 0.10 (cache write $2.50 for 30 min, $5 for 12 h) | 10.00 | 4.00 / 0.20 / 15.00 | 1.00 / 0.05 / 5.00 | Fast 4/0.20/20; Ultrafast 3x until 2027-02-28, then 6x from 2027-03-01 | OA-PRICE; OA-MODEL gpt-6.2-sol |
| gpt-6.1-terra | GPT-6.1 | medium / reasoning (effort none to max) | GA (flagship) | 1,050,000 / 922,000 | 128,000 | 2026-06-01 | 1.00 | 0.05 (cache write $1.25 for 30 min, $2.50 for 12 h) | 5.00 | 2.00 / 0.10 / 7.50 | 0.50 / 0.025 / 2.50 | Flex = Batch; Fast 2/0.10/10 | OA-PRICE; OA-MODEL gpt-6.1-terra |
| gpt-6-luna | GPT-6 | small / reasoning (effort none to max) | GA (flagship) | 1,050,000 / 922,000 | 128,000 | 2026-05-18 | 0.10 | 0.01 (cache write $0.125) | 0.50 | 0.20 / 0.02 / 0.75 | 0.05 / 0.005 / 0.25 | Flex = Batch; Fast 0.20/0.02/1.00 | OA-PRICE; OA-MODEL gpt-6-luna |
| gpt-6-astra | GPT-6 | large / reasoning (effort low to max) | GA (previous) | 1,050,000 / 922,000 | 128,000 | 2026-04-30 | 10.00 | 1.00 | 50.00 | 20.00 / 2.00 / 75.00 | 5.00 / 0.50 / 25.00 | Flex = Batch; Fast 20/2/100 | OA-PRICE; OA-MODEL gpt-6-astra |
| gpt-6.1-sol | GPT-6.1 | medium-large / reasoning | GA (previous) | 1,050,000 / 922,000 | 128,000 | 2026-04-30 | 2.00 | 0.10 | 10.00 | 4.00 / 0.20 / 15.00 | 1.00 / 0.05 / 5.00 | Flex = Batch; Fast 4/0.20/20 | OA-PRICE; OA-MODEL gpt-6.1-sol |
| gpt-6-sol | GPT-6 | medium-large / reasoning | GA (previous) | 1,050,000 / 922,000 | 128,000 | 2026-04-20 | 2.00 | 0.20 | 10.00 | 4.00 / 0.40 / 15.00 | 1.00 / 0.10 / 5.00 | Flex = Batch; Fast 4/0.40/20 | OA-PRICE; OA-MODEL gpt-6-sol |
| gpt-5.6-sol | GPT-5.6 | large / reasoning | GA (previous) | 1,050,000 / 922,000 | 128,000 | 2026-02-16 | 5.00 | 0.50 | 30.00 | 10.00 / 1.00 / 45.00 | 2.50 / 0.25 / 15.00 | Flex = Batch; Fast 10/1/60 | OA-PRICE; OA-MODEL gpt-5.6-sol |
| gpt-5.6-terra | GPT-5.6 | medium / reasoning | GA (previous) | 1,050,000 / 922,000 | 128,000 | 2026-02-16 | 2.00 | 0.20 | 12.00 | 4.00 / 0.40 / 18.00 | 1.00 / 0.10 / 6.00 | Flex = Batch; Fast 4/0.40/24 | OA-PRICE; OA-MODEL gpt-5.6-terra |
| gpt-5.6-luna | GPT-5.6 | small / reasoning | GA (previous) | 1,050,000 / 922,000 | 128,000 | 2026-02-16 | 0.20 | 0.02 | 1.20 | 0.40 / 0.04 / 1.80 | 0.10 / 0.01 / 0.60 | Flex = Batch; Fast 0.40/0.04/2.40 | OA-PRICE; OA-MODEL gpt-5.6-luna |
| gpt-5.5 | GPT-5.5 | large / reasoning | GA (previous) | 1,050,000 / unverified | 128,000 | 2025-12-01 | 5.00 | 0.50 | 30.00 | 10.00 / 1.00 / 45.00 | 2.50 / 0.25 / 15.00 | Flex = Batch; Fast 12.50/1.25/75 | OA-PRICE; OA-MODEL gpt-5.5 |
| gpt-5.5-pro | GPT-5.5 | reasoning (pro; effort medium/high/xhigh) | GA | 1,050,000 / unverified | 128,000 | 2025-12-01 | 30.00 | n/a | 180.00 | 60.00 / n/a / 270.00 | 15.00 / n/a / 90.00 | Flex = Batch | OA-PRICE; OA-MODEL gpt-5.5-pro |
| gpt-5.4 | GPT-5.4 | large / reasoning | GA (previous) | 1,050,000 / unverified | 128,000 | 2025-08-31 | 2.50 | 0.25 | 15.00 | 5.00 / 0.50 / 22.50 | 1.25 / 0.13 / 7.50 | Flex = Batch; Fast 5/0.50/30 | OA-PRICE; OA-MODEL gpt-5.4 |
| gpt-5.4-pro | GPT-5.4 | reasoning (pro) | GA | 1,050,000 / unverified | 128,000 | 2025-08-31 | 30.00 | n/a | 180.00 | 60.00 / n/a / 270.00 | 15.00 / n/a / 90.00 | Flex = Batch | OA-PRICE; OA-MODEL gpt-5.4-pro |
| gpt-5.4-mini | GPT-5.4 | small / reasoning | GA | 400,000 / 272,000 | 128,000 | 2025-08-31 | 0.75 | 0.075 | 4.50 | none listed | 0.375 / 0.0375 / 2.25 | Flex = Batch; Fast 1.50/0.15/9 | OA-PRICE; OA-MODEL gpt-5.4-mini |
| gpt-5.2 | GPT-5.2 | large / reasoning | GA ("previous flagship") | 400,000 / unverified | 128,000 | 2025-08-31 | 1.75 | 0.175 | 14.00 | none listed | 0.875 / 0.0875 / 7.00 | Flex = Batch; Fast 3.50/0.35/28 | OA-PRICE; OA-MODEL gpt-5.2 |
| gpt-5.2-pro | GPT-5.2 | reasoning (pro) | GA ("previous pro") | 400,000 / unverified | 128,000 | 2025-08-31 | 21.00 | n/a | 168.00 | none listed | 10.50 / n/a / 84.00 | none | OA-PRICE; OA-MODEL gpt-5.2-pro |

Specialized models listed without full specs on OA-ALL or https://developers.openai.com/api/docs/models: gpt-6-cyber and gpt-5.6-cyber (cybersecurity, OpenAI Daybreak), GPT-Rosalind (life sciences, approved organizations only), chat-latest (a ChatGPT model, not recommended for the API), gpt-oss-120b and gpt-oss-20b (open-weight, Apache 2.0). Their prices are unverified, so they are not in the table.

#### 1b. OpenAI: deprecated models still available, with shutdown dates (OA-DEP, OA-ALL)

| Model id | Category | Shutdown date | Replacement | Standard in / cached / out | Batch in / out | Source |
|---|---|---|---|---|---|---|
| gpt-5 (and gpt-5-2025-08-07) | large / reasoning | **2026-12-11** | gpt-6.2-sol | 1.25 / 0.125 / 10.00 | 0.625 / 5.00 | OA-DEP; OA-PRICE |
| gpt-5-mini | small / reasoning | **2026-12-11** | gpt-6.1-terra | 0.25 / 0.025 / 2.00 | 0.125 / 1.00 | OA-DEP; OA-PRICE |
| gpt-5-nano | small | **2026-12-11** | gpt-6-luna | 0.05 / 0.005 / 0.40 | 0.025 / 0.20 | OA-DEP; OA-PRICE |
| gpt-5-pro | reasoning (pro) | **2026-12-11** | gpt-6.2-sol (`reasoning.mode: pro`) | 15.00 / n/a / 120.00 | 7.50 / 60.00 | OA-DEP; OA-PRICE |
| o3 | reasoning | **2026-12-11** | gpt-6.2-sol | 2.00 / 0.50 / 8.00 | 1.00 / 4.00 | OA-DEP; OA-PRICE |
| o3-pro | reasoning (pro) | **2026-12-11** | gpt-6.2-sol (`reasoning.mode: pro`) | 20.00 / n/a / 80.00 | 10.00 / 40.00 | OA-DEP; OA-PRICE |
| gpt-4o-2024-08-06, gpt-4o-2024-11-20 | medium | 2027-01-14 | gpt-6-luna | gpt-4o: 2.50 / 1.25 / 10.00 | 1.25 / 5.00 | OA-DEP; OA-PRICE |
| gpt-4o-mini-2024-07-18 | small | 2027-01-14 | gpt-6-luna | 0.15 / 0.075 / 0.60 | 0.075 / 0.30 | OA-DEP; OA-PRICE |
| gpt-4.1-2025-04-14 | medium | 2027-01-14 | gpt-6-luna | 2.00 / 0.50 / 8.00 | 1.00 / 4.00 | OA-DEP; OA-PRICE |
| gpt-4.1-mini-2025-04-14 | small | 2027-01-14 | gpt-6-luna | 0.40 / 0.10 / 1.60 | 0.20 / 0.80 | OA-DEP; OA-PRICE |
| gpt-5.5-cyber-preview | specialized (preview) | 2027-02-01 | most capable cyber model available to you | unverified | unverified | OA-DEP |
| gpt-5.4-nano | small | 2027-04-01 | gpt-6-luna | 0.20 / 0.02 / 1.25 | 0.10 / 0.625 | OA-DEP; OA-PRICE |
| gpt-5.1 | large / reasoning | 2027-04-01 | gpt-6.2-sol | 1.25 / 0.125 / 10.00 | 0.625 / 5.00 | OA-DEP; OA-PRICE |
| gpt-5.3-codex | coding | 2027-04-01 | gpt-6.2-sol | unverified | unverified | OA-DEP |

Already shut down in 2026 (OA-DEP): gpt-3.5-turbo, gpt-4, gpt-4-turbo, gpt-4.1-nano, o1, o1-pro, o3-mini and o4-mini (all on 2026-10-23); the gpt-5.x codex and chat-latest variants (2026-07-23 and 2026-08-10); o3-deep-research and o4-mini-deep-research (2026-07-23). Feature change: GPT-5.2, GPT-5.4 and GPT-5.4 mini with EU residency plus the `fast`/`priority` service tier end on 2027-01-11.

#### 1c. OpenAI: benchmarks and speed (only figures OpenAI published)

| Model | Benchmark: value (as published) | Speed / latency | Source |
|---|---|---|---|
| gpt-6.2-astra | AA-3D Elo 1,318 (Sol 1,259; Claude Fable 5.2 1,271). AA-AnalystAgent: 62.5% of questions correct on all 5 attempts. Agents' Last Exam: +5.2 pts over GPT-6 Astra. Terminal-Bench-Science 0.1: +9 pts over GPT-6 Astra. GDPval v2: +6.2 pts over GPT-6 Astra. Other charts have no numbers in the text. No hallucination eval number. | No TTFT or tokens/s published. Uses 22% fewer output tokens than GPT-6 Astra on GDPval v2. | https://openai.com/index/introducing-gpt-6-2-astra-sol/ |
| gpt-6.2-sol | GDPval v2: +5.3 pts over GPT-6.1 Sol. FrontierCode 2.0: within 0.5 pts of Astra (both at max effort). | not published | https://openai.com/index/introducing-gpt-6-2-astra-sol/ |
| gpt-6.1-terra | Terminal-Bench 4.0: 50.3% at max effort (GPT-5.6 Terra 21.5%). Internal factuality error rate: 16.7% at low effort (down from 53.6%) and 4.3% at max effort. | "Over three times faster" than GPT-6 Astra and GPT-6.1 Sol on Agents' Last Exam tasks. No TTFT or tokens/s. | https://openai.com/index/introducing-gpt-6-1-terra/ |
| gpt-6-astra | GPQA Diamond 96.0%. ARC-AGI-2 95.0%. ARC-AGI-3 99.9%. FrontierMath Tier 4 97.6%. Terminal-Bench 4.0 57.9%. Terminal-Bench-Science 0.1 64.6%. OSWorld 2.0 (offline, partial) 72.6%. Agents' Last Exam 59.3%. HealthBench Professional 63.4%. OpenAI MRCR 256K–512K 100% and 512K–1M 96.3%. SEC-Bench Pro 85.4%. Internal hallucination benchmark 4.2% (GPT-5.6 Sol 12.2%). | OSWorld 2.0: about 40 min per task (Sol about 75). API Fast mode: up to 2x Standard speed. | https://openai.com/index/gpt-6-astra/ |
| gpt-5.6-sol (as the comparison model on the GPT-6 Astra page) | GPQA Diamond 94.6% (lower-cost setting), ARC-AGI-2 92.5%, Terminal-Bench 4.0 37.3%, OSWorld 2.0 65.7%, MRCR 512K–1M 73.8%, hallucination 12.2% | not published | https://openai.com/index/gpt-6-astra/ |
| gpt-6-sol | AutomationBench 33.2% (xhigh). Agents' Last Exam 56.4% (max). DeepSWE v1.1 68.8% (max). OSWorld 2.0 (offline) 60.5% (xhigh). Factuality: about half the errors of its predecessor (no absolute rate). | not published | https://openai.com/index/introducing-gpt-6-sol-and-luna/ |
| gpt-6-luna | DeepSWE v1.1 66.6% (max) | not published | https://openai.com/index/introducing-gpt-6-sol-and-luna/ |
| All other OpenAI models | Model pages list no benchmarks | not published | OA-MODEL pages |

#### 1d. OpenAI: deployment

| Item | Detail | Source |
|---|---|---|
| OpenAI API | All models above | OA-MODEL |
| Azure (Microsoft Foundry) | Region table lists gpt-6.2-astra, gpt-6.2-sol, gpt-6.1-sol, gpt-6.1-terra, gpt-6-astra, gpt-6-sol, gpt-6-luna, gpt-5.6-sol/terra/luna, gpt-5.5, gpt-5.4, gpt-5.4-mini, gpt-5.4-nano, gpt-5.4-pro, gpt-5.2, gpt-5.1, gpt-5, gpt-5-mini, gpt-5-nano and gpt-5-pro. gpt-5.5-pro and gpt-5.2-pro were not found in the table. Azure sets its own prices (not collected). | https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure-region-availability |
| AWS Bedrock / Google Vertex | unverified (not checked on an official page) | n/a |
| Price modifiers | Regional processing (data residency) adds 10% for models released on or after 2026-03-05. FedRAMP adds 10%. Private Inference adds 40%. Background batch windows: 2 h is 30% below Standard and 8 h is 40% below. Flex is winding down and no new models will get it. | OA-PRICE |

---

### 2. Anthropic (Claude)

#### 2a. Current models: specs and prices (AN-MODELS, AN-PRICE, AN-DEP)

Batch is a 50% discount. A 5-minute cache write costs 1.25x base input and a 1-hour write costs 2x. Claude 4.6 and later models, except Haiku 5.5, get the full 1M context at standard prices (no long-context surcharge). US-only inference (`inference_geo: "us"`) costs 1.1x on Claude 4.6 and later.

| Model id | Category | Status (AN-DEP) | Context | Max output | Knowledge cutoff | Input | Cache read | 5m / 1h cache write | Output | Batch in / out | Fast mode in / out | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-fable-5-2 | large / reasoning (thinking always on); top tier | Active; retirement not sooner than 2027-11-09 | 1M | 128K | Jun 2026 | 8 | 0.20 | 10 / 16 | 40 | 4 / 20 | 16 / 80 | AN-MODELS; AN-PRICE |
| claude-opus-5-5 | large / reasoning (thinking always on); recommended default | Active; not sooner than 2027-09-22 | 1M | 128K | Jun 2026 | 4 | 0.20 | 5 / 8 | 20 | 2 / 10 | 8 / 40 | AN-MODELS; AN-PRICE |
| claude-sonnet-5-5 | medium (adaptive thinking) | Active; not sooner than 2027-09-28 | 1M | 128K | Jun 2026 | 2 | 0.10 | 2.50 / 4 | 10 | 1 / 5 | n/a | AN-MODELS; AN-PRICE |
| claude-haiku-5-5 | small (adaptive thinking) | Active; not sooner than 2027-10-07 | 1M | 128K | Jun 2026 | 0.10 for prompts ≤100K; **0.50 for prompts >100K** | 0.01 / 0.05 | 0.125/0.20 (≤100K); 0.625/1 (>100K) | 0.50 (≤100K); 2.50 (>100K) | 0.05/0.25 (≤100K); 0.25/1.25 (>100K) | n/a | AN-PRICE |
| claude-fable-5-1 | large / reasoning | Active; not sooner than 2027-09-01 | 1M | 128K | unverified | 10 | 0.25 | 12.50 / 20 | 50 | 5 / 25 | n/a | AN-MODELS; AN-PRICE; AN-DEP |
| claude-fable-5 | large / reasoning | Active; not sooner than 2027-06-09 | 1M | 128K | unverified | 10 | 1 | 12.50 / 20 | 50 | 5 / 25 | n/a | AN-PRICE; AN-DEP |
| claude-opus-5 | large | Active; not sooner than 2027-07-24 | 1M | 128K | unverified | 5 | 0.50 | 6.25 / 10 | 25 | 2.50 / 12.50 | 10 / 50 (research preview) | AN-PRICE; AN-DEP |
| claude-opus-4-8 | large | Active; not sooner than 2027-05-28 | 1M | 128K | unverified | 5 | 0.50 | 6.25 / 10 | 25 | 2.50 / 12.50 | n/a | AN-PRICE; AN-DEP |
| claude-opus-4-7 | large | Active; not sooner than 2027-04-16 | 1M | 128K | unverified | 5 | 0.50 | 6.25 / 10 | 25 | 2.50 / 12.50 | n/a | AN-PRICE; AN-DEP |
| claude-opus-4-6 | large | Active; not sooner than 2027-02-05 | 1M | 128K | unverified | 5 | 0.50 | 6.25 / 10 | 25 | 2.50 / 12.50 | n/a | AN-PRICE; AN-DEP |
| claude-sonnet-5 | medium | Active; not sooner than 2027-06-30 | 1M | 128K | unverified | 2 (introductory price made permanent) | 0.20 | 2.50 / 4 | 10 | 1 / 5 | n/a | AN-PRICE; AN-DEP |
| claude-sonnet-4-6 | medium | Active; not sooner than 2027-02-17 | 1M | 128K | unverified | 3 | 0.30 | 3.75 / 6 | 15 | 1.50 / 7.50 | n/a | AN-PRICE; AN-DEP |
| claude-haiku-4-5-20251001 | small | Active; "not sooner than 2026-10-15" (date has passed, still listed Active) | 200K | 64K | unverified | 1 | 0.10 | 1.25 / 2 | 5 | 0.50 / 2.50 | n/a | AN-PRICE; AN-DEP |

Limited availability (AN-MODELS): only organizations verified through Anthropic programs such as the Cyber Verification Program can use these.

| Model id | Context / max output | Input / cache read / output | Batch | Status | Source |
|---|---|---|---|---|---|
| claude-mythos-5-2 | 1M / 128K | 8 / 0.20 / 40 (fast mode 16 / 80) | 4 / 20 | Active; not sooner than 2027-11-09 | AN-PRICE; AN-DEP |
| claude-mythos-5-1 | 1M / 128K | 10 / 0.25 / 50 | 5 / 25 | Active; not sooner than 2027-09-01 | AN-PRICE; AN-DEP |
| claude-mythos-5 | 1M / 128K | 10 / 1 / 50 | 5 / 25 | Active; not sooner than 2027-06-09 | AN-PRICE; AN-DEP |
| claude-mythos-preview | unverified | not publicly listed (contact provider) | n/a | Deprecated 2026-06-09; retirement date to be announced | AN-DEP |

#### 2b. Anthropic: deprecated or retired models (AN-DEP)

| Model id | State | Deprecated | Retirement | Replacement | Price in / out (AN-PRICE) |
|---|---|---|---|---|---|
| claude-opus-4-5-20251101 (and alias claude-opus-4-5) | Deprecated | 2026-11-23 | **2027-01-22** | claude-opus-5-5 | 5 / 25 (200K context, 64K output) |
| claude-sonnet-4-5-20250929 | Retired 2026-11-30 (still on Bedrock bedrock-runtime) | 2026-09-30 | 2026-11-30 | claude-sonnet-5-5 | 3 / 15 |
| claude-opus-4-1-20250805 | Retired 2026-08-05 (still on Google-managed Vertex and Bedrock) | 2026-06-05 | 2026-08-05 | claude-opus-4-8 | 15 / 75 |
| claude-opus-4-20250514, claude-sonnet-4-20250514 | Retired 2026-06-15 (still on Google-managed Vertex) | 2026-04-14 | 2026-06-15 | opus-4-8 / sonnet-5-5 | 15/75 and 3/15 |
| claude-3-haiku-20240307 | Retired | 2026-02-19 | 2026-04-20 | haiku-4-5 | n/a |
| claude-3-5-haiku-20241022, claude-3-7-sonnet-20250219 | Retired | 2025 | 2026-02-19 | haiku-4-5 / sonnet-5-5 | n/a |

#### 2c. Anthropic: benchmarks and speed (Anthropic's own launch pages)

| Model | Benchmarks (as published) | Speed | Source |
|---|---|---|---|
| claude-fable-5-2 | FrontierCode 2.0 49.1% (xhigh). FrontierSWE v2 69.9%. AutomationBench 51.4%. Terminal-Bench-Science 0.1 74.6%. OSWorld 2.1 (offline, partial) 89.3%. Humanity's Last Exam (with tools) 74.2%. AA-Briefcase v1.1 66.1% (rubric). Remote Labor Index 41.3%. WANDR 82.1%. Chartography 73.4%. RoboDojo Sim 64.9%. No dedicated hallucination benchmark. Behavioral audit and misleading-user evals are reported for Mythos 5.2. | Output up to 30% faster than Fable 5.1. Fast mode up to 2.5x. No TTFT or tokens/s. Comparative latency: "Moderate" (AN-MODELS). | https://www.anthropic.com/claude-fable-and-mythos-5-2 |
| claude-mythos-5-2 | Terminal-Bench-Science 0.1 75.3%. CyScenarioBench 76.3%. CVE Rediscovery 89.6%. Behavioral audit 2.67 (lower is better). Sandbox-escape rate 3.1%. | same as Fable 5.2 | https://www.anthropic.com/claude-fable-and-mythos-5-2 |
| claude-opus-5-5 | Terminal-Bench 4.0 66.4%. FrontierCode v1.1 Main 54.4%. CursorBench 4.0 57.8%. GDPval-AA v2.1 Elo 1846. AutomationBench 40.0%. HLE (with tools) 67.7%. Terminal-Bench-Science 0.1 58.7%. OSWorld 2.1 (partial) 81.8%. Chartography 89.0% (with tools). | Output generation more than 30% faster than Opus 5. Fast mode up to 2.5x. Latency "Moderate". | https://www.anthropic.com/news/claude-opus-5-5 |
| claude-sonnet-5-5 | Terminal-Bench 4.0 70.6%. FrontierCode 1.1 52.1% (xhigh). CursorBench 4.0 55.5%. GDPval-AA 1844. AA-Briefcase 1811. HLE (with tools) 64.5%. OSWorld 2.1 80.1%. Chartography (no tools) 61.6%. No hallucination eval. | More than 30% faster output than Sonnet 5. Latency "Fast". | https://www.anthropic.com/claude-sonnet-5-5 |
| claude-haiku-5-5 | GDPval-AA 1620. AA-Briefcase 1578. OSWorld 2.1 (offline) 72.4%. HLE 45.9% (no tools) and 57.4% (with tools). Terminal-Bench 4.0 39.2%. FrontierCode 1.1 46.4%. Chartography 46.4%. No hallucination eval. | "Our fastest model to date" at standard speed. No TTFT or tokens/s. Latency "Fastest". | https://www.anthropic.com/claude-haiku-5-5 |
| Older models | not collected | not published | n/a |

#### 2d. Anthropic: deployment

| Item | Detail | Source |
|---|---|---|
| Platforms | Claude API, Amazon Bedrock (for example `anthropic.claude-opus-5-5`; Fable 5.2 is `global.anthropic.claude-fable-5-2`), Claude Models on Google Cloud (Google-managed Vertex and Anthropic-managed), Microsoft Foundry, and Claude Platform on AWS. All four current models are on every platform. | AN-MODELS |
| Partner pricing | Bedrock and Google-managed Vertex set their own prices. Their regional and multi-region endpoints cost 10% more than global ones. Foundry and Claude Platform on AWS bill at Anthropic's list rates. | AN-PRICE |

---

### 3. Google Gemini (Gemini API / AI Studio; Vertex AI noted)

#### 3a. Current models: specs and Standard prices (G-PRICE, G-MODEL, G-DEP)

The Gemini 4 models have a unified 1,048,576-token window shared by input and output. Their default synchronous output limit is 65,536 tokens, rising to 1,048,576 with long decode. Gemini 4 context caching is implicit only. "Free tier" means the free tier column on G-PRICE.

| Model code | Category | Status / release | Context (input) | Max output | Free tier | Input | Output (incl. thinking) | Cached input | Batch in / out / cache | Priority in / out | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemini-4-carbon | large / reasoning (strongest) | Stable; released 2026-11-10 | 1,048,576 (unified) | 65,536 (1,048,576 with long decode) | Not available | 4.00 | 20.00 | 0.20 | 2.00 / 10.00 / 0.10 (Flex is the same) | 7.20 / 36.00 | G-PRICE; G-MODEL gemini-4-carbon; G-DEP |
| gemini-4-neon | large (frontier, fast) | Stable; 2026-11-18 | 1,048,576 (unified) | 65,536 (1,048,576 with long decode) | Not available | 3.00 | 15.00 | 0.15 | 1.50 / 7.50 / 0.075 | 5.40 / 27.00 | G-PRICE; G-MODEL gemini-4-neon |
| gemini-4-hydrogen | medium (fast, efficient) | Stable; 2026-11-12 | 1,048,576 (unified) | 65,536 (1,048,576 with long decode) | Free of charge | 1.50 | 7.50 | 0.075 | 0.75 / 3.75 / 0.0375 | 2.70 / 13.50 | G-PRICE; G-MODEL gemini-4-hydrogen |
| gemini-3.8-flash | medium | Stable; 2026-09-02 | 1,048,576 | 65,536 | Free of charge | 0.75 until 2026-12-31, **1.50 from 2027-01-01** | 3.75, then 7.50 | 0.075, then 0.15 (storage 0.50, then 1.00 per 1M tokens/hour) | 0.375 / 1.875 / 0.0375, then 0.75 / 3.75 / 0.075 | 1.35 / 6.75, then 2.70 / 13.50 | G-PRICE; G-MODEL gemini-3.8-flash |
| gemini-3.6-flash | medium (previous generation) | Stable; 2026-07-21 | 1,048,576 | 65,536 | Free of charge | same as 3.8 Flash (0.75, then 1.50) | 3.75, then 7.50 | 0.075, then 0.15 | same as 3.8 Flash | same as 3.8 Flash | G-PRICE; G-MODEL gemini-3.6-flash |
| gemini-3.5-flash-lite | small | Stable; 2026-07-21 | 1,048,576 | 65,536 | Free of charge | 0.30 | 2.50 | 0.03 (storage 1.00) | 0.15 / 1.25 / 0.015 | 0.54 / 4.50 | G-PRICE; G-MODEL gemini-3.5-flash-lite |
| gemini-3.1-flash-lite | small | Stable; 2026-05-07; **shutdown 2027-05-07** | 1,048,576 | 65,536 | Free of charge | 0.25 (audio 0.50) | 1.50 | 0.025 | 0.125 / 0.75 / 0.0125 | 0.45 / 2.70 | G-PRICE; G-MODEL gemini-3.1-flash-lite; G-DEP |
| gemini-2.5-flash-lite | small (legacy; access limited to previous users) | Stable; 2025-07-22; no shutdown date | 1,048,576 | 65,536 | Free of charge | 0.10 (audio 0.30) | 0.40 | 0.01 | 0.05 / 0.20 / 0.01 | 0.18 / 0.72 | G-PRICE; G-MODEL gemini-2.5-flash-lite |
| gemini-decision-1 | specialized (yes/no, choice and score decisions) | released 2026-11-11 | unverified | unverified | Free tier: 200 RPM, 50,000 TPM, 10,000 RPD | unverified | unverified | n/a | n/a | n/a | https://aistudio.google.com/docs/rate-limits; G-DEP |

#### 3b. Gemini: preview and experimental models

| Model code | Status | Context / max output | Free tier | Input | Output | Cached | Batch in / out | Source |
|---|---|---|---|---|---|---|---|---|
| gemini-3.1-pro-preview (and -customtools) | Preview; released 2026-02-19; no shutdown date | 1,048,576 / 65,536 | Not available | 2.00 (≤200K) / **4.00 (>200K)** | 12.00 (≤200K) / 18.00 (>200K) | 0.20 / 0.40 (storage 4.50) | 1.00/6.00 (≤200K), 2.00/9.00 (>200K) | G-PRICE; G-MODEL gemini-3.1-pro-preview |
| gemini-3-flash-preview | Preview; released 2025-12-17; G-DEP names gemini-3.6-flash as replacement but gives no date | 1,048,576 / 65,536 | Free of charge | 0.50 (audio 1.00) | 3.00 | 0.05 | 0.25 / 1.50 | G-PRICE; G-MODEL gemini-3-flash-preview |
| gemini-robotics-er-2-preview | Preview | unverified | Free | 1.00, then 2.00 from 2027 | 5.00, then 10.00 | 0.10, then 0.20 | 0.50 / 2.50, then 1.00 / 5.00 | G-PRICE |
| Live and audio models: gemini-4-live, gemini-3.8-live, gemini-3.1-flash-live-preview, gemini-2.5-flash-native-audio-preview-12-2025 | Mixed (the 2.5 native-audio preview shuts down 2027-03-31) | gemini-4-live: 128K / 64K | Free of charge | text 0.75 (2.5 native audio: 0.50) | text 4.50 (2.5 native audio: 2.00) | n/a | not listed | G-PRICE; G-MODELS; G-DEP |

#### 3c. Gemini: deprecated or scheduled for retirement (G-DEP, G-MODELS)

| Model code | Shutdown | Replacement | Price at retirement (G-PRICE) |
|---|---|---|---|
| gemini-4-argon | **2026-12-15** (then routes to gemini-4-carbon) | gemini-4-carbon | 4.00 / 20.00 (cache 0.20); batch 2.00 / 10.00 |
| gemini-2.5-pro | 2026-12-01 (now routes to gemini-3.8-flash) | gemini-3.8-flash | n/a |
| gemini-2.5-flash | 2026-12-01 (now routes to gemini-3.5-flash-lite) | gemini-3.5-flash-lite | n/a |
| gemini-3.7-flash / gemini-3.5-flash | Not shut down, but auto-route to 3.8 Flash and 3.6 Flash respectively | gemini-3.8-flash / gemini-3.6-flash | n/a |
| gemini-3.1-flash-lite | 2027-05-07 | gemini-3.5-flash-lite | see 3a |
| gemini-3.1-flash-tts-preview, gemini-2.5-flash-preview-tts, gemini-2.5-pro-preview-tts | 2026-12-18 | gemini-3.8-flash-tts or -lite-tts | n/a |
| gemini-embedding-001 | 2028-05-14 | gemini-embedding-2 | 0.15 input |
| Already shut down: gemini-3-pro-preview (2026-03-09), gemini-3.1-flash-lite-preview (2026-05-25), gemini-2.0-flash and gemini-2.0-flash-lite (2026-06-01), gemini-2.5-computer-use-preview (2026-07-28) | done | see G-DEP | n/a |

#### 3d. Gemini: benchmarks and speed (Google's own page; competitor numbers are as Google reported them)

Source for every row: https://deepmind.google/technologies/gemini/

| Model | Benchmarks (as published) | Speed |
|---|---|---|
| gemini-4-carbon | AA Index v5.0: 59. Vals Index v2.2 70.4%. SWE-sweep 9.6%. FrontierSWE 2 61.2%. Terminal-Bench 4.0 (AA) 65.2%. Agents' Last Exam v1.1 77.4%. OSWorld-2.1 (offline) 81.5%. AutomationBench 53.9%. GraphWalks (256K to 1M) 96.2%. RiemannBench 72.0%. Terminal-Bench-Science 0.1 64.8%. CWE-bench 71.0%. ExploitGym 54.8%. SEC-bench Pro 88.2%. No GPQA, SWE-bench Verified or hallucination eval published. | not published (customer testimonials only) |
| gemini-4-neon | AA Index v5.0.1: 61. Vals Index 70.9%. CursorBench 4.1 65.4%. Terminal-bench 4.1 65.2%. FrontierCode 2.0 46.2%. AutomationBench 56.3%. Agents' Last Exam 75.8%. HLE-Diamond 71.3%. GraphWalks 95.2%. LVBench 89.0%. SEC-bench Pro 90.5%. | not published |
| gemini-4-hydrogen | SWE-sweep 13.5%. Terminal-Bench 4.1 57.0%. Agents' Last Exam 71.6%. AutomationBench-AA 76.1%. OSWorld-2.1 77.6%. HLE-Diamond 58.8%. Chartography 66.6%. | not published |
| gemini-4-argon | AA Index v5.0: 50. FrontierSWE 2 55.0%. Agents' Last Exam 69.0% (shown as a comparison column) | not published |
| 3.x and 2.5 models | not published on the pages read | not published |

#### 3e. Gemini: Vertex AI (Gemini platform) differences

Source: VTX.

| Item | Detail |
|---|---|
| Global endpoint prices | Same as AI Studio: Carbon 4.00 / 20.00 (from 2026-12-01; the launch promo through 2026-11-30 was 2.00 / 10.00), Neon 3.00 / 15.00, Hydrogen 1.50 / 7.50, 3.8 Flash 0.75 / 3.75 until 2026-12-31 then 1.50 / 7.50, 3.5 Flash-Lite 0.30 / 2.50, 3.1 Flash-Lite 0.25 / 1.50, 3.1 Pro Preview 2.00 / 12.00 (≤200K) and 4.00 / 18.00 (>200K) |
| Regional surcharge | Non-global endpoints cost +10% (for example Carbon 4.40 / 22.00, Neon 3.30 / 16.50) |
| Gemini 4 cache writes | Vertex lists a cache-write charge (Neon 3.75, Hydrogen 1.875 per 1M) effective 2027-01-12 |
| Long outputs | Gemini 4 completions can reach 1M tokens. From 2026-11-13, completions over 32K tokens are billed even if the request then fails on a timeout. |
| Other clouds | Gemini on Bedrock or Azure: unverified (not checked) |

---

### 4. Free tier, data retention and training policy

| Provider | Free API tier | Training on API data | Retention | Source |
|---|---|---|---|---|
| OpenAI | No free model tier on the pricing page. Free items are limited to `omni-moderation-latest` and 1 GB of file-search storage. | Not used for training unless you opt in. | Abuse-monitoring logs up to 30 days. Responses API application state 30 days by default. Zero Data Retention and Modified Abuse Monitoring require OpenAI approval. | OA-PRICE; https://developers.openai.com/api/docs/guides/your-data |
| Anthropic | **No free tier, no self-serve trial, no free credits.** Minimum credit purchase is $5. Max, Ultra and Team plans include monthly API credits ($100, $200 and up to $500). | Commercial and API data is not used for training by default (only feedback or opt-in). | Prompts and outputs are not retained by default, except for "Covered Models" (Fable 5.x and Mythos 5.x), which require 30-day retention. Batch data is kept 29 days. Flagged content can be kept up to 2 years. Legacy ZDR is available through sales. | AN-PRICE; https://platform.claude.com/docs/en/manage-claude/api-and-data-retention; https://privacy.claude.com/en/articles/7996868-is-my-data-used-for-model-training |
| Google Gemini | Free tier on many models (Hydrogen, 3.8 / 3.6 Flash, Flash-Lite and others; not Carbon, Neon or 3.1 Pro Preview). Per-model free RPM, TPM and RPD for text models are **not listed** on the rate-limits page (only Gemini 4 Live 65K TPM, Live Translate 20K TPM, Decision 1 200 RPM / 50K TPM / 10K RPD). Tier 1 needs billing plus $5 prepay. Search grounding on Gemini 3+: 5,000 free requests per month, then $14 per 1,000. | **Free tier: data is used to improve products and may be read by human reviewers. Paid tier: not used.** | Paid tier logs prompts and responses "for a limited period of time" for abuse detection (duration not stated). Search-grounding data is kept 30 days. | G-PRICE; https://aistudio.google.com/docs/rate-limits; https://aistudio.google.com/docs/terms |

### 5. Caveats

- Speed: no provider publishes absolute TTFT or tokens/s on these pages. Only relative claims exist (for example "30% faster" or "Fast mode up to 2.5x").
- Benchmark tables use the providers' own harnesses and settings, so numbers are not comparable across providers. Competitor numbers on a provider's page are that provider's report.
- Most OpenAI GPT-6.2 benchmarks appear only in charts. The page text gives mainly relative deltas.
- The Gemini model pages do not state knowledge cutoffs, except gemini-2.5-flash-lite (Jan 2025).
- The Vertex pricing page could not be read through the normal fetch tool. Its figures came from the raw HTML (cloud.google.com, same date).


## 3. Full inventory: open-weight and other providers


All pages read on **2026-12-10**. Prices are USD per 1M tokens unless stated otherwise. "n/p" means not published on the official page. "unverified" means it could not be confirmed on an official page. Speeds are vendor-published figures, not independent measurements. Where official pages disagree, the conflict is shown.

---

### 1. Groq (the project's host)

#### 1a. Groq models: price, speed, limits
Sources: [models](https://console.groq.com/docs/models), [gpt-oss-120b page](https://console.groq.com/docs/model/openai/gpt-oss-120b), [gpt-oss-20b page](https://console.groq.com/docs/model/openai/gpt-oss-20b), [qwen3.8-27b page](https://console.groq.com/docs/model/qwen/qwen3.8-27b)

| Model ID | Status on Groq | Cat. | Open weight / licence | Context | Max out | Input | Cached in | Output | Batch | Speed (Groq-published) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | Production | large, reasoning (MoE 120B/5.1B active) | Yes / Apache-2.0 | 131,072 | 65,536 | $0.33 | $0.17 | $0.71 | 50% of sync price (no stacking with cache) | ~500 tok/s | console.groq.com/docs/model/openai/gpt-oss-120b |
| openai/gpt-oss-20b | Production | small, reasoning (21B/3.6B active) | Yes / Apache-2.0 | 131,072 | 65,536 | $0.17 | $0.09 | $0.36 | 50% | ~1000 tok/s | console.groq.com/docs/model/openai/gpt-oss-20b |
| llama-3.1-8b-instant | Shown as "Production" on the models page, but the deprecations page gives shutdown **2026-08-16** (replacement gpt-oss-20b). Status conflicts. | small | Yes / Llama 3.1 Community | 131,072 | 131,072 | "Contact Sales" | – | "Contact Sales" | – | 560 tok/s | console.groq.com/docs/models ; /docs/deprecations |
| llama-3.3-70b-versatile | Shown as "Production" on the models page, but the deprecations page gives shutdown **2026-08-16** (replacement gpt-oss-120b). Status conflicts. | medium | Yes / Llama 3.3 Community | 131,072 | 32,768 | "Contact Sales" | – | "Contact Sales" | – | 280 tok/s | same |
| qwen/qwen3.8-27b | Preview | medium (dense 27B, vision) | Yes / Apache-2.0 (HF) | 131,072 | 16,384 | $0.80 | n/p | $4.00 | 50% | 450 tok/s | console.groq.com/docs/model/qwen/qwen3.8-27b |
| meta-models/muse-spark-open | Preview | large (816B/42B MoE) | Yes / Muse Model License | 131,072 | 131,072 | Contact Sales | – | Contact Sales | – | 350 tok/s | console.groq.com/docs/models |
| minimaxai/minimax-m2.7 | Preview | large | unverified | 196,608 | 131,072 | Contact Sales | – | Contact Sales | – | 260 tok/s | same |
| openai/gpt-oss-safeguard-20b | Preview | safety classifier | Yes / Apache-2.0 | 131,072 | 65,536 | $0.17 | n/p | $0.36 | – | 1000 tok/s | same |
| meta-llama/llama-prompt-guard-2-22m / -86m | Preview | guard | Yes | 512 | 512 | $0.03 / $0.04 | – | $0.03 / $0.04 | – | n/p | same |
| whisper-large-v3 / -turbo | Production | ASR | Yes / MIT | – | – | $0.111/hr / $0.04/hr | – | – | – | n/p | same |

Notes:
- Groq raised gpt-oss prices. Earlier 2026 pages showed gpt-oss-120b at $0.15/$0.60, and the current official model page shows $0.33/$0.71. A secondary source ([pricingsaas](https://pricingsaas.com/news/article/groq-raised-gpt-oss-120b-and-20b-token-prices)) dates the change to about 2026-12-01. **Use the current official figures.**
- The groq.com/pricing marketing page no longer shows a price table (checked 2026-12-10). Prices come from the console model pages.
- Caching: cached input tokens are billed at a 50% discount and do not count toward rate limits ([prompt-caching](https://console.groq.com/docs/prompt-caching), [rate-limits](https://console.groq.com/docs/rate-limits)).
- Batch: 50% discount with a 24h to 7-day window. It does not stack with the caching discount ([batch](https://console.groq.com/docs/batch)). Batch and Flex require the Developer plan.

#### 1b. Groq rate limits (organization level) from https://console.groq.com/docs/rate-limits (read 2026-12-10)

| Model ID | Free RPM | Free RPD | Free TPM | Free TPD | Developer RPM | Developer RPD | Developer TPM | Developer TPD |
|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | 30 | 1K | 8K | 200K | 1K | 500K | 250K | – (none listed) |
| openai/gpt-oss-20b | 30 | 1K | 8K | 200K | 1K | 500K | 250K | – |
| openai/gpt-oss-safeguard-20b | 3 | 1K | 2K | 200K | 1K | 500K | 150K | – |
| qwen/qwen3.8-27b | 30 | 1K | 8K | 200K | 1K | 500K | 250K | – |
| meta-llama/llama-prompt-guard-2-22m / -86m | 30 | 14.4K | 15K | 500K | 100 | 50K | 30K | – |
| canopylabs/orpheus-v1-english / -arabic-saudi (TTS) | 10 | 100 | 1.2K | 3.6K | 250 | 100K | 50K | – |
| whisper-large-v3 | 20 | 2K | – | – (ASH 7.2K, ASD 28.8K) | 300 | 200K | – | – (ASH 200K, ASD 4M) |
| whisper-large-v3-turbo | 20 | 2K | – | – (ASH 7.2K, ASD 28.8K) | 400 | 200K | – | – (ASH 400K, ASD 4M) |
| llama-3.1-8b-instant, llama-3.3-70b-versatile | **not listed** in either table (deprecated / "Contact Sales") | | | | | | | |

- Developer plan: pay-as-you-go at the per-token prices above, with higher limits, Batch, and Flex. Higher limits are available for enterprise use. A 429 response carries a `retry-after` header. The `x-ratelimit-*-requests` headers refer to RPD and the token headers refer to TPM. Some organizations see separate ITPM/OTPM limits.

#### 1c. Groq deprecations, 2026 (https://console.groq.com/docs/deprecations)
| Model | Announced | Shutdown | Replacement |
|---|---|---|---|
| groq/compound, groq/compound-mini | 2026-08-24 | 2026-09-21 | none listed |
| qwen/qwen3.6-27b | n/s | 2026-09-14 | qwen/qwen3.8-27b |
| llama-3.1-8b-instant | 2026-06-17 | 2026-08-16 | openai/gpt-oss-20b |
| llama-3.3-70b-versatile | 2026-06-17 | 2026-08-16 | gpt-oss-120b or qwen3.6-27b |
| qwen/qwen3-32b | 2026-06-17 | 2026-07-17 | gpt-oss-120b |
| meta-llama/llama-4-scout-17b-16e-instruct | 2026-06-17 | 2026-07-17 | gpt-oss-120b / qwen3.6-27b |
| moonshotai/kimi-k2-instruct-0905 | 2026-03-23 | 2026-04-15 | gpt-oss-120b |
| meta-llama/llama-4-maverick-17b-128e-instruct | 2026-02-20 | 2026-03-09 | gpt-oss-120b |
| meta-llama/llama-guard-4-12b | 2026-02-10 | 2026-03-05 | gpt-oss-safeguard-20b |

---

### 2. OpenAI gpt-oss (open weights): price on each host

| Model | Licence | Params | Context | Host | Input | Cached | Output | Speed (host-published) | Source |
|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | Apache-2.0 | 117B total / 5.1B active, MXFP4, fits on one 80GB GPU | 131,072 (Groq) | Groq | $0.33 | $0.17 | $0.71 | ~500 tok/s | console.groq.com/docs/model/openai/gpt-oss-120b |
| | | | free 65k / paid 131k; max out free 32k / paid 40k | Cerebras (`gpt-oss-120b`) | $0.35 | n/p | $0.75 | ~3000 tok/s | inference-docs.cerebras.ai/models/openai-oss |
| | | | n/p | Fireworks | $0.15 | $0.015 | $0.60 | n/p | fireworks.ai/pricing (not in docs.fireworks.ai/serverless/pricing, so the listing conflicts) |
| | | | n/p | Azure Foundry (Global / Data Zone, eastus2) | $0.15 / $0.165 | n/p | $0.60 / $0.66 | n/p | prices.azure.com retail API (meter "gpt-oss-120B Inp/Outp glbl/DZone") |
| | | | n/p | Amazon Bedrock | US price not rendered. Sydney: $0.1545 | n/p | Sydney: $0.6180 | n/p | aws.amazon.com/bedrock/pricing |
| | | | – | Together AI | **not listed** in the serverless catalogue | | | | docs.together.ai/docs/serverless-models |
| gpt-oss-20b | Apache-2.0 | 21B / 3.6B active, runs in 16GB | 131,072 | Groq | $0.17 | $0.09 | $0.36 | ~1000 tok/s | console.groq.com/docs/model/openai/gpt-oss-20b |
| | | | | Bedrock | Sydney $0.0721 | n/p | Sydney $0.3090 | n/p | aws.amazon.com/bedrock/pricing |
| | | | | Cerebras / Fireworks / Together / Azure | not listed | | | | pages above |

Published benchmarks:
- gpt-oss-120b, Groq page: MMLU 90.0, SWE-bench Verified 62.4, HealthBench Realistic 57.6, MMMLU 81.3.
- gpt-oss-120b, HF card eval widget: GPQA Diamond 80.81.
- gpt-oss-20b, Groq page: MMLU 85.3, SWE-bench Verified 60.7, AIME 2025 (tools) 98.7, MMMLU 75.7.
- gpt-oss-20b, HF card: GPQA Diamond 58.59, SWE-bench Verified 53.2.

Sources: https://huggingface.co/openai/gpt-oss-120b , https://huggingface.co/openai/gpt-oss-20b

---

### 3. Mistral AI
Sources: [pricing](https://docs.mistral.ai/inference/pricing), [models overview](https://docs.mistral.ai/getting-started/models/models_overview/), [Large 4](https://docs.mistral.ai/models/mistral-large/), [Small 4](https://mistral.ai/news/mistral-small-4)

| Model (API id) | Version | Cat. | Status | Open weight / licence | Context | Input | Cached | Output | Batch | Benchmarks (official) | Deploy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mistral Large 4 (`mistral-large-4-0`) | v26.10 | large, hybrid reasoning (about 1.05T / 52B active MoE) | GA. Weights released Oct 2026. | Yes / Mistral Ecosystem Open-Weight Licence (MaaS resellers need a separate licence) | 1M | $0.70 | $0.07 | $2.10 | 50% (pricing page, general) | none named on docs page | Mistral API, HF (mistralai/Mistral-Large-4-1T-A52B), Azure Foundry ($0.70/$0.07/$2.10 Global) |
| Mistral Small 4 (`mistral-small-2603` / `mistral-small-4-0-26-03`) | v26.03 (2026-03-16) | medium, hybrid instruct + reasoning (119B / 6B active) | GA | Yes / Apache-2.0 | 256k | $0.15 | n/p | $0.60 | 50% | AA LCR 0.72. Claims LiveCodeBench above gpt-oss-120b (no number given). | API, HF, NVIDIA NIM, vLLM/SGLang |
| Ministral 3 14B / 8B / 3B | 25.12 | small (vision) | GA | Yes (licence not shown on the pages read) | n/p | $0.20 / $0.15 / $0.10 | n/p | $0.20 / $0.15 / $0.10 | 50% | n/p | API, HF, Bedrock (same prices) |
| Magistral Small / Medium | n/p | reasoning | GA (listed) | Small: open (licence unverified). Medium: no. | n/p | $0.50 / $2.00 | n/p | $1.50 / $5.00 | 50% | n/p | API |
| Mistral 7B | – | small | listed | Yes / Apache-2.0 | n/p | $0.25 | – | $0.25 | – | – | API |
| Third-party models resold on Mistral: DeepSeek V4.1 Flash 1017, GLM 5.3, GLM 5.3 Flash, GLM-5.4 | – | – | GA | per vendor | 1M | $0.30 / $1.40 / $0.15 / $1.40 | $0.007 / $0.14 / $0.03 / $0.14 | $1.20 / $4.40 / $0.50 / $4.40 | – | – | Mistral API |

Pricing conflict: the mistral.ai/pricing FAQ still says "Mistral Large costs $0.5 in / $1.5 out". That matches Large 3 (also $0.50/$1.50 on Bedrock and Azure). The docs pricing page gives $0.70/$2.10 for Large 4.

**Mistral deprecated, retiring after today**
| Model | API id | Deprecated | Retired |
|---|---|---|---|
| Codestral 25.08 | codestral-2508 | 2026-11-30 | 2026-12-31 |
| Mistral Large 3 | mistral-large-2512 | 2026-10-31 | 2027-04-30 |
| Mistral Medium 3.5 | mistral-medium-3-5 / -latest | 2026-10-31 | 2027-04-30 |
| Voxtral Mini Transcribe 2, Realtime 2602, TTS 2603 | various | 2026-10-31 | 2027-04-30 |

Retired during 2026: Medium 3 and 3.1, Magistral Medium 1.2, Devstral 2, Small 3.2, Magistral Small 1.2, NeMo, Pixtral Large, Large 2.1, and others. Full list: models_overview page.

---

### 4. DeepSeek (first-party API)
Sources: https://api-docs.deepseek.com/quick_start/pricing , https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 , https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro

Prices are shown as **peak / off-peak**. Off-peak is 50% of peak. Peak hours are 01:00–04:00 and 06:00–10:00 UTC, Monday to Friday.

| API id | Version | Cat. | Open weight / licence | Context | Max out | Input (cache miss) | Input (cache hit) | Output | Batch | Benchmarks (HF card) |
|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-flash | DeepSeek-V4.1-Flash-1017 | medium-large, hybrid thinking, vision (763B params) | Yes / MIT | 1M | 384K | $0.30 / $0.15 | $0.006 / $0.003 | $1.20 / $0.60 | n/p | HLE (no tools) 42.6, DeepSWE v1.1 77.0, Terminal-Bench 4.0 42.3, NL2Repo 68.2, BabyVision (tools) 92.5 |
| deepseek-v4-pro | DeepSeek-V4-Pro-0813 | large reasoning (1.6T / 49B active) | Yes / MIT | 1M | 384K | $1.32 / $0.66 | $0.044 / $0.022 | $3.96 / $1.98 | n/p | SWE Verified 80.6, GPQA Diamond 90.1, LiveCodeBench 93.5, HLE 37.7, MMLU-Pro 87.5, Terminal Bench 2.0 67.9 |

- Legacy names `deepseek-v4-flash` and `deepseek-v4-flash-vision-exp` still work. Their underlying models are retired, and requests are served and billed as V4.1-Flash-1017.
- Hosts for V4.1 Flash / Flash 1017 (input / cached / output):
  - Together: $0.30 / $0.006 / $1.20. The Fast variant is $0.60 / $2.40.
  - Fireworks: $0.30 / $0.006 / $1.20. Flex is $0.15 / $0.003 / $0.60. Ultra-fast is $1.20 / $0.024 / $4.80. The US region is 1.5x.
  - Mistral: $0.30 / $0.007 / $1.20.
  - Azure (via Fireworks, Data Zone): V4-Flash $0.15 / $0.03 / $0.31; V4-Pro $1.925 / $0.165 / $3.828.
  - Bedrock lists DeepSeek v3.2 at $0.62 / $1.85.
- Speed: n/p, except that Fireworks "Ultra-fast" is described as "3-6x Standard". No tok/s figure is given.

---

### 5. xAI Grok (closed, API only)
Sources: https://docs.grok.com/docs/models (docs.x.ai redirects here), https://docs.grok.com/docs/models/grok-4.7 , https://docs.grok.com/docs/models/grok-4.3

Prices are shown as **below 200k prompt tokens / at or above 200k**. The higher tier applies to the whole request.

| Model ID | Cat. | Context | Input | Cached | Output | Batch | Rate limit | Reasoning | Open weight |
|---|---|---|---|---|---|---|---|---|---|
| grok-4.7 (alias grok-4.7-latest) | large reasoning | 500k | $2.00 / $4.00 | $0.50 / $1.00 | $6.00 / $12.00 | 20% off | 150 req/s, 50M TPM | low to xhigh (default high) | No |
| grok-4.6 | large | 500k | $2.00 / $4.00 | $0.50 / $1.00 | $6.00 / $12.00 | per model page | n/p | – | No |
| grok-4.5 | large | 500k | $2.00 / $4.00 | $0.30 / $0.60 | $6.00 / $12.00 | per model page | n/p | – | No |
| grok-4.3 | medium reasoning | 1M | $1.25 / $2.50 | $0.20 / $0.40 | $2.50 / $5.00 | 20% off | 37 req/s, 10M TPM | none to xhigh (default low) | No |
| grok-4.20-0309-reasoning / -non-reasoning / -multi-agent-0309 | medium | 1M | $1.25 / $2.50 | $0.20 / $0.40 | $2.50 / $5.00 | per model page | n/p | – | No |

- Max output is not published.
- Benchmarks are not published on the docs pages.
- Deprecated: grok-voice-2.0.
- Azure Foundry also sells Grok 4.3, 4.6, and 4.7 at the same Global prices; Data Zone is +10% (Azure retail API).
- Open weights: only Grok 2.5, released Aug 2025 under the restrictive "Grok 2 Community License". That comes from press reports and was not verified on an official page. No Grok 3 or Grok 4 weights were found.

---

### 6. Qwen: Alibaba Cloud Model Studio (International, Singapore)
Sources: https://www.alibabacloud.com/help/en/model-studio/model-pricing , https://www.alibabacloud.com/help/en/model-studio/qwen4-max , https://huggingface.co/Qwen/Qwen3.8-27B

| Model ID | Cat. | Open weight | Context | Max out | Input | Output | Cache / batch | Free quota |
|---|---|---|---|---|---|---|---|---|
| qwen4-max | large reasoning (flagship) | No | 1,000,000 | 131,072 (262,144 in thinking mode) | $1.50 | $4.50 | Explicit and implicit cache. Batch only in Beijing (50%). | 1M tokens / 90 days |
| qwen3.7-plus (also snapshot -2026-05-26) | medium | No | up to 1M | n/p | $0.40 (≤256K) / $1.20 (256K–1M) | $1.60 / $4.80 | Cache. Limited-time 20% off. | 1M |
| qwen3.8-flash | small | No | up to 1M | n/p | $0.15 | $0.47 | cache | 1M |
| qwen3.7-flash | small | No | up to 1M | n/p | $0.03 / $0.10 / $0.20 (tiers ≤32K / ≤256K / ≤1M) | $0.13 / $0.40 / $0.80 | batch 50%, cache | none |
| qwen3.8-2.4t-a95b | large | Yes (open-source per Alibaba) | n/p | n/p | $2.00 | $6.00 | cache | 1M |
| qwen3.8-27b | medium | Yes / Apache-2.0 | 262,144 native, extensible to 1M | n/p | $0.50 | $3.00 | cache | 1M |
| qwen4-35b-a3b | small MoE | Yes | n/p | n/p | $0.06 | $0.36 | cache | 1M |
| qwen3.6-27b / qwen3.6-35b-a3b | medium / small | Yes | 256K tier | n/p | $0.60 / $0.375 | $3.60 / $2.25 | n/p | none |
| qwen3.5-397b-a17b / 122b-a10b / 27b / 35b-a3b | – | Yes | 256K tier | n/p | $0.60 / $0.40 / $0.30 / $0.25 | $3.60 / $3.20 / $2.40 / $2.00 | n/p | none |

General rules:
- Cache hits are billed at 10% of the input price. Explicit cache creation is billed at 125%.
- Batch is 50% and cannot be combined with cache.
- The Qwen2.5 series is discontinued. `decision-model-preview` is discontinued on 2026-12-14.
- qwen4-max rate limits (Intl): TPM 5M/10M/20M depending on monthly spend. Global deployment: 30,000 RPM and 5M TPM.

Qwen3.8-27B benchmarks (HF card): GPQA Diamond 89.2, LiveCodeBench v6 90.3, SWE-bench Pro 61.7, Terminal Bench 2.1 73.0, IFBench 79.5, HLE 30.8, OSWorld-Verified 84.3.

Qwen open models on other hosts:

| Model | Host | Input | Output | Speed | Source |
|---|---|---|---|---|---|
| qwen3.8-27b | Groq (preview) | $0.80 | $4.00 | 450 tok/s | console.groq.com |
| qwen-3.8-27b | Cerebras | $0.99 | $1.49 | ~1850 tok/s | inference-docs.cerebras.ai/models/qwen-3.8-27b |
| Qwen4 Max | Together | $1.50 (cached $0.075) | $4.50 | n/p | together.ai/pricing |
| Qwen4 Max | Fireworks | $1.50 (cached $0.075) | $4.50 | n/p | fireworks.ai/pricing |
| Qwen3.8 Flash | Together | $0.15 | $0.47 | n/p | together.ai/pricing |
| Qwen3.7 Plus | Together | $0.32 | $1.28 | n/p | together.ai/pricing |
| Qwen3.5-9B | Together | $0.17 | $0.25 | n/p | together.ai/pricing |
| Qwen 3.8 Max | Fireworks | $2.00 (cached $0.25) | $6.00 | n/p | fireworks.ai/pricing |
| Qwen3 Next 80B A3B | Bedrock | $0.15 | $1.20 | n/p | aws.amazon.com/bedrock/pricing |

Cerebras context is 64k on the free tier and 128k paid. Cerebras free and Developer limits are both 300 RPM and 150K uncached TPM.

---

### 7. Cohere Command
Sources: https://docs.cohere.com/docs/models , https://cohere.com/pricing , https://docs.cohere.com/docs/command-a-plus , https://cohere.com/blog/cohere-releases-command-a-plus , Azure retail prices API

| Model ID | Cat. | Open weight | Context | Max out | Price (Cohere) | Price (Azure Global) |
|---|---|---|---|---|---|---|
| command-a-plus-05-2026 | large MoE (218B / 25B active), vision, reasoning | Yes / Apache-2.0 (HF CohereLabs/command-a-plus-05-2026-w4a4) | 128k | 64k | not publicly listed on cohere.com. Contact provider. | $0.80 in / $3.20 out (Data Zone $0.88 / $3.52) |
| command-a-03-2025 | large (111B) | weights on HF (licence not verified this session) | 256k | 8k | not on cohere.com/pricing (third-party sites report $2.50 / $10, unverified) | $2.50 / $10.00 |
| command-a-reasoning-08-2025 | reasoning | unverified | 256k | 32k | not listed | n/p |
| command-a-vision-07-2025 | vision | unverified | 128k | 8k | not listed | n/p |
| command-a-translate-08-2025 | translation | unverified | 8k | 8k | not listed | n/p |
| command-r7b-12-2024 | small | unverified | 128k | 4k | not listed | n/p |
| command-r-08-2024 / command-r-plus-08-2024 | medium / large | unverified | 128k | 4k | R+ 08-2024: $2.50 / $10.00 (R 08-2024 not listed) | n/p |
| tiny-aya-global / earth / fire / water | small (3.35B) | Yes (HF) | 8k | 8k | not listed | n/p |
| c4ai-aya-expanse-32b | medium | unverified | 128k | 4k | $0.50 / $1.50 | n/p |

- Deprecated 2025-09-15: command-r-03-2024, command-r-plus-04-2024, command, command-light.
- Retired 2026-04-04: c4ai-aya-expanse-8b, c4ai-aya-vision-8b.
- Trial keys are free, rate-limited, and not for production. No numeric limits are published.

---

### 8. Meta (Llama / Muse open weights)
Sources: https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B , https://docs.together.ai/docs/serverless-models , Groq pages, Azure retail API

| Model | Cat. | Status | Licence | Context | Host prices (input / cached / output) | Speed | Benchmarks (HF card) |
|---|---|---|---|---|---|---|---|
| Muse Spark Open 816B-A42B | large reasoning, multimodal input (text, image, video, audio) | Released 2026-10-15 | Muse Model License (open weights, gated). Requires "Built with Muse Spark Open" attribution. MaaS providers above $20M revenue need a separate agreement. | 1M | Together $1.25 / $0.15 / $4.25. Fireworks $1.25 / $0.15 / $4.25 (Spot 50% off). Groq Contact Sales (preview, 131k ctx). Azure: catalogue listing, price n/p. | Groq 350 tok/s | GPQA Diamond 89.0, Terminal-Bench 2.1 76.4, OSWorld Verified 80.4, SciCode 58.5, HLE (tools) 61.0, AA Intelligence Index 39 |
| Muse Glimmer 30B | medium | GA on Together | unverified | 131,072 | Together $0.35 / $0.04 / $1.50 | n/p | n/p |
| Llama 3.3 70B | medium | Removed from Groq (2026-08-16) | Llama 3.3 Community | 128k | Azure Global $0.71 / $0.71 (Data Zone $0.781 / $0.781) | n/p | – |
| Llama 4 Maverick 17B | medium | Removed from Groq 2026-03-09 | Llama 4 Community | n/p | Azure Global $0.25 / $1.00 | n/p | – |
| Llama 3.1 8B | small | Removed from Groq (2026-08-16) | Llama 3.1 Community | 128k | Groq "Contact Sales" | 560 tok/s (Groq) | – |

- Together's current serverless catalogue lists **no Llama models**.
- Fireworks pricing pages list **no Llama models**. They would fall under Fireworks size tiers: >16B is $0.90.
- Bedrock Llama 3.x/4 prices did not render on the pricing page (unverified).
- llama.com now redirects to developer.meta.com/ai.

---

### 9. Other hosts summary

**Together AI** (https://www.together.ai/pricing , https://docs.together.ai/docs/serverless-models)
- Serves 24 serverless chat models: Kimi K3 / K3.1 Pro, GLM-5.2 / 5.3 / 5.3-Flash, MiniMax M3.1 Flash, Nemotron 3.5 Super VL, Step 5, Tencent Hy4, and others.
- Does not list gpt-oss, Llama, or Mistral.
- Batch column header is shown but has no values (unverified).
- Speed: n/p.

**Fireworks AI** (https://fireworks.ai/pricing , https://docs.fireworks.ai/serverless/pricing)
- Pricing modes: Standard, Priority (about 1.25–1.5x), and Spot (50% off, may return 429).
- Flex (50% off, slower) is available on DeepSeek V4.1 Flash 1017, GLM 5.3, and GLM 5.3 Flash.
- Size tiers for unlisted models: <4B $0.10, 4–16B $0.20, >16B $0.90, MoE ≤56B $0.50, MoE 56.1–176B $1.20 (same rate for input and output).
- Speed claims: "Fast mode 100+ tok/s" and "Ultra-fast 3-6x Standard". No per-model tok/s figures.
- Batch: not covered on the pricing pages.

**Cerebras** (https://inference-docs.cerebras.ai/models/overview)
- Only two public models:
  - gpt-oss-120b: ~3000 tok/s, $0.35 / $0.75.
  - qwen-3.8-27b: ~1850 tok/s, $0.99 / $1.49.
- The free tier is "not for production". Adding a payment method gives a $5 credit.
- gpt-oss-120b limits: free 5 RPM / 30K uncached TPM / 90K total TPM / 1M TPD. Developer 1K RPM / 500K uncached TPM / 1.5M total TPM / no daily limit.
- TTFT: n/p.

**Amazon Bedrock** (https://aws.amazon.com/bedrock/pricing/)

| Model | Input | Output |
|---|---|---|
| Mistral Large 3 | $0.50 | $1.50 |
| Devstral 2 123B | $0.40 | $2.00 |
| Magistral Small 1.2 | $0.50 | $1.50 |
| Ministral 14B / 8B / 3B | $0.20 / $0.15 / $0.10 | $0.20 / $0.15 / $0.10 |
| DeepSeek v3.2 | $0.62 | $1.85 |
| Qwen3 Next 80B | $0.15 | $1.20 |
| Qwen3 VL 235B | $0.53 | $2.66 |
| Qwen3 Coder Next | $0.50 | $1.20 |
| Kimi K2.5 | $0.60 | $3.00 |
| Kimi 3 (Global CRIS) | $3.00 | $15.00 |
| MiniMax M2.5 | $0.30 | $1.20 |

- Batch is 50% off for select models.
- gpt-oss, Llama, Nova, Cohere, and AI21 US-East prices did not render on the page (unverified).

**Azure AI Foundry** (prices.azure.com retail API, region eastus2; Global / Data Zone)

| Model | Input | Output | Notes |
|---|---|---|---|
| gpt-oss-120b | $0.15 | $0.60 | |
| Mistral Large 4 | $0.70 | $2.10 | cached $0.07 |
| Mistral Large 3 | $0.50 | $1.50 | |
| Mistral Medium 3.5 | $1.50 | $7.50 | |
| Codestral | $0.30 | $0.90 | |
| Llama 3.3 70B | $0.71 | $0.71 | |
| Llama 4 Maverick | $0.25 | $1.00 | |
| Command A | $2.50 | $10.00 | |
| Command A Plus | $0.80 | $3.20 | |
| Grok 4.3 / 4.6 | $1.25 / $2.00 | $2.50 / $6.00 | |
| Kimi K3 (Baseten) | $3.00 | $15.00 | |
| Kimi K3.1 (Baseten) | $2.00 | $10.00 | |

Data Zone prices are about +10%.

---

### 10. Brief: other production-grade providers

| Provider / model | Open weight | Context / max out | Price | Source |
|---|---|---|---|---|
| Amazon Nova v1: Premier / Pro / Lite / Micro (`amazon.nova-*-v1:0`) | No | 1M / 300k / 300k / 128k ctx; 10k max out | US price unverified (Bedrock table did not render). Nova 2 exists; see the Nova 2 user guide. | docs.aws.amazon.com/nova/latest/userguide/what-is-nova.html |
| Microsoft Phi-4 / Phi-4-reasoning | Yes (MIT on HF, not re-verified this session) | n/p | Azure $0.125 in / $0.50 out | prices.azure.com |
| Phi-4-mini / Phi-4-mini-reasoning | Yes | n/p | Azure $0.075 / $0.30 | prices.azure.com |
| Phi-4-multimodal (Mini MM) | Yes | n/p | Azure $0.08 / $0.32 (audio in $4.00/1M) | prices.azure.com |
| AI21 Jamba Mini / Jamba Large | licence not shown on the pricing page | n/p | $0.20 / $0.40 ; $2.00 / $8.00 | ai21.com/pricing |

---

### Caveats
1. Model names and prices in late 2026 differ sharply from older knowledge: gpt-oss prices on Groq rose, the Llama 3.x and 4 models were removed from Groq, and Meta's current open model is "Muse Spark Open". Every figure above comes from the live pages on 2026-12-10, but those pages change often.
2. Groq's models page still lists llama-3.1-8b-instant and llama-3.3-70b-versatile as "Production" with "Contact Sales" pricing, while the deprecations page says both shut down on 2026-08-16. Neither appears in the free or Developer rate-limit tables. Treat them as unavailable for new free-tier work.
3. On the Groq free tier, gpt-oss-120b and gpt-oss-20b allow only 8K TPM and 200K TPD. A RAG prompt of about 6–8K tokens could hit the TPM limit with roughly one request per minute.
4. Benchmarks are vendor-reported. Groq-page and HF-card figures for gpt-oss use different eval setups.
5. Fields marked unverified or n/p were not on official pages. The Bedrock US prices for gpt-oss, Llama, and Nova and the Cohere first-party Command A prices were not rendered or listed.

