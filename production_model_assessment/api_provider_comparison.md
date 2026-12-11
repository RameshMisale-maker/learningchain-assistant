# API Provider Comparison

How the API providers compare for a production deployment: free tiers, rate limits, billing, SLA, enterprise support,
data privacy and regional availability (EU and India). Read on official pages on **2026-12-10**; rows taken from a
web-search summary of an official page are marked **[search summary]**, third-party figures **[3rd-party]**.

## 1. API key types: what you actually get

An API key is an **account credential**, not a model. The same model can be reachable through several providers
(e.g. `gpt-oss-120b` on Groq, Cerebras, Azure and Bedrock; Claude on Anthropic, Bedrock, Vertex and Foundry), and one
key can be limited to a subset of a provider's models. Model availability and key tier are separate questions.

| | Free API key | Paid (pay-as-you-go) key | Enterprise access | Self-hosted open-weight model |
|---|---|---|---|---|
| What it is | Account on a free tier | Account with billing; usage tiers grow with spend | Contract with the provider or a cloud (Azure / Bedrock / Vertex) | Model weights you run on your own GPUs |
| Who offers it | Groq, Google Gemini API, Cohere (trial), Voyage (free tokens), Jina, Cerebras | All providers (Anthropic: $5 minimum, no free tier) | OpenAI Scale / Reserved Tier, Anthropic Custom tier, Azure PTU, Bedrock / Vertex provisioned throughput | `gpt-oss`, Mistral Small 4 / Large 4, DeepSeek V4, Qwen3.x, Muse Spark Open, BGE / Qwen3 embeddings |
| Limits | Very low (Groq `gpt-oss`: 30 RPM / 8K TPM / 200K tokens per day, about one RAG answer per minute) | Thousands of RPM, millions of TPM (e.g. Anthropic Start tier: Sonnet 5.5 4,000 RPM / 2M input TPM) | Negotiated, with dedicated capacity | Your hardware |
| Data use | **Gemini free tier trains on your data with human review**; Cohere trial is not for production | Not used for training by default (OpenAI, Anthropic, Google paid, Azure, Bedrock, Groq). **DeepSeek may train on inputs.** | Contractual DPA, zero data retention options, BAA | Never leaves your infrastructure |
| SLA | None | Usually none for standard (Bedrock / Azure 99.9%, Vertex 99.5%) | Contractual (99.5–99.9%) | Your own |
| Production use | **No**: limits and terms make it unsuitable (this chatbot's evaluations hit the Groq daily cap repeatedly) | Yes | Yes, for regulated / high-volume use | Yes, if you can run GPUs |

**For this project:** the chatbot runs on the **Groq free key** today. During the 10 Dec evaluation it ran out of the
daily token budget after ~70 answers, so it served "AI service temporarily unavailable" to 17 questions. **A paid key
(Groq Developer plan, or a Claude / OpenAI / Gemini paid account) is the minimum for production.**

## 2. Production suitability summary

| Provider | Production fit for this chatbot | Main reason |
|---|---|---|
| Anthropic (direct) | Good | Strong grounded answering; no long-context surcharge; ISO 27001 / 42001, SOC 2. **No EU / India residency on the direct API**; no public SLA |
| Amazon Bedrock / Google Vertex | Best for enterprise | Claude and other models with a **99.9% (Bedrock) / 99.5% (Vertex) SLA**, regional processing (Mumbai listed on both) |
| Azure AI Foundry | Best for enterprise (OpenAI models) | 99.9% SLA, EU Data Zone, India regions (per-model availability to verify) |
| OpenAI (direct) | Good | Cheapest strong small model (`gpt-6-luna`); **only provider with in-India processing**, for `gpt-6-luna` |
| Google Gemini API | Paid tier only | No SLA; free tier trains on data |
| Groq | Good as secondary / low-cost | Fast open models, simple OpenAI-compatible API; no public SLA; free tier far too small |
| Mistral | Good for EU residency | EU regional endpoint; open weights for self-hosting |
| DeepSeek | **Not recommended** for company data | Data stored in PRC, may be used for training, no ZDR, no SLA |
| xAI | Possible | Large limits even at Tier 0; no public SLA; no EU / India residency |

## 3. Detailed comparison tables


All pages were read on **2026-12-10**. Sources are official vendor pages unless a row is marked **[3rd-party]** or **[search summary]**. A **[search summary]** row was taken from a web-search result summary of the named official URL, not from a full fetch of that page.
"unverified" = could not confirm on an official page. "not publicly listed" = the official page I read does not state it.
Model names and prices are as the vendor pages show them on the read date. They change often.

---

### 0. USD to INR exchange rate

| Item | Value | Date of rate | Source | Read |
|---|---|---|---|---|
| RBI/FBIL reference rate USD-INR | **92.4109** | 09-Dec-2026 | https://www.msei.in/markets/Currency/Historical-Data/RBIReferenceRateArchives.aspx (Metropolitan Stock Exchange of India, which republishes the RBI reference rate archive) | 2026-12-10 |
| Previous days | 08-Dec: 92.5540; 07-Dec: 92.6882; 02-Dec: 92.9318; 01-Dec: 92.0456 | | same | 2026-12-10 |

Caveat: I could not load the RBI/FBIL pages directly, so this value comes from the exchange's republished archive. Check it at https://www.fbil.org.in before using it in contracts.

---

### 1. Free tier

| Provider | Free tier? | Exact limits / models | Free-tier data used for training? | Source | Read |
|---|---|---|---|---|---|
| OpenAI | Yes ("Free" usage tier) | Only for orgs in an allowed geography. Monthly usage limit **$100**. The page gives **no free-tier RPM/RPD/TPM** and no model list. | API data is not used for training by default (since 1 Mar 2023). The page has no separate free-tier rule. | https://developers.openai.com/api/docs/guides/rate-limits ; https://developers.openai.com/api/docs/guides/your-data | 2026-12-10 |
| Anthropic | **No** | "The Claude API has no free tier or self-serve trial, and new accounts don't include free credits." Minimum credit purchase is $5. Enterprise trials go through sales. New orgs may start in a lower "Evaluation tier". | n/a | https://platform.claude.com/docs/en/about-claude/pricing (FAQ) ; https://platform.claude.com/docs/en/api/rate-limits | 2026-12-10 |
| Google Gemini API (AI Studio) | Yes | Models on the free tier include Gemini 4 Hydrogen, 3.8 Flash, 3.6 Flash, 3.5 Flash-Lite and 3.1 Flash-Lite. Not on the free tier: Gemini 4 Carbon/Neon/Argon and 3.1 Pro Preview. Free-tier limits listed: Gemini Decision 1 at 200 RPM / 50K TPM / 10K RPD; Gemini 4 Live at 65K TPM. **No free-tier numbers are listed for the Flash models** on the docs page (it says to check the AI Studio console). | **Yes** for unpaid services. Content is used to improve Google products and **human reviewers may read it**. Paid tier: No. In the EEA/CH/UK, only Paid Services may be used when serving end users. | https://aistudio.google.com/docs/rate-limits ; https://aistudio.google.com/docs/pricing ; https://aistudio.google.com/docs/terms | 2026-12-10 |
| Google Vertex AI | No free model tier found. Google Cloud trial credits not verified. | not publicly listed | No training without permission (all managed Gemini models) | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/data-governance | 2026-12-10 |
| Azure OpenAI / Foundry | A quota "Free tier (Tier 0)" exists. Usage is still billed to the Azure subscription; whether it is free of charge is unverified. | Tier 0 (GlobalStandard): gpt-4.1-mini 200 RPM / 200K TPM; o4-mini 100 RPM / 100K TPM; gpt-5-mini 0/0; text-embedding-3-small 1000 req/10s, 1M TPM. Tier 0 subscriptions cannot request quota increases. | No (customer data is not used to train foundation models) | https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits (updated 2026-08-20) | 2026-12-10 |
| Amazon Bedrock | The pricing page has a "Get started for free" link but **lists no Bedrock-specific free allowance** | not publicly listed | No (model providers have no access to prompts/completions) | https://aws.amazon.com/bedrock/pricing/ ; https://docs.aws.amazon.com/bedrock/latest/userguide/data-protection.html | 2026-12-10 |
| Groq | Yes ("Free Plan Limits" tab exists) | The docs table shows openai/gpt-oss-120b and gpt-oss-20b at **30 RPM / 1K RPD / 8K TPM / 200K TPD**. The page text says the limits shown are "base limits for the Developer plan", so it is **ambiguous** which plan the table describes. Third-party sources attribute these figures to Free. | Not stated (default is no retention of inference data) | https://console.groq.com/docs/rate-limits ; https://console.groq.com/docs/your-data | 2026-12-10 |
| Mistral | Partly. "Free mode" includes a monthly allowance for Vibe/Studio but **"no API usage"**. API calls return HTTP 402 until pay-as-you-go prepaid credits or Pro/Team is enabled. | n/a for the API | The Experiment plan can opt out of training in Admin Console > Privacy. Scale plans are opted out by default. | https://docs.mistral.ai/deployment/laplateforme/tier/ ; https://help.mistral.ai/en/articles/347614-can-i-opt-out-of-my-input-or-output-data-being-used-for-training **[search summary]** | 2026-12-10 |
| Cohere | Yes (Trial key, **not for production or commercial use**) | Chat models 20 RPM, Embed 2,000 inputs/min, Rerank 10 RPM, Tokenize 100 RPM. **1,000 API calls/month** cap. | Trial keys fall under the ToU/Privacy Policy, not the Enterprise Data Commitments. A "Data Controls" opt-out toggle exists. | https://docs.cohere.com/docs/rate-limits ; https://cohere.com/pricing ; https://cohere.com/data-usage-policy | 2026-12-10 |
| DeepSeek | No free tier on the pricing page. A "granted balance" is mentioned, but how it is granted is not stated. | n/a | The privacy policy says inputs may be used to train/improve models, with opt-out by email to privacy@deepseek.com | https://api-docs.deepseek.com/quick_start/pricing ; https://cdn.deepseek.com/policies/en-US/deepseek-privacy-policy.html | 2026-12-10 |
| xAI (docs now at docs.grok.com; the security FAQ names the operator "SpaceXSI") | Tier 0 ($0 cumulative spend) is the default rate tier. **Free credits not mentioned.** | Tier 0: grok-4.7 at 150 RPS / 50M TPM; grok-4.3 at 37 RPS / 10M TPM | No training without explicit permission | https://docs.grok.com/docs/key-information/consumption-and-rate-limits ; https://docs.grok.com/docs/resources/faq-api/security | 2026-12-10 |
| Together AI | Not listed on the pricing page | not publicly listed | Training off by default (opt-in only) | https://www.together.ai/pricing ; https://docs.together.ai/docs/zero-data-retention | 2026-12-10 |
| Fireworks AI | No general free credits listed. 10 RPM without a payment method or credits. | 10 RPM account-wide without a payment method | Not used for training without opt-in **[search summary]** | https://docs.fireworks.ai/guides/quotas_usage/rate-limits ; https://fireworks.ai/pricing | 2026-12-10 |
| Voyage AI (MongoDB) | Yes: free tokens per account | 200M free tokens each for voyage-4-large/4/4-lite/context-4/code-4 and rerank-3/3-lite. 50M for finance-2/law-2. Without a payment method: **3 RPM / 10K TPM** (per MongoDB docs **[search summary]**). Free tokens do not apply to Batch. | MongoDB "can collect the data you send ... and use it to improve Voyage AI models". Org-level setting; the default is not stated on the page read. | https://docs.voyageai.com/docs/pricing ; https://www.mongodb.com/docs/voyageai/management/rate-limits/ ; https://www.mongodb.com/docs/voyageai/management/model-training-data/ | 2026-12-10 |
| Jina AI (acquired by Elastic, Oct 2025 **[3rd-party]**) | Yes ("Free API Key") | Embeddings/Reranker: 100 RPM & 100K TPM (free). Reader: 20 RPM with no key, 500 RPM with a free key. Free token amount **unverified**: third parties say 10M or 1M. | not publicly listed | https://jina.ai/api-dashboard/rate-limit ; https://jina.ai/api-dashboard/pricing/ | 2026-12-10 |

---

### 2. Paid tiers and how limits grow

| Provider | Tier mechanism | Example limit on lowest paid tier (mainstream model) | Source | Read |
|---|---|---|---|---|
| OpenAI | Auto-upgrade on cumulative credit purchases: **Build** at $5 ($500/mo cap), **Launch** at $100 ($5K/mo), **Grow** at $500 ($200K/mo). Higher limits via sales. | Build tier: GPT "Astra/Sol/Terra" at **5,000 RPM / 1M TPM**; "Luna" at 5,000 RPM / 2M TPM | https://developers.openai.com/api/docs/guides/rate-limits | 2026-12-10 |
| Anthropic | Tiers are **Start** ($500/mo spend cap), **Build** ($1,000), **Scale** ($200,000) and **Custom** (no cap). Placement is automatic, based on usage history and account standing. **Ramp limits** cap sudden growth. Cached reads do not count toward ITPM. | Start tier: Claude Sonnet 5.5 at **4,000 RPM / 2M ITPM / 400K OTPM**; Sonnet 4.6 at 1,000 RPM / 2M / 400K | https://platform.claude.com/docs/en/api/rate-limits | 2026-12-10 |
| Gemini API | **Tier 1**: billing set up plus $5 prepay (cap $250). **Tier 2**: $100 paid (postpay: plus 3 days), cap $2,000. **Tier 3**: $1,000 paid (postpay: plus 30 days), cap $20K to $100K+. | Tier 1 RPM/TPM for Flash **not listed on the docs page** (only batch enqueued tokens, e.g. 3M for Gemini 3.8 Flash). Check the AI Studio console. | https://aistudio.google.com/docs/rate-limits | 2026-12-10 |
| Vertex AI | Standard pay-as-you-go quotas plus Provisioned Throughput. Specific default quotas not captured. | unverified | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/data-governance | 2026-12-10 |
| Azure OpenAI / Foundry | 7 quota tiers (Free/Tier 0 to Tier 6). Auto-upgrade based on consumption, payment history and EA/MCA-E status (opt-out possible). Subscription-level quota pools since 7 May 2026. Quota increases by request form. | Tier 1 GlobalStandard: gpt-5.4-mini at **1,000 RPM / 1M TPM**; gpt-6.2-sol at 250 RPM / 250K TPM (DataZone: 100 / 100K) | https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits | 2026-12-10 |
| Amazon Bedrock | Per-account, per-region Service Quotas (on-demand vs cross-region inference profile). Defaults can be lower for new accounts. Increases via Service Quotas. | AWS announcement: Claude Sonnet 4.5 defaults of **5M TPM / 1,000 RPM** "aligning with commercial AWS regions" | https://aws.amazon.com/about-aws/whats-new/2026/02/amazon-bedrock-s4.5-quota-aws-govcloud-us **[search summary]** ; https://docs.aws.amazon.com/bedrock/latest/userguide/quotas-runtime.html | 2026-12-10 |
| Groq | Free to Developer plan (higher limits, Batch, Flex). Enterprise limits on request. | Developer plan for gpt-oss-120b: ~1K RPM / 500K RPD / 250K TPM **[3rd-party]**. Not confirmed on the official page. | https://console.groq.com/docs/rate-limits | 2026-12-10 |
| Mistral | Pay-as-you-go via prepaid credits. Per-model TPM and RPS limits are shown in the Admin panel. Higher limits by contacting support. | not publicly listed (console only) | https://docs.mistral.ai/deployment/laplateforme/tier/ | 2026-12-10 |
| Cohere | Trial key, then Production key (pay-as-you-go). Evaluation keys via sales. | Production: most Chat models **500 RPM**, Embed 2,000 inputs/min, Rerank 1,000 RPM. Newer variants (e.g. Command A Reasoning) behave like trial keys: contact sales. | https://docs.cohere.com/docs/rate-limits | 2026-12-10 |
| DeepSeek | **Concurrency-based**, not RPM: deepseek-flash 2,500 concurrent, deepseek-v4-pro 500 concurrent. Increase via a free capacity form. Waiting requests stay queued; the connection closes if inference hasn't started within 10 min. | as stated | https://api-docs.deepseek.com/quick_start/rate_limit | 2026-12-10 |
| xAI | Cumulative spend since 1 Jan 2026: Tier 1 $50, Tier 2 $250, Tier 3 $1,000, Tier 4 $5,000, Enterprise on request. Tiers never downgrade. | Tier 0/1 grok-4.7 at 150 RPS / 50M TPM (Tier 4: 500 RPS / 100M TPM) | https://docs.grok.com/docs/key-information/consumption-and-rate-limits | 2026-12-10 |
| Together AI | Serverless is best-effort. Model-specific custom limits apply under high demand. Enterprise/Scale contracts carry purchased limits. Provisioned throughput comes with an SLA. | not publicly listed | https://docs.together.ai/docs/rate-limits | 2026-12-10 |
| Fireworks AI | 6,000 RPM account-wide with a payment method plus credits. Serverless TPM adapts to the spend tier: Tier 1 (payment method), Tier 2 ($50), Tier 3 ($500), Tier 4 ($5,000), Unlimited (sales). | 6,000 RPM. TPM not listed. | https://docs.fireworks.ai/guides/quotas_usage/rate-limits | 2026-12-10 |
| Voyage AI | Tier 1 = payment method added. Tier 2 = $100 billed (2x limits). Tier 3 = $1,000 billed (3x limits). | Tier 1: voyage-4 at **2,000 RPM / 8M TPM**; voyage-4-lite at 16M TPM; voyage-4-large at 3M TPM | https://docs.voyageai.com/docs/rate-limits | 2026-12-10 |
| Jina AI | Free, Paid and Premium keys | Embeddings/Reranker: Paid **500 RPM / 2M TPM**; Premium 5,000 RPM / 50M TPM | https://jina.ai/api-dashboard/rate-limit | 2026-12-10 |

---

### 3. Billing structure

| Provider | Payment model | Batch discount | Prompt caching | Other | Source | Read |
|---|---|---|---|---|---|---|
| OpenAI | Prepaid credit purchases drive tiers (tier qualification is based on credit purchases). Enterprise invoicing: not publicly detailed. | ~50% (Batch) | Cached input is ~90-95% off on current flagships (e.g. gpt-6.2-sol $0.10 vs $2.00 input) | Flex ~50% off (being wound down). "Fast" (ex-Priority, renamed 30 Jul 2026) ~2x. Ultrafast 3x, rising to 6x from 1 Mar 2027. **+10% for data-residency endpoints** (models released on or after 5 Mar 2026). Example prices per 1M tokens: gpt-6.2-sol $2/$10; gpt-5.4-mini $0.75/$4.50 | https://developers.openai.com/api/docs/pricing ; https://developers.openai.com/api/docs/guides/rate-limits | 2026-12-10 |
| Anthropic | Prepaid credits (min $5) by card. Invoicing for enterprise. Billed on monthly usage in USD. Marketplace billing via AWS/Azure (CCUs, postpaid). | 50% | 5-min write 1.25x, 1-h write 2x, read 0.1x (0.05x on Opus/Sonnet 5.5; 0.025x on Fable/Mythos 5.1+) | US-only inference (`inference_geo: "us"`) costs 1.1x. Example per 1M tokens: Sonnet 5.5 $2/$10; Haiku 5.5 $0.10/$0.50 (≤100K prompt); Opus 5.5 $4/$20 | https://platform.claude.com/docs/en/about-claude/pricing | 2026-12-10 |
| Gemini API | Prepay or Postpay (Cloud billing account) | 50% (Batch API) | Context caching e.g. $0.075/1M (Gemini 3.8 Flash, to 31 Dec 2026, then $0.15) | Gemini 3.8 Flash $0.75/$3.75 per 1M, **rising to $1.50/$7.50 on 1 Jan 2027**. Gemini 4 Carbon $4/$20. | https://aistudio.google.com/docs/pricing ; https://aistudio.google.com/docs/rate-limits | 2026-12-10 |
| Vertex AI | Google Cloud billing (monthly invoice/postpay) | not captured | Cache deleted within 24h | Provisioned Throughput available | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/data-governance | 2026-12-10 |
| Azure OpenAI / Foundry | Azure subscription billing (pay-as-you-go, EA/MCA). PTU (provisioned) available. | Global Batch exists (quota in enqueued tokens). Discount % not captured. | not captured | Claude in Foundry is billed via Azure Marketplace CCUs | https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits ; https://platform.claude.com/docs/en/about-claude/pricing | 2026-12-10 |
| Amazon Bedrock | AWS monthly bill. On-demand per token. Provisioned Throughput hourly per model unit (no-commit, 1-month or 6-month). | 50% for select models (Anthropic, Meta, Mistral, Amazon) | Cache reads priced separately | Priority tier +75%. Flex −50%. Regional vs global cross-region inference pricing differs (regional +10% for Claude 4.5+ per Anthropic docs). | https://aws.amazon.com/bedrock/pricing/ | 2026-12-10 |
| Groq | Free / Developer (paid) / Enterprise. Pricing page now enterprise/capacity-oriented. | 50% **[3rd-party]** | 50%, does not stack with batch **[3rd-party]**. Cached tokens don't count toward rate limits (official). | gpt-oss-120b $0.15/$0.60 per 1M **[3rd-party]** | https://console.groq.com/docs/rate-limits ; https://groq.com/pricing | 2026-12-10 |
| Mistral | Pay-as-you-go from prepaid credits | 50% | "up to 90%" lower input cost for repeated prompts | Mistral Large listed at $0.5/$1.5 per 1M (as shown on page). Enterprise: custom SLAs, private deployment. | https://mistral.ai/pricing ; https://docs.mistral.ai/deployment/laplateforme/tier/ | 2026-12-10 |
| Cohere | Pay-as-you-go. Billed at end of calendar month or when the balance reaches $250. | not listed | not listed | Model Vault priced per GPU-hour. Reserved capacity and monthly/annual commits via sales. | https://cohere.com/pricing | 2026-12-10 |
| DeepSeek | Prepaid top-up balance (granted balance used first) | none listed | Cache-hit pricing: deepseek-flash $0.006 vs $0.30 miss (peak) | **Off-peak 50% off** (peak = 01-04 and 06-10 UTC, Mon-Fri). deepseek-v4-pro $1.32/$3.96 peak. | https://api-docs.deepseek.com/quick_start/pricing | 2026-12-10 |
| xAI | Prepaid credits or fulfilled invoices count toward tiers | not stated | Cached tokens billed at a reduced rate (still count toward TPM) | US endpoint +10% | https://docs.grok.com/docs/key-information/consumption-and-rate-limits ; https://docs.grok.com/docs/resources/faq-api/security | 2026-12-10 |
| Together AI | not stated on pricing page | Batch price column exists; % not stated | Cached input cheaper (e.g. GLM-5.3 $1.26 vs $0.234) | Dedicated H100 $5.49/GPU-hr | https://www.together.ai/pricing | 2026-12-10 |
| Fireworks AI | Prepaid credits. Monthly spend limit pauses service at 100%. | Spot/Flex 50% off | Cached input ≥50% off, no write fee | On-demand H100 $8.00/hr, billed per GPU-second | https://fireworks.ai/pricing ; https://docs.fireworks.ai/guides/quotas_usage/rate-limits | 2026-12-10 |
| Voyage AI | Pay-as-you-go after free tokens | **33% off**, 12-h window | n/a | voyage-4 $0.06/1M; voyage-4-large $0.12; rerank-3 $0.05 | https://docs.voyageai.com/docs/pricing | 2026-12-10 |
| Jina AI | Prepaid token top-ups, optional auto top-up. USD/EUR. | not listed | n/a | Also sold via AWS SageMaker, Azure, GCP marketplaces | https://jina.ai/api-dashboard/pricing/ | 2026-12-10 |

---

### 4. SLA / uptime and status page

| Provider | Published SLA | Status page | Source | Read |
|---|---|---|---|---|
| OpenAI | Standard pay-as-you-go: **no public SLA**. **Scale Tier: 99.9% uptime SLA** (Enterprise, models before GPT-5.6; newer models use "Reserved Tier"). Latency SLA measured as p50 per 5 min. | https://status.openai.com (resolved 200) | https://openai.com/api-scale-tier **[search summary]** ; https://openai.com/api-reserved-tier/ | 2026-12-10 |
| Anthropic | **No public contractual SLA** for standard. Priority Tier **targets 99.5%** uptime, and **new Priority Tier commitments are no longer sold**. | https://status.claude.com (resolved 200) | https://platform.claude.com/docs/en/api/service-tiers **[search summary]** | 2026-12-10 |
| Gemini API (AI Studio) | **No SLA** in the terms ("experimental technology") | unverified (aistudio.google.com/status did not resolve from this environment) | https://aistudio.google.com/docs/terms | 2026-12-10 |
| Vertex AI | **99.5%** monthly uptime for Gemini generateContent/streamGenerateContent. Provisioned Throughput has an additional latency objective. | https://status.cloud.google.com (not reachable from this environment) | https://cloud.google.com/vertex-ai/generative-ai/sla **[search summary]** (page did not render fully) | 2026-12-10 |
| Azure OpenAI / Foundry | **99.9%** for Standard (pay-as-you-go) and Provisioned Managed (Microsoft blog). Latency SLA for provisioned. Full text is in the Microsoft Online Services SLA (Dec 2026 version listed). | https://azure.status.microsoft/en-us/status (resolved 200) | https://azure.microsoft.com/en-us/blog/accelerate-scale-with-azure-openai-service-provisioned-offering/ **[search summary]** ; https://www.microsoft.com/licensing/docs/view/Service-Level-Agreements-SLA-for-Online-Services | 2026-12-10 |
| Amazon Bedrock | **99.9%** per region. Credits: 10% below 99.9%, 25% below 99.0%, 100% below 95.0%. | https://health.aws.amazon.com/health/status (resolved 200) | https://aws.amazon.com/bedrock/sla/ | 2026-12-10 |
| Groq | **no public SLA** found | https://groqstatus.com (resolved 200) | https://groq.com/pricing | 2026-12-10 |
| Mistral | Standard: no public SLA %. "Priority Tier" (public preview, Aug 2026) offers an uptime SLA (% not stated). Enterprise: custom SLAs. | unverified | https://mistral.ai/news/regional-inference-open-models-new-compute/ ; https://mistral.ai/pricing | 2026-12-10 |
| Cohere | **no public SLA** found | https://status.cohere.com (resolved 200) | https://cohere.com/pricing | 2026-12-10 |
| DeepSeek | **no public SLA** | unverified | https://api-docs.deepseek.com/quick_start/rate_limit | 2026-12-10 |
| xAI | **no public SLA** found | unverified | https://docs.grok.com/docs/resources/faq-api/security | 2026-12-10 |
| Together AI | Serverless best-effort. **Provisioned throughput "under a service level agreement"** (% not stated). | unverified | https://docs.together.ai/docs/rate-limits | 2026-12-10 |
| Fireworks AI | **Reserved Throughput: throughput SLA + 99.9% uptime terms.** Usage above the reservation is not covered. Serverless: no public SLA. | https://status.fireworks.ai (resolved 200) | https://fireworks.ai/pricing | 2026-12-10 |
| Voyage AI | **no public SLA** found | unverified | - | 2026-12-10 |
| Jina AI | **no public SLA** found | https://status.jina.ai (resolved 200; content not checked) | - | 2026-12-10 |

---

### 5. Enterprise offering

| Provider | SSO / admin | Dedicated / provisioned capacity | Support | Source | Read |
|---|---|---|---|---|---|
| OpenAI | SAML SSO (Enterprise) | Scale Tier / Reserved Tier; "Private Inference" (+40% uplift) | Enterprise 24/7 priority support, SLAs, custom legal terms (ChatGPT Enterprise page) | https://openai.com/enterprise-privacy/ ; https://developers.openai.com/api/docs/pricing | 2026-12-10 |
| Anthropic | Workspaces, Admin API (SSO for API Console not verified) | Custom tier via sales. Priority Tier closed to new buyers. Volume discounts negotiated. | Dedicated support for enterprise (pricing page) | https://platform.claude.com/docs/en/about-claude/pricing | 2026-12-10 |
| Gemini API | Google Cloud project/IAM (not verified in detail) | not publicly listed | not publicly listed | - | 2026-12-10 |
| Vertex AI | Google Cloud IAM | Provisioned Throughput | Google Cloud support plans (not fetched) | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/data-governance | 2026-12-10 |
| Azure OpenAI / Foundry | Entra ID (Azure) | PTU (Provisioned Managed) with latency SLA | Azure support plans (not fetched) | https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits | 2026-12-10 |
| Amazon Bedrock | IAM / IAM Identity Center | Provisioned Throughput (hourly; 1- or 6-month terms) | AWS Support plans | https://aws.amazon.com/bedrock/pricing/ ; https://docs.aws.amazon.com/bedrock/latest/userguide/data-protection.html | 2026-12-10 |
| Groq | not publicly listed | Capacity offtake "from bare metal to model-as-a-service". Enterprise limits. | Talk to sales | https://groq.com/pricing | 2026-12-10 |
| Mistral | not publicly listed | Private deployments; Priority Tier (preview) | Dedicated support (enterprise) | https://mistral.ai/pricing | 2026-12-10 |
| Cohere | not publicly listed | Private deployment, Model Vault (per GPU-hr), reserved capacity | via sales | https://cohere.com/pricing | 2026-12-10 |
| DeepSeek | not publicly listed | not publicly listed | not publicly listed | - | 2026-12-10 |
| xAI | not publicly listed | Enterprise tier on request | not publicly listed | https://docs.grok.com/docs/key-information/consumption-and-rate-limits | 2026-12-10 |
| Together AI | not publicly listed | Dedicated endpoints, GPU clusters, provisioned throughput | via sales | https://www.together.ai/pricing | 2026-12-10 |
| Fireworks AI | Account-wide content-storage blocking policy | Reserved Throughput; Fireworks Sovereign (private preview, runs in your cloud) | via sales | https://fireworks.ai/pricing | 2026-12-10 |
| Voyage AI | not publicly listed | Available via MongoDB Atlas | not publicly listed | https://www.mongodb.com/docs/voyageai/management/rate-limits/ | 2026-12-10 |
| Jina AI | not publicly listed | Cloud marketplace self-deploy (AWS/Azure/GCP) | Contact sales | https://jina.ai/api-dashboard/pricing/ | 2026-12-10 |

---

### 6. Data privacy and compliance

| Provider | Default API retention | Zero-data-retention option | Trains on API data? | Certifications / statements | Source | Read |
|---|---|---|---|---|---|---|
| OpenAI | Abuse-monitoring logs **up to 30 days**. Stateful endpoints (Files, Assistants, Batches, etc.) kept until deleted. | ZDR / Modified Abuse Monitoring **with prior approval** (sales). Several endpoints are not ZDR-eligible. | **No** by default (since 1 Mar 2023) | SOC 2 Type 2; BAA for API on request; DPA available. ISO 27001 not mentioned on the page read. | https://developers.openai.com/api/docs/guides/your-data ; https://openai.com/enterprise-privacy/ | 2026-12-10 |
| Anthropic | Inputs/outputs deleted **within 30 days**. Flagged content kept longer (up to 2 years per help article **[search summary]**). | ZDR by agreement via sales. **Fable/Mythos 5.x models require 30-day retention and are excluded from ZDR.** | **No** without express permission | SOC 2 Type I & II, ISO 27001:2022, ISO/IEC 42001:2023, HIPAA-ready (BAA) | https://platform.claude.com/docs/en/manage-claude/api-and-data-retention **[search summary]** ; https://support.claude.com/en/articles/10015870 **[search summary]** | 2026-12-10 |
| Gemini API (AI Studio) | Paid: logged "for a limited period" for abuse detection (period not stated). Grounding with Search/Maps stored 30 days. | not publicly listed | **Free: Yes (with human review). Paid: No.** | Paid services are processed under the Data Processing Addendum | https://aistudio.google.com/docs/terms | 2026-12-10 |
| Vertex AI | Caching deleted within 24h. Some partner models (Claude/OpenAI flagships) log prompts for up to 30 days. Grounding with Google Search keeps logs 3 days. | Yes, self-serve steps (disable caching/logging, `store=false`, avoid Search grounding). Partner models need separate ZDR enrollment. | **No** without permission | Certifications not on this page (see Google Cloud compliance; not fetched) | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/data-governance | 2026-12-10 |
| Azure OpenAI / Foundry | Abuse-monitoring store (human review on flagged data), stored in the resource's geography. Exact period not stated on the page read. | Modified Abuse Monitoring by application. **Not available for models released on or after 1 Nov 2026** (from a date to be announced). | **No** | Azure compliance offerings; Microsoft DPA. EEA reviewers located in the EEA. | https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/openai/data-privacy (changelog 17 Nov 2026) | 2026-12-10 |
| Amazon Bedrock | Zero operator access model. Exceptions: OpenAI models (non-OSS) keep classifier-flagged traffic up to 30 days; **Claude Fable 5.x keeps all traffic up to 30 days**. | Full ZDR for OpenAI models via the AWS account team | **No**; providers have no access | AWS compliance programs via "Services in Scope" and AWS Artifact; GDPR Center | https://docs.aws.amazon.com/bedrock/latest/userguide/abuse-detection.html ; https://docs.aws.amazon.com/bedrock/latest/userguide/compliance-validation.html | 2026-12-10 |
| Groq | **No retention of inference data by default.** Logs kept up to 30 days only for reliability or abuse investigation. Batch files up to 30 days. | Self-serve ZDR toggle (disables batch and fine-tuning) | not stated | SOC 2 Type II (groq.com). GDPR/HIPAA per third party; BAA likely needs a separate agreement. | https://console.groq.com/docs/your-data ; https://groq.com/pricing | 2026-12-10 |
| Mistral | Default period not stated on the ZDR page | ZDR on request (pay-as-you-go, stateless endpoints only). Excludes Agents, Batch, Files, etc. | Opt-out available (Experiment). Scale opted out by default. | Help center says SOC 2 Type II and ISO 27001/27701 (another older article says audits in progress) | https://docs.mistral.ai/admin/monitor-comply/zero-data-retention ; https://help.mistral.ai/en/articles/323772-do-you-have-soc2-or-iso27001-certification **[search summary]** | 2026-12-10 |
| Cohere | Logged prompts/generations deleted after **30 days** | ZDR for enterprise customers with additional commitments | Opt-out toggle under Data Controls. Paying customers are covered by Enterprise Data Commitments. | Trust Center lists SOC 2 Type II, ISO 27001, ISO 42001, HIPAA (BAA after review) | https://cohere.com/data-usage-policy ; https://trustcenter.cohere.com/ **[search summary]** | 2026-12-10 |
| DeepSeek | Kept **as long as the account exists** (privacy policy) | None found | **Yes** (may use inputs; opt-out by email) | None found. **Data stored in the PRC.** | https://cdn.deepseek.com/policies/en-US/deepseek-privacy-policy.html (updated 10 Feb 2026) | 2026-12-10 |
| xAI | **30 days** for abuse auditing | Team-wide ZDR (disables Responses-stateful, Files, Collections, Batch) | **No** without explicit permission | SOC 2 Type 2; BAA via questionnaire; GDPR not addressed on the page | https://docs.grok.com/docs/resources/faq-api/security | 2026-12-10 |
| Together AI | **ZDR on by default** for new orgs (prompt storage off). Metadata retained. | Default | **No** (opt-in) | SOC 2 Type 2 (Jul 2025 blog); HIPAA claim on blog | https://docs.together.ai/docs/zero-data-retention ; https://www.together.ai/blog/soc-2-compliance **[search summary]** | 2026-12-10 |
| Fireworks AI | Open models: no logging/storage without opt-in. Exceptions: Batch, Responses API with `store=true` (default). | Default for inference | **No** without opt-in | SOC 2 Type II, HIPAA (BAA). ISO 27001/27701/42001 and GDPR claimed on the enterprise page (older docs say ISO in progress). | https://docs.fireworks.ai/guides/security_compliance/data_security **[search summary]** | 2026-12-10 |
| Voyage AI | not publicly listed | not publicly listed | MongoDB **may** use data to improve models. Org-level setting; default unverified. | unverified | https://www.mongodb.com/docs/voyageai/management/model-training-data/ | 2026-12-10 |
| Jina AI | not publicly listed | not publicly listed | not publicly listed (a third party says no) | unverified | https://jina.ai/api-dashboard/pricing/ | 2026-12-10 |

---

### 7. Regional availability / data residency (EU and India focus)

| Provider | EU | India | Notes | Source | Read |
|---|---|---|---|---|---|
| OpenAI | `eu.api.openai.com`: regional storage + processing (EEA + CH) for GPT-6.x models | `in.api.openai.com`: storage + processing, **but processing only for `gpt-6-luna`**, Standard pay-as-you-go only, no hosted tools | Eligible orgs only (contact sales). Set per project at creation; cannot be changed. +10% price. Also AU, JP, UAE, CA, SG, KR, UK. | https://developers.openai.com/api/docs/guides/data-residency | 2026-12-10 |
| Anthropic (1P API) | **No EU option**: `inference_geo` is `global` or `us` only; workspace geo is `us` only | **No** | US-only costs 1.1x. For EU/India residency, use Bedrock or Vertex (partner pricing). | https://platform.claude.com/docs/en/manage-claude/data-residency | 2026-12-10 |
| Gemini API (AI Studio) | No region selection documented. The EEA/UK/CH must use Paid Services for end-user apps. | not publicly listed | - | https://aistudio.google.com/docs/terms | 2026-12-10 |
| Vertex AI | europe-west1/3/9 etc. plus **`eu` multi-region endpoint** (keeps ML processing in the EU) | **asia-south1 (Mumbai) listed**; asia-south2 (Delhi) not listed | Regional endpoints alone "don't guarantee data residency or in-region ML processing". Only multi-region endpoints target jurisdictional ML processing. | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations | 2026-12-10 |
| Azure OpenAI / Foundry | **DataZone EU** (processing within EU member states). Standard regional deployments stay in the geography. | Foundry is available in Central India / South India. **Per-model availability unverified.** | Global deployments may process anywhere. Data at rest stays in the customer geography. | https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/openai/data-privacy ; https://learn.microsoft.com/azure/foundry/reference/region-support **[search summary]** | 2026-12-10 |
| Amazon Bedrock | EU regions exist (specific model list not verified in this pass) | **Mumbai (ap-south-1) pricing is shown** (e.g. DeepSeek v3.2) | Regional vs global cross-region inference profiles. Regional costs +10% for Claude 4.5+. | https://aws.amazon.com/bedrock/pricing/ ; https://platform.claude.com/docs/en/about-claude/pricing | 2026-12-10 |
| Groq | not publicly listed | not publicly listed | 13 data centers (locations not listed) | https://groq.com/pricing | 2026-12-10 |
| Mistral | **Yes**: Regional Endpoints, Europe or US (Aug 2026) | No | Limited sub-processor transfers may occur | https://mistral.ai/news/regional-inference-open-models-new-compute/ | 2026-12-10 |
| Cohere | Private deployment / cloud marketplaces (no Cohere-hosted EU region verified) | unverified | - | https://cohere.com/pricing | 2026-12-10 |
| DeepSeek | No | No | Data stored in the PRC | https://cdn.deepseek.com/policies/en-US/deepseek-privacy-policy.html | 2026-12-10 |
| xAI | No EU endpoint documented | No | Only a US endpoint (`us.api.x.ai`, grok-4.7/4.6, +10%). The default endpoint has no region guarantee. | https://docs.grok.com/docs/resources/faq-api/security | 2026-12-10 |
| Together / Fireworks / Voyage / Jina | not publicly listed (Fireworks Sovereign can run in your own cloud; Jina via cloud marketplaces) | not publicly listed | - | https://fireworks.ai/pricing ; https://jina.ai/api-dashboard/pricing/ | 2026-12-10 |

---

### 8. Notable production limitations

| Provider | Limitation | Source | Read |
|---|---|---|---|
| OpenAI | Monthly usage caps per tier ($500 at Build). India residency limited to one model. ZDR needs approval. Flex being wound down. | https://developers.openai.com/api/docs/guides/rate-limits ; https://developers.openai.com/api/docs/guides/data-residency | 2026-12-10 |
| Anthropic | Monthly spend caps (Start $500, Build $1,000). Hitting the cap pauses the API until the 1st of next month (HTTP 429, no retry-after). Ramp limits on traffic spikes. No free tier. No EU/India first-party residency. Fable/Mythos need 30-day retention. | https://platform.claude.com/docs/en/api/rate-limits ; https://platform.claude.com/docs/en/manage-claude/data-residency | 2026-12-10 |
| Gemini API | No SLA. Free-tier data used for training with human review. Free tier not allowed for EEA/UK/CH end-user apps. Users must be 18+. Gemini 3.8 Flash price doubles on 1 Jan 2027. | https://aistudio.google.com/docs/terms ; https://aistudio.google.com/docs/pricing | 2026-12-10 |
| Vertex AI | SLA is 99.5% (lower than Azure/Bedrock 99.9%). The global endpoint has no residency control. | https://cloud.google.com/vertex-ai/generative-ai/sla **[search summary]** | 2026-12-10 |
| Azure | Low Tier 1 TPM for the newest models (250K TPM for gpt-6.2-sol). Tier 0 cannot request increases. Modified Abuse Monitoring ends for models released on or after 1 Nov 2026. | https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits ; https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/openai/data-privacy | 2026-12-10 |
| Bedrock | New accounts may get reduced or zero quotas. Some models force 30-day retention. The new AWS sign-up experience is "not designed for regulated workloads". | https://docs.aws.amazon.com/bedrock/latest/userguide/abuse-detection.html ; https://docs.aws.amazon.com/bedrock/latest/userguide/compliance-validation.html | 2026-12-10 |
| Groq | Very low base limits (8K TPM shown). Official free vs Developer numbers are ambiguous. No SLA. | https://console.groq.com/docs/rate-limits | 2026-12-10 |
| Mistral | No free API usage. Rate limits only visible in the console. ZDR needs approval and excludes batch/agents. | https://docs.mistral.ai/deployment/laplateforme/tier/ ; https://docs.mistral.ai/admin/monitor-comply/zero-data-retention | 2026-12-10 |
| Cohere | Trial keys are not for production (1,000 calls/month). Newer models need sales even on production keys. | https://docs.cohere.com/docs/rate-limits | 2026-12-10 |
| DeepSeek | Data stored in the PRC; inputs may be used for training; no ZDR; no SLA; peak-hour pricing 2x. | https://cdn.deepseek.com/policies/en-US/deepseek-privacy-policy.html ; https://api-docs.deepseek.com/quick_start/pricing | 2026-12-10 |
| xAI | ZDR disables Batch/Files/stateful features. Region guarantee only in the US (+10%). | https://docs.grok.com/docs/resources/faq-api/security | 2026-12-10 |
| Together AI | Serverless is best-effort; custom per-model throttles under high demand. | https://docs.together.ai/docs/rate-limits | 2026-12-10 |
| Fireworks AI | Spend limit hard-pauses all services at 100%. SLA only on reserved throughput. | https://docs.fireworks.ai/guides/quotas_usage/rate-limits ; https://fireworks.ai/pricing | 2026-12-10 |
| Voyage AI | 3 RPM / 10K TPM until a payment method is added. Free tokens not valid for batch. Training-data default unclear. | https://docs.voyageai.com/docs/pricing ; https://www.mongodb.com/docs/voyageai/management/model-training-data/ | 2026-12-10 |
| Jina AI | Free key limited to 100 RPM / 100K TPM for embeddings. No public SLA, retention or compliance documentation found. | https://jina.ai/api-dashboard/rate-limit | 2026-12-10 |
