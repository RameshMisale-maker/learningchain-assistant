"""Builds production_cost_analysis.md and model_comparison.xlsx from the price data below.

Every price was read on the provider's official page on 2026-12-10 (URLs in SOURCES); rerun this script after
updating a price. Ratings are the engineering assessment described in performance_scorecard.md - they are NOT
benchmark results.  Usage:  python production_model_assessment/build_assessment.py
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
PRICING_DATE = "2026-12-10"
USD_INR = 92.4109          # RBI / FBIL reference rate for 09-Dec-2026 (via msei.in archive) - check fbil.org.in
SCENARIOS = [("Small", 10_000), ("Medium", 50_000), ("Large", 100_000), ("Enterprise", 500_000),
             ("High Volume", 1_000_000)]
# Workload A = the brief's assumption. Workload B = measured in this chatbot (traces, 10 Dec 2026): a grounded
# answer prompt averages ~3,850 input tokens (system prompt ~2,500 + sources + history); output ~300 incl. reasoning.
WORKLOADS = {"A (brief: 2,000 in / 500 out)": (2000, 500, 0),
             "B (measured: 3,850 in / 300 out)": (3850, 300, 0),
             "B + prompt caching (2,500 of 3,850 cached)": (3850, 300, 2500)}
QUERY_EMBED_TOKENS = 100   # up to 4 search phrasings x ~25 tokens (MULTI_QUERY_RETRIEVAL)
CORPUS_TOKENS = 125_102    # measured: 810 chunks + approved Q&A, bge tokenizer (10 Dec 2026)
LARGE_CORPUS_TOKENS = 50_000_000   # planning case: a large PDF collection (~50M tokens)

S = {  # source URLs
    "OA": "https://developers.openai.com/api/docs/pricing",
    "AN": "https://platform.claude.com/docs/en/about-claude/pricing",
    "GG": "https://aistudio.google.com/docs/pricing",
    "XAI": "https://docs.grok.com/docs/models",
    "DS": "https://api-docs.deepseek.com/quick_start/pricing",
    "MI": "https://docs.mistral.ai/inference/pricing",
    "QW": "https://www.alibabacloud.com/help/en/model-studio/model-pricing",
    "AZ": "https://prices.azure.com (Azure retail prices API, eastus2 Global)",
    "GQ120": "https://console.groq.com/docs/model/openai/gpt-oss-120b",
    "GQ20": "https://console.groq.com/docs/model/openai/gpt-oss-20b",
    "CB": "https://inference-docs.cerebras.ai/models/openai-oss",
    "TG": "https://www.together.ai/pricing",
    "VOY": "https://docs.voyageai.com/docs/pricing",
    "OAE": "https://developers.openai.com/api/docs/guides/embeddings",
    "GGE": "https://aistudio.google.com/docs/embeddings",
    "MIE": "https://docs.mistral.ai/inference/embeddings/text-embeddings",
    "AWSE": "https://aws.amazon.com/blogs/machine-learning/get-started-with-amazon-titan-text-embeddings-v2-a-new-state-of-the-art-embeddings-model-on-amazon-bedrock/",
    "HF": "https://huggingface.co/",
}

# provider, model id, category, status, context, input, cached input, output, batch note, deployment,
#   reasoning, rag, factual, halluc_resist, overall (engineering assessment /10), source
LLMS = [
    ("OpenAI", "gpt-6.2-astra", "large / reasoning", "GA flagship", "1.05M", 8.00, 0.40, 40.00, "50% off", "API, Azure", 10, 9, 9, 9, 7.5, S["OA"]),
    ("OpenAI", "gpt-6.2-sol", "medium-large / reasoning", "GA flagship", "1.05M", 2.00, 0.10, 10.00, "50% off", "API, Azure", 9, 9, 9, 8, 8.5, S["OA"]),
    ("OpenAI", "gpt-6.1-terra", "medium / reasoning", "GA flagship", "1.05M", 1.00, 0.05, 5.00, "50% off", "API, Azure", 8, 8.5, 8.5, 8, 8.5, S["OA"]),
    ("OpenAI", "gpt-6-luna", "small", "GA flagship", "1.05M", 0.10, 0.01, 0.50, "50% off", "API, Azure, India residency", 6.5, 7.5, 7, 7, 8.5, S["OA"]),
    ("OpenAI", "gpt-5.4-mini", "small", "GA (previous gen)", "400K", 0.75, 0.075, 4.50, "50% off", "API, Azure", 6.5, 7, 7, 7, 6.0, S["OA"]),
    ("Anthropic", "claude-fable-5-2", "large / reasoning", "Active (>= 2027-11-09)", "1M", 8.00, 0.20, 40.00, "50% off", "API, Bedrock, Vertex, Foundry", 10, 9, 9, 9, 7.5, S["AN"]),
    ("Anthropic", "claude-opus-5-5", "large / reasoning", "Active (>= 2027-09-22)", "1M", 4.00, 0.20, 20.00, "50% off", "API, Bedrock, Vertex, Foundry", 9.5, 9, 9, 9, 8.0, S["AN"]),
    ("Anthropic", "claude-sonnet-5-5", "medium", "Active (>= 2027-09-28)", "1M", 2.00, 0.10, 10.00, "50% off", "API, Bedrock, Vertex, Foundry", 9, 9, 8.5, 8.5, 8.5, S["AN"]),
    ("Anthropic", "claude-haiku-5-5", "small", "Active (>= 2027-10-07)", "1M", 0.10, 0.01, 0.50, "50% off (<=100K prompt)", "API, Bedrock, Vertex, Foundry", 7, 8, 7.5, 7.5, 8.5, S["AN"]),
    ("Google", "gemini-4-carbon", "large / reasoning", "Stable (2026-11-10)", "1.05M", 4.00, 0.20, 20.00, "50% off", "Gemini API, Vertex", 9.5, 8.5, 8.5, 8, 7.5, S["GG"]),
    ("Google", "gemini-4-neon", "large", "Stable (2026-11-18)", "1.05M", 3.00, 0.15, 15.00, "50% off", "Gemini API, Vertex", 9, 8.5, 8.5, 8, 7.5, S["GG"]),
    ("Google", "gemini-4-hydrogen", "medium", "Stable (2026-11-12)", "1.05M", 1.50, 0.075, 7.50, "50% off", "Gemini API (free tier), Vertex", 8, 8, 8, 7.5, 8.0, S["GG"]),
    ("Google", "gemini-3.8-flash", "medium", "Stable; price doubles 2027-01-01", "1.05M", 1.50, 0.15, 7.50, "50% off", "Gemini API (free tier), Vertex", 7.5, 7.5, 7.5, 7, 6.5, S["GG"]),
    ("Google", "gemini-3.5-flash-lite", "small", "Stable", "1.05M", 0.30, 0.03, 2.50, "50% off", "Gemini API (free tier), Vertex", 6, 7, 6.5, 6.5, 7.0, S["GG"]),
    ("xAI", "grok-4.7", "large / reasoning", "GA", "500K", 2.00, 0.50, 6.00, "20% off", "API, Azure", 8.5, 8, 7.5, 7, 7.0, S["XAI"]),
    ("xAI", "grok-4.3", "medium / reasoning", "GA", "1M", 1.25, 0.20, 2.50, "20% off", "API, Azure", 7.5, 7.5, 7, 7, 7.0, S["XAI"]),
    ("DeepSeek", "deepseek-flash (V4.1-Flash-1017)", "medium-large, open (MIT)", "GA", "1M", 0.30, 0.006, 1.20, "off-peak 50%", "API (data in PRC), open weights, Together, Fireworks", 8, 7.5, 7.5, 7, 6.0, S["DS"]),
    ("DeepSeek", "deepseek-v4-pro", "large reasoning, open (MIT)", "GA", "1M", 1.32, 0.044, 3.96, "off-peak 50%", "API (data in PRC), open weights, Azure", 9, 8, 8, 7.5, 6.5, S["DS"]),
    ("Mistral", "mistral-large-4-0", "large, open weights", "GA (v26.10)", "1M", 0.70, 0.07, 2.10, "50% off", "API (EU endpoint), Azure, self-host", 8, 8, 7.5, 7.5, 7.5, S["MI"]),
    ("Mistral", "mistral-small-4-0", "medium, Apache-2.0", "GA (v26.03)", "256K", 0.15, None, 0.60, "50% off", "API, self-host, NIM", 6.5, 7, 6.5, 6.5, 7.5, S["MI"]),
    ("Alibaba", "qwen4-max", "large reasoning", "GA", "1M", 1.50, 0.15, 4.50, "50% (Beijing only)", "Model Studio Intl, Together, Fireworks", 8.5, 8, 7.5, 7, 7.0, S["QW"]),
    ("Alibaba", "qwen3.8-flash", "small", "GA", "1M", 0.15, 0.015, 0.47, "n/p", "Model Studio Intl, Together", 6, 6.5, 6.5, 6, 6.5, S["QW"]),
    ("Cohere", "command-a-plus-05-2026", "large MoE, open (Apache-2.0)", "GA", "128K", 0.80, None, 3.20, "n/p", "Azure (Cohere price not listed), self-host", 7.5, 8, 7.5, 7.5, 7.0, S["AZ"]),
    ("Groq (OpenAI open weights)", "openai/gpt-oss-120b", "large reasoning, Apache-2.0", "Production (CURRENT)", "131K", 0.33, 0.17, 0.71, "50% off (Developer)", "Groq, Cerebras, Azure, Bedrock, self-host", 7.5, 7.5, 7.5, 7.5, 7.5, S["GQ120"]),
    ("Groq (OpenAI open weights)", "openai/gpt-oss-20b", "small reasoning, Apache-2.0", "Production (CURRENT fallback)", "131K", 0.17, 0.09, 0.36, "50% off (Developer)", "Groq, Bedrock, self-host (16 GB GPU)", 6, 6.5, 6.5, 6.5, 6.5, S["GQ20"]),
    ("Cerebras (OpenAI open weights)", "gpt-oss-120b", "large reasoning, Apache-2.0", "GA", "131K (paid)", 0.35, None, 0.75, "n/p", "Cerebras", 7.5, 7.5, 7.5, 7.5, 7.5, S["CB"]),
    ("Meta (via Together)", "Muse Spark Open 816B-A42B", "large reasoning, open (Muse licence)", "GA (2026-10-15)", "1M", 1.25, 0.15, 4.25, "Spot 50% (Fireworks)", "Together, Fireworks, self-host (multi-GPU)", 8.5, 8, 7.5, 7.5, 7.0, S["TG"]),
    ("Microsoft (Azure)", "Phi-4", "small, open (MIT)", "GA", "n/p", 0.125, None, 0.50, "n/p", "Azure, self-host", 5.5, 6, 6, 6, 6.0, S["AZ"]),
]

# provider, model, dims, max tokens, $/1M, batch, multilingual, open/licence, mteb (as published + version),
#   semantic, retrieval, domain, overall (assessment /10), deployment, source
EMBEDS = [
    ("OpenAI", "text-embedding-3-small", "1536 (configurable)", 8192, 0.02, "not listed", "Yes (no list)", "Closed", "62.3 'MTEB' (OpenAI, version not stated)", 7, 7, 7, 7.5, "API, Azure", S["OAE"]),
    ("OpenAI", "text-embedding-3-large", "3072 (configurable)", 8192, 0.13, "not listed", "Yes (no list)", "Closed", "64.6 'MTEB' (OpenAI, version not stated)", 8, 8, 7.5, 7.5, "API, Azure", S["OAE"]),
    ("Google", "gemini-embedding-2", "3072 (128-3072)", 8192, 0.20, "$0.10", "100+", "Closed", "69.9 MMTEB multilingual mean (Google)", 9, 9, 8.5, 8.5, "Gemini API (paid tier for privacy), Vertex", S["GGE"]),
    ("Google", "gemini-embedding-001", "3072 (128-3072)", 2048, 0.15, "$0.075", "Multilingual", "Closed", "68.4 MMTEB multilingual mean (Google)", 8.5, 8.5, 8, 7.5, "Gemini API, Vertex (retires 2028-05-14)", S["GGE"]),
    ("Voyage AI", "voyage-4-large", "1024 (256-2048)", 32000, 0.12, "33% off", "Multilingual", "Closed", "not published", 8.5, 8.5, 8.5, 8.0, "API, MongoDB Atlas", S["VOY"]),
    ("Voyage AI", "voyage-4", "1024 (256-2048)", 32000, 0.06, "33% off", "Multilingual", "Closed", "not published", 8, 8, 8, 8.0, "API", S["VOY"]),
    ("Voyage AI", "voyage-4-lite", "1024 (256-2048)", 32000, 0.02, "33% off", "not stated", "Closed", "not published", 7, 7, 7, 7.5, "API", S["VOY"]),
    ("Mistral", "mistral-embed", "1024", 8000, 0.10, "~$0.05 (50% rule)", "not stated", "Closed", "not published", 7, 7, 6.5, 6.5, "API (EU endpoint)", S["MIE"]),
    ("Amazon", "amazon.titan-embed-text-v2:0", "1024 (512/256)", 8192, 0.02, "n/p", "100+ (preview)", "Closed", "not published", 7, 7, 6.5, 6.5, "Bedrock (price from AWS blog - verify)", S["AWSE"]),
    ("Cohere", "embed-v5.0-pro / -fast", "2048 (Matryoshka)", 128000, None, "n/p", "100+", "Closed", "not published", 8, 8, 8, 7.0, "API, Foundry, SageMaker (price not publicly listed)", "https://docs.cohere.com/docs/cohere-embed"),
    ("BAAI", "bge-small-en-v1.5 (CURRENT)", "384", 512, 0.0, "local", "English", "Open (MIT)", "62.17 MTEB v1 English avg; 51.68 retrieval", 6.5, 6.5, 6.5, 7.0, "Local CPU", S["HF"] + "BAAI/bge-small-en-v1.5"),
    ("BAAI", "bge-m3", "1024 (dense+sparse+multi-vector)", 8192, 0.0, "local", "100+", "Open (MIT)", "no aggregate on card", 7.5, 7.5, 7.5, 7.5, "Local (GPU recommended)", S["HF"] + "BAAI/bge-m3"),
    ("Alibaba", "Qwen3-Embedding-0.6B", "1024 (MRL)", 32000, 0.0, "local", "100+", "Open (Apache-2.0)", "64.33 MMTEB; 70.70 MTEB Eng v2", 7.5, 7.5, 7.5, 8.0, "Local (CPU possible, GPU better)", S["HF"] + "Qwen/Qwen3-Embedding-8B"),
    ("Alibaba", "Qwen3-Embedding-8B", "4096 (MRL)", 32000, 0.0, "local", "100+", "Open (Apache-2.0)", "70.58 MMTEB; 75.22 MTEB Eng v2", 9, 9, 8.5, 8.0, "Local GPU (8B)", S["HF"] + "Qwen/Qwen3-Embedding-8B"),
    ("Google", "embeddinggemma-2", "768 (512/256/128)", 8192, 0.0, "local", "100+", "Open (Apache-2.0)", "61.36 MMTEB v2; 68.46 MTEB Eng v2", 7, 7, 7, 7.5, "Local CPU/GPU", "https://gemma.ai/models/embeddinggemma/model-card-v2/"),
    ("Nomic", "nomic-embed-text-v1.5", "768 (MRL)", 8192, 0.0, "local", "English", "Open (Apache-2.0)", "62.28 'MTEB' (56-task English era)", 6.5, 6.5, 6.5, 6.5, "Local", S["HF"] + "nomic-ai/nomic-embed-text-v1.5"),
]

RERANK = [  # name, price per request (USD) at ~80 candidates x 250 tokens, basis, source
    ("cross-encoder/ms-marco-MiniLM-L-6-v2 (CURRENT, local)", 0.0, "local CPU, $0", S["HF"] + "cross-encoder/ms-marco-MiniLM-L6-v2"),
    ("BAAI/bge-reranker-v2-m3 (local)", 0.0, "local GPU recommended, $0", S["HF"] + "BAAI/bge-reranker-v2-m3"),
    ("Voyage rerank-3", 20_000 * 0.05 / 1e6, "$0.05 per 1M tokens x 20k tokens", "https://docs.voyageai.com/docs/reranker"),
    ("Voyage rerank-3-lite", 20_000 * 0.02 / 1e6, "$0.02 per 1M tokens x 20k tokens", "https://docs.voyageai.com/docs/reranker"),
    ("Cohere rerank-v3.5 (AWS Bedrock)", 2.00 / 1000, "$2.00 per 1,000 queries", "https://aws.amazon.com/bedrock/pricing/"),
]

VECTOR_DB = [  # name, monthly USD for this corpus size, basis, source
    ("Chroma self-hosted (CURRENT)", 0.0, "open source on the app server; compute in infrastructure", "https://www.trychroma.com/pricing"),
    ("Qdrant Cloud free tier", 0.0, "1 node, 0.5 vCPU, 1 GB RAM, 4 GB disk", "https://qdrant.tech/pricing/"),
    ("Pinecone Builder", 20.0, "$20 / month flat", "https://www.pinecone.io/pricing/"),
    ("Pinecone Standard", 50.0, "$50 / month minimum", "https://www.pinecone.io/pricing/"),
    ("Weaviate Cloud Flex", 45.0, "from $45 / month", "https://weaviate.io/pricing"),
    ("Supabase Pro (pgvector)", 25.0, "from $25 / month", "https://supabase.com/pricing"),
]


def llm_cost(inp, cached, out, tin, tout, tcached):
    """USD per request. Cached tokens are billed at the cached price when the model has one."""
    c = cached if (cached is not None and tcached) else inp
    return ((tin - tcached) * inp + tcached * c + tout * out) / 1e6


def fmt_usd(x):
    return f"${x:,.2f}" if x >= 1 else f"${x:,.4f}"


def fmt_inr(x):
    return f"₹{x * USD_INR:,.0f}"


def cost_markdown() -> str:
    L = []
    for wname, (tin, tout, tc) in WORKLOADS.items():
        L += [f"### Workload {wname}", "",
              "| Provider | Model | Input $/1M | Output $/1M | Cost / request | " +
              " | ".join(f"{n} ({r:,}/mo)" for n, r in SCENARIOS) + " |",
              "|---|---|---|---|---|" + "---|" * len(SCENARIOS)]
        for row in sorted(LLMS, key=lambda r: llm_cost(r[5], r[6], r[7], tin, tout, tc)):
            per = llm_cost(row[5], row[6], row[7], tin, tout, tc)
            cells = " | ".join(f"{fmt_usd(per * r)}<br>{fmt_inr(per * r)}" for _, r in SCENARIOS)
            L.append(f"| {row[0]} | `{row[1]}` | {row[5]:.3g} | {row[7]:.3g} | {fmt_usd(per)} | {cells} |")
        L.append("")
    return "\n".join(L)


def input_output_split_markdown() -> str:
    tin, tout, _ = WORKLOADS["A (brief: 2,000 in / 500 out)"]
    L = ["| Model | Input cost / month | Output cost / month | Total / month | Cost / request |", "|---|---|---|---|---|"]
    for row in LLMS:
        for name, r in SCENARIOS:
            if name != "Large":
                continue
            ic, oc = tin * row[5] / 1e6 * r, tout * row[7] / 1e6 * r
            L.append(f"| `{row[1]}` | {fmt_usd(ic)} ({fmt_inr(ic)}) | {fmt_usd(oc)} ({fmt_inr(oc)}) | "
                     f"{fmt_usd(ic + oc)} ({fmt_inr(ic + oc)}) | {fmt_usd((ic + oc) / r)} |")
    return "\n".join(L)


def embed_markdown() -> str:
    L = ["| Provider | Model | $/1M tokens | Ingest current corpus (125k tok) | Ingest 50M-token corpus | " +
         " | ".join(f"Query embeddings {n}" for n, _ in SCENARIOS) + " |", "|---|---|---|---|---|" + "---|" * len(SCENARIOS)]
    for e in EMBEDS:
        p = e[4]
        if p is None:
            L.append(f"| {e[0]} | `{e[1]}` | not publicly listed | - | - | " + " | ".join("-" for _ in SCENARIOS) + " |")
            continue
        q = " | ".join(fmt_usd(r * QUERY_EMBED_TOKENS * p / 1e6) for _, r in SCENARIOS)
        L.append(f"| {e[0]} | `{e[1]}` | {p:g} | {fmt_usd(CORPUS_TOKENS * p / 1e6)} | {fmt_usd(LARGE_CORPUS_TOKENS * p / 1e6)} | {q} |")
    return "\n".join(L)


def build_xlsx(path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    head = PatternFill("solid", fgColor="0A3D6B")
    hfont = Font(color="FFFFFF", bold=True)
    inp = PatternFill("solid", fgColor="FFF2CC")

    def sheet(title, headers, rows, widths=None):
        ws = wb.create_sheet(title)
        ws.append(headers)
        for c in ws[1]:
            c.fill, c.font = head, hfont
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for r in rows:
            ws.append(list(r))
        ws.freeze_panes = "A2"
        for i, w in enumerate(widths or [18] * len(headers), 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        return ws

    wb.remove(wb.active)
    # ---- README sheet
    ws = wb.create_sheet("About")
    for line in [
        "Production LLM & Embedding Model Assessment - Sapphirus / LearningChain RAG chatbot",
        f"Prices read on official provider pages on {PRICING_DATE}; USD-INR {USD_INR} (RBI/FBIL reference, 09-Dec-2026).",
        "Ratings (/10) are an ENGINEERING ASSESSMENT (see performance_scorecard.md), not benchmark results.",
        "Monthly Cost Calculator: edit the yellow cells (requests, tokens, cache share, exchange rate).",
        "'n/p' = not published; 'not publicly listed' = contact provider. Re-verify prices before contracting.",
    ]:
        ws.append([line])
    ws.column_dimensions["A"].width = 120

    sheet("LLMs", ["Provider", "Model id", "Category", "Status", "Context", "Input $/1M", "Cached input $/1M",
                   "Output $/1M", "Batch", "Deployment", "Reasoning /10*", "RAG /10*", "Factual /10*",
                   "Hallucination resistance /10*", "Overall /10*", "Source"],
          [r[:16] for r in LLMS], [16, 30, 26, 24, 10, 11, 12, 11, 18, 34, 10, 9, 10, 12, 10, 60])
    sheet("Embeddings", ["Provider", "Model", "Dimensions", "Max input tokens", "$/1M tokens", "Batch", "Multilingual",
                         "Licence", "MTEB (as published, version)", "Semantic search /10*", "Retrieval /10*",
                         "Domain adaptability /10*", "Overall /10*", "Deployment", "Source"],
          [tuple("not publicly listed" if (i == 4 and v is None) else v for i, v in enumerate(e)) for e in EMBEDS],
          [12, 34, 22, 12, 11, 14, 14, 16, 40, 12, 11, 12, 10, 36, 60])
    sheet("API Providers", ["Provider", "Free tier", "Trains on API data", "Public SLA", "EU residency", "India residency",
                            "Zero data retention", "Notes", "Source"], [
        ("OpenAI", "Free usage tier ($100/mo, no RPM published)", "No (default)", "99.9% Scale Tier only", "Yes (eu.api)", "gpt-6-luna only (in.api)", "With approval", "+10% for residency endpoints", "https://developers.openai.com/api/docs/guides/data-residency"),
        ("Anthropic", "None ($5 minimum credit)", "No", "No public SLA (Priority Tier 99.5% closed to new buyers)", "No (1P API); use Bedrock/Vertex", "No (1P API)", "By agreement; not for Fable/Mythos", "Monthly spend caps per tier", "https://platform.claude.com/docs/en/api/rate-limits"),
        ("Google Gemini API", "Yes (Flash, Flash-Lite, Hydrogen)", "Free tier: YES (human review). Paid: no", "None", "Not documented", "Not documented", "n/p", "Free tier not allowed for EEA/UK end-user apps", "https://aistudio.google.com/docs/terms"),
        ("Google Vertex AI", "No model free tier", "No", "99.5%", "Yes (eu multi-region)", "asia-south1 Mumbai", "Self-serve steps", "Regional +10%", "https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations"),
        ("Azure AI Foundry", "Tier 0 quota", "No", "99.9%", "Data Zone EU", "Central/South India (per-model unverified)", "Modified abuse monitoring (ends for models after 2026-11-01)", "PTU provisioned capacity", "https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits"),
        ("Amazon Bedrock", "No Bedrock-specific allowance listed", "No", "99.9% per region", "EU regions", "Mumbai pricing listed", "Zero operator access (exceptions)", "Provisioned throughput", "https://aws.amazon.com/bedrock/sla/"),
        ("Groq (CURRENT)", "Yes: gpt-oss 30 RPM / 1K RPD / 8K TPM / 200K TPD", "Not stated (no retention by default)", "No public SLA", "n/p", "n/p", "Self-serve toggle", "Developer: 1K RPM / 250K TPM", "https://console.groq.com/docs/rate-limits"),
        ("Mistral", "No free API usage", "Opt-out (Experiment); off for Scale", "No public %", "Yes (EU endpoint)", "No", "On request", "Rate limits only in console", "https://docs.mistral.ai/deployment/laplateforme/tier/"),
        ("Cohere", "Trial key (not for production, 1K calls/mo)", "Opt-out toggle", "No public SLA", "Private deployment", "unverified", "Enterprise", "", "https://docs.cohere.com/docs/rate-limits"),
        ("DeepSeek", "No", "YES (opt-out by email)", "No public SLA", "No", "No", "None", "Data stored in PRC", "https://cdn.deepseek.com/policies/en-US/deepseek-privacy-policy.html"),
        ("xAI", "Tier 0, no free credits", "No", "No public SLA", "No", "No", "Team ZDR", "US endpoint +10%", "https://docs.grok.com/docs/resources/faq-api/security"),
        ("Voyage AI", "200M free tokens per model", "May be used (setting)", "No public SLA", "n/p", "n/p", "n/p", "3 RPM until payment method", "https://docs.voyageai.com/docs/pricing"),
    ], [18, 36, 26, 30, 20, 26, 26, 30, 60])

    # ---- calculator with formulas
    ws = wb.create_sheet("Monthly Cost Calculator")
    ws["A1"], ws["A2"], ws["A3"], ws["A4"], ws["A5"], ws["A6"] = ("Monthly requests", "Input tokens / request",
                                                                  "Output tokens / request", "Cached input tokens / request",
                                                                  "USD to INR", "Query-embedding tokens / request")
    for cell, val in (("B1", 100000), ("B2", 3850), ("B3", 300), ("B4", 0), ("B5", USD_INR), ("B6", QUERY_EMBED_TOKENS)):
        ws[cell] = val
        ws[cell].fill = inp
    ws["C1"] = "<- edit the yellow cells; B2-B3 default = measured workload B"
    hdr = ["Provider", "Model", "Input $/1M", "Cached $/1M", "Output $/1M", "Cost / request (USD)",
           "Monthly LLM (USD)", "Monthly LLM (INR)"]
    ws.append([])
    ws.append(hdr)
    start = ws.max_row
    for c in ws[start]:
        c.fill, c.font = head, hfont
    for r in LLMS:
        row = ws.max_row + 1
        ws.append([r[0], r[1], r[5], r[6] if r[6] is not None else r[5], r[7]])
        ws[f"F{row}"] = f"=(($B$2-$B$4)*C{row}+$B$4*D{row}+$B$3*E{row})/1000000"
        ws[f"G{row}"] = f"=F{row}*$B$1"
        ws[f"H{row}"] = f"=G{row}*$B$5"
        for col in "FGH":
            ws[f"{col}{row}"].number_format = "#,##0.0000" if col == "F" else "#,##0.00"
    ws.append([])
    ws.append(["Embeddings", "Model", "$/1M", "", "", "", "Monthly query embedding (USD)", "Monthly (INR)"])
    for c in ws[ws.max_row]:
        c.fill, c.font = head, hfont
    for e in EMBEDS:
        if e[4] is None:
            continue
        row = ws.max_row + 1
        ws.append([e[0], e[1], e[4]])
        ws[f"G{row}"] = f"=$B$1*$B$6*C{row}/1000000"
        ws[f"H{row}"] = f"=G{row}*$B$5"
    ws.append([])
    ws.append(["Reranker", "", "USD / request", "", "", "", "Monthly (USD)", "Monthly (INR)"])
    for c in ws[ws.max_row]:
        c.fill, c.font = head, hfont
    for name, per, basis, _src in RERANK:
        row = ws.max_row + 1
        ws.append([name, basis, per])
        ws[f"G{row}"] = f"=$B$1*C{row}"
        ws[f"H{row}"] = f"=G{row}*$B$5"
    ws.append([])
    ws.append(["Fixed monthly items (enter your own quotes)", "", "USD / month", "", "", "", "Monthly (USD)", "Monthly (INR)"])
    for c in ws[ws.max_row]:
        c.fill, c.font = head, hfont
    for name, usd, basis, _src in VECTOR_DB + [("App hosting / VM (your cloud quote)", 0.0, "not priced - enter quote", ""),
                                               ("Monitoring / logging (your quote)", 0.0, "not priced - enter quote", "")]:
        row = ws.max_row + 1
        ws.append([name, basis, usd])
        ws[f"C{row}"].fill = inp
        ws[f"G{row}"] = f"=C{row}"
        ws[f"H{row}"] = f"=G{row}*$B$5"
    for col, w in zip("ABCDEFGH", (34, 34, 12, 12, 12, 18, 20, 20)):
        ws.column_dimensions[col].width = w

    # ---- performance ratings
    sheet("Performance Ratings", ["Model", "Evidence type", "Published benchmark (vendor)", "Measured in this project",
                                  "Reasoning /10*", "RAG /10*", "Factual /10*", "Hallucination resistance /10*",
                                  "Overall /10*"], [
        (r[1], "Measured + assessment" if "gpt-oss" in r[1] else "Assessment (see scorecard)",
         PUBLISHED.get(r[1], "see llm_inventory.md"), MEASURED.get(r[1], "not measured"), r[10], r[11], r[12], r[13], r[14])
        for r in LLMS], [30, 24, 60, 60, 10, 9, 10, 12, 10])
    sheet("Recommended Combinations", ["Combination", "LLM", "Fallback", "Embedding", "Reranker", "Vector DB",
                                       "LLM cost @100k req/mo (workload B)", "Best for"], COMBOS,
          [26, 26, 26, 30, 30, 22, 22, 50])
    wb.save(path)


PUBLISHED = {
    "gpt-6.2-astra": "AA-3D Elo 1,318; most other figures chart-only (openai.com)",
    "gpt-6.1-terra": "Terminal-Bench 4.0 50.3% (max); internal factuality error 16.7% low / 4.3% max effort",
    "gpt-6-luna": "DeepSWE v1.1 66.6% (max)",
    "claude-opus-5-5": "Terminal-Bench 4.0 66.4%; HLE (tools) 67.7%; OSWorld 2.1 81.8%",
    "claude-sonnet-5-5": "Terminal-Bench 4.0 70.6%; HLE (tools) 64.5%; OSWorld 2.1 80.1%",
    "claude-haiku-5-5": "HLE 45.9% (no tools) / 57.4% (tools); OSWorld 2.1 72.4%",
    "claude-fable-5-2": "HLE (tools) 74.2%; OSWorld 2.1 89.3%",
    "gemini-4-carbon": "AA Index v5.0 59; OSWorld-2.1 81.5%",
    "gemini-4-neon": "AA Index v5.0.1 61; HLE-Diamond 71.3%",
    "gemini-4-hydrogen": "OSWorld-2.1 77.6%; HLE-Diamond 58.8%",
    "deepseek-v4-pro": "GPQA Diamond 90.1; SWE Verified 80.6; MMLU-Pro 87.5 (HF card)",
    "deepseek-flash (V4.1-Flash-1017)": "HLE 42.6; DeepSWE v1.1 77.0 (HF card)",
    "openai/gpt-oss-120b": "MMLU 90.0; SWE-bench Verified 62.4; GPQA Diamond 80.81 (HF card)",
    "openai/gpt-oss-20b": "MMLU 85.3; GPQA Diamond 58.59 (HF card)",
    "Muse Spark Open 816B-A42B": "GPQA Diamond 89.0; HLE (tools) 61.0 (HF card)",
}
MEASURED = {
    "openai/gpt-oss-120b": "Gold-evidence test (88 q, judge gpt-oss-20b): correctness 0.954, faithfulness 0.989, "
                           "citations 1.0; ~37 tok/s observed incl. reasoning on Groq free tier; p50 3.3 s per answer",
    "openai/gpt-oss-20b": "Used as live fallback; e2e median 15.4 s incl. free-tier rate-limit waits (not a speed figure)",
}
COMBOS = [
    ("A. Premium enterprise", "claude-opus-5-5 (Bedrock / Vertex for residency)", "gpt-6.2-sol", "gemini-embedding-2 or voyage-4-large",
     "Cohere rerank-v3.5 (Bedrock) or bge-reranker-v2-m3", "Pinecone Standard / pgvector", "~$2,140", "Regulated, high-stakes answers, 99.9% SLA"),
    ("B. Balanced production (RECOMMENDED)", "claude-sonnet-5-5", "openai/gpt-oss-120b (Groq Developer)", "bge-small-en-v1.5 now; Qwen3-Embedding-0.6B after benchmark",
     "ms-marco-MiniLM-L-6-v2 (current)", "Chroma (current) or Qdrant", "~$1,070", "This chatbot: grounded company / product Q&A"),
    ("C. Budget production", "claude-haiku-5-5 or gpt-6-luna", "openai/gpt-oss-20b", "bge-small-en-v1.5 (local, $0)",
     "ms-marco-MiniLM-L-6-v2 (local)", "Chroma self-hosted", "~$54", "Cost-sensitive, high-volume FAQ traffic"),
    ("D. High-volume / low latency", "gpt-oss-120b on Cerebras (~3,000 tok/s published) or Groq", "gemini-3.5-flash-lite", "text-embedding-3-small or voyage-4-lite",
     "Voyage rerank-3-lite", "Qdrant / Pinecone", "~$157", "Large public traffic, streaming UX"),
    ("E. Open-source / self-hosted", "gpt-oss-120b (1x 80 GB GPU) or Mistral Small 4 (Apache-2.0)", "gpt-oss-20b (16 GB GPU)", "Qwen3-Embedding-0.6B / bge-m3",
     "bge-reranker-v2-m3", "Chroma / Qdrant OSS", "GPU hosting only (quote)", "Data must stay on own infrastructure"),
]


def main():
    cost = HERE / "production_cost_analysis.md"
    text = cost.read_text(encoding="utf-8") if cost.exists() else ""
    marker = "<!-- GENERATED TABLES -->"
    generated = (f"{marker}\n\n## A. Monthly LLM cost by scenario (USD and INR)\n\n{cost_markdown()}\n"
                 f"## B. Input vs output split (Large scenario, 100,000 requests/month, workload A)\n\n"
                 f"{input_output_split_markdown()}\n\n## C. Embedding cost\n\n{embed_markdown()}\n")
    if marker in text:
        text = text[: text.index(marker)] + generated
    else:
        text = text + "\n" + generated
    cost.write_text(text, encoding="utf-8")
    build_xlsx(HERE / "model_comparison.xlsx")
    print("wrote", cost.name, "and model_comparison.xlsx")


if __name__ == "__main__":
    main()
