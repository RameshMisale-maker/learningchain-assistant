"""Central, environment-driven configuration for the Sapphirus AI Assistant.

Every tunable (LLM provider, embedding backend, vector store, thresholds, security
options) is read from environment variables (optionally loaded from a `.env` file).
Knowledge-base definitions live in `config/knowledge_bases.yaml` so datasets can be
replaced without touching application code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


@dataclass
class Settings:
    # ---- General ----
    app_name: str = "Sapphirus AI Assistant"
    app_env: str = field(default_factory=lambda: _env("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    base_dir: Path = BASE_DIR
    data_dir: Path = field(default_factory=lambda: _resolve(_env("DATA_DIR", "data")))
    logs_dir: Path = field(default_factory=lambda: _resolve(_env("LOGS_DIR", "logs")))
    # one JSONL line per question: rewrites, re-ranked chunks (id, score, rank), LLM prompt, final answer
    # (backend/observability/tracing.py)
    trace_enabled: bool = field(default_factory=lambda: _env_bool("TRACE_ENABLED", True))
    trace_dir: Path = field(default_factory=lambda: _resolve(_env("TRACE_DIR", "logs/traces")))
    kb_config_path: Path = field(default_factory=lambda: _resolve(_env("KB_CONFIG_PATH", "config/knowledge_bases.yaml")))
    prompts_dir: Path = field(default_factory=lambda: _resolve(_env("PROMPTS_DIR", "prompts")))
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", ""))

    # ---- LLM ----
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openai").lower())
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", ""))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4o-mini"))
    # Tried in order when OPENAI_MODEL is rate-limited or erroring (same endpoint and key), e.g. openai/gpt-oss-20b
    openai_fallback_models: list[str] = field(default_factory=lambda: [m.strip() for m in _env(
        "OPENAI_FALLBACK_MODELS", "").split(",") if m.strip()])
    openai_reasoning_effort: str = field(default_factory=lambda: _env("OPENAI_REASONING_EFFORT", ""))  # reasoning models
    openai_price_input_per_1m: float = field(default_factory=lambda: _env_float("OPENAI_PRICE_INPUT_PER_1M", 0.0))
    openai_price_output_per_1m: float = field(default_factory=lambda: _env_float("OPENAI_PRICE_OUTPUT_PER_1M", 0.0))
    # Used only while the primary provider has no API key (e.g. Claude primary, Groq/OpenAI-compatible fallback)
    llm_fallback_provider: str = field(default_factory=lambda: _env("LLM_FALLBACK_PROVIDER", "").lower())
    # Self-hosted models on the GPU server via Ollama's native API (LLM_PROVIDER=ollama; no API key, no token cost).
    # The native API is used, not /v1: it lets us set the context window (Ollama's default silently cuts long RAG
    # prompts) and switch off "thinking" output (Qwen3 / gpt-oss), which would otherwise eat the answer budget.
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen3.6:latest"))
    ollama_fallback_models: list[str] = field(default_factory=lambda: [m.strip() for m in _env(
        "OLLAMA_FALLBACK_MODELS", "").split(",") if m.strip()])
    ollama_num_ctx: int = field(default_factory=lambda: _env_int("OLLAMA_NUM_CTX", 16384))
    ollama_keep_alive: str = field(default_factory=lambda: _env("OLLAMA_KEEP_ALIVE", "30m"))
    # false | true | low | medium | high (gpt-oss takes a level; Qwen3 true/false)
    ollama_think: str = field(default_factory=lambda: _env("OLLAMA_THINK", "false").lower())
    # A reply that Ollama aborts for looping ("token repeat limit reached", common with small 7B models) is retried
    # once with this repetition penalty instead of being treated as an outage
    ollama_retry_repeat_penalty: float = field(default_factory=lambda: _env_float("OLLAMA_RETRY_REPEAT_PENALTY", 1.15))
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY", ""))
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-opus-5-5"))
    # Claude thinking depth: low | medium | high | xhigh | max. "low" suits a support chat (fast replies; thinking
    # cannot use up the small answer budget); empty = the model's own default
    anthropic_effort: str = field(default_factory=lambda: _env("ANTHROPIC_EFFORT", "low"))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 900))
    # how-to questions: room for every step of a long procedure (the answer is still only what the sources say)
    llm_max_tokens_steps: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS_STEPS", 1500))
    llm_timeout_seconds: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_SECONDS", 60))
    llm_max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 2))
    # Pricing is configuration, not code: set it to your provider's current published price (USD per 1M tokens).
    price_input_per_1m: float = field(default_factory=lambda: _env_float("LLM_PRICE_INPUT_PER_1M", 0.0))
    price_output_per_1m: float = field(default_factory=lambda: _env_float("LLM_PRICE_OUTPUT_PER_1M", 0.0))
    embedding_price_per_1m: float = field(default_factory=lambda: _env_float("EMBEDDING_PRICE_PER_1M", 0.0))
    rerank_price_per_1k: float = field(default_factory=lambda: _env_float("RERANK_PRICE_PER_1K", 0.0))
    # Optional overrides; by default these replies come from the product config (config/products/*.yaml -> replies).
    insufficient_info_override: str = field(default_factory=lambda: _env("INSUFFICIENT_INFO_TEXT", ""))
    out_of_scope_override: str = field(default_factory=lambda: _env("OUT_OF_SCOPE_TEXT", ""))

    # ---- Automated ingestion (queue worker, website monitor, webhooks) ----
    ingest_worker_enabled: bool = field(default_factory=lambda: _env_bool("INGEST_WORKER_ENABLED", True))
    ingest_poll_seconds: float = field(default_factory=lambda: _env_float("INGEST_POLL_SECONDS", 2.0))
    ingest_max_attempts: int = field(default_factory=lambda: _env_int("INGEST_MAX_ATTEMPTS", 3))
    ingest_retry_base_seconds: float = field(default_factory=lambda: _env_float("INGEST_RETRY_BASE_SECONDS", 30.0))
    web_monitor_enabled: bool = field(default_factory=lambda: _env_bool("WEB_MONITOR_ENABLED", True))
    web_monitor_interval_minutes: int = field(default_factory=lambda: _env_int("WEB_MONITOR_INTERVAL_MINUTES", 360))
    web_fetch_timeout_seconds: int = field(default_factory=lambda: _env_int("WEB_FETCH_TIMEOUT_SECONDS", 20))
    web_max_page_mb: int = field(default_factory=lambda: _env_int("WEB_MAX_PAGE_MB", 5))
    web_allowed_domains: list[str] = field(default_factory=lambda: [d.strip().lower() for d in _env(
        "WEB_ALLOWED_DOMAINS", "sapphirus.in,learningchain.in,learningchainai.zendesk.com").split(",") if d.strip()])
    # Web page scraping for monitored sources: "firecrawl" (Firecrawl API, renders JavaScript pages and returns clean
    # Markdown) or "builtin" (direct HTTP + trafilatura). Without FIRECRAWL_API_KEY the builtin scraper is used.
    web_scraper: str = field(default_factory=lambda: _env("WEB_SCRAPER", "firecrawl").lower())
    firecrawl_api_key: str = field(default_factory=lambda: _env("FIRECRAWL_API_KEY", ""))
    firecrawl_api_url: str = field(default_factory=lambda: _env("FIRECRAWL_API_URL", "https://api.firecrawl.dev/v2"))
    firecrawl_timeout_seconds: int = field(default_factory=lambda: _env_int("FIRECRAWL_TIMEOUT_SECONDS", 60))
    # Firecrawl may serve a cached copy younger than this (ms). 0 = always scrape fresh (needed for change detection).
    firecrawl_max_age_ms: int = field(default_factory=lambda: _env_int("FIRECRAWL_MAX_AGE_MS", 0))
    webhook_secret: str = field(default_factory=lambda: _env("WEBHOOK_SECRET", ""))
    admin_notify_webhook_url: str = field(default_factory=lambda: _env("ADMIN_NOTIFY_WEBHOOK_URL", ""))
    # Sites allowed to embed the chat widget iframe (Content-Security-Policy frame-ancestors)
    widget_allowed_origins: list[str] = field(default_factory=lambda: [o.strip() for o in _env(
        "WIDGET_ALLOWED_ORIGINS", "https://sapphirus.in,https://www.sapphirus.in,https://learningchain.in,"
        "https://www.learningchain.in").split(",") if o.strip()])

    # ---- Embeddings / vector store / reranker ----
    embedding_backend: str = field(default_factory=lambda: _env("EMBEDDING_BACKEND", "openai").lower())
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "text-embedding-3-small"))
    embedding_batch_size: int = field(default_factory=lambda: _env_int("EMBEDDING_BATCH_SIZE", 64))
    # Separate credentials for EMBEDDING_BACKEND=openai, so embeddings can use api.openai.com while
    # OPENAI_API_KEY / OPENAI_BASE_URL point at another OpenAI-compatible LLM host (e.g. Groq).
    # Empty -> fall back to OPENAI_API_KEY / OPENAI_BASE_URL.
    embedding_api_key: str = field(default_factory=lambda: _env("EMBEDDING_API_KEY", ""))
    embedding_base_url: str = field(default_factory=lambda: _env("EMBEDDING_BASE_URL", ""))
    vector_backend: str = field(default_factory=lambda: _env("VECTOR_BACKEND", "pgvector").lower())
    # PostgreSQL + pgvector connection (postgresql://user:pass@host:5432/db). Empty -> DATABASE_URL when that is
    # PostgreSQL, so the vectors and the app tables share one database.
    pgvector_url: str = field(default_factory=lambda: _env("PGVECTOR_URL", ""))
    reranker_backend: str = field(default_factory=lambda: _env("RERANKER_BACKEND", "cross_encoder").lower())
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))

    # ---- Retrieval ----
    top_k_vector: int = field(default_factory=lambda: _env_int("TOP_K_VECTOR", 40))
    top_k_bm25: int = field(default_factory=lambda: _env_int("TOP_K_BM25", 40))
    top_k_rerank: int = field(default_factory=lambda: _env_int("TOP_K_RERANK", 5))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    vector_weight: float = field(default_factory=lambda: _env_float("HYBRID_VECTOR_WEIGHT", 0.5))
    # How dense and BM25 results are combined: "rrf" (Reciprocal Rank Fusion, rank-based) or "relative" (min-max
    # normalised scores, weighted sum - keeps how much better one hit is than the next).
    hybrid_fusion: str = field(default_factory=lambda: _env("HYBRID_FUSION", "relative").lower())
    # Multi-query retrieval (RAG-Fusion): search with every phrasing of the question (as typed / normalised,
    # synonym-expanded, the LLM clean-up's search queries) and fuse the result lists with RRF.
    multi_query_retrieval: bool = field(default_factory=lambda: _env_bool("MULTI_QUERY_RETRIEVAL", True))
    multi_query_max: int = field(default_factory=lambda: _env_int("MULTI_QUERY_MAX", 4))
    min_rerank_score: float = field(default_factory=lambda: _env_float("MIN_RERANK_SCORE", 0.15))
    # a passage scoring below this share of the best passage's re-rank score is not sent to the LLM (4 Dec 2026:
    # 0.4 drops 27 of 395 passages in the 162-question test set, 26 of them irrelevant, and loses no key fact)
    rerank_relative_cutoff: float = field(default_factory=lambda: _env_float("RERANK_RELATIVE_CUTOFF", 0.4))
    # a general concept question of the product's field that the documentation does not answer ("What is a smart
    # contract?") gets a short, labelled general explanation from the LLM instead of "no confirmed information"
    general_answers: bool = field(default_factory=lambda: _env_bool("GENERAL_ANSWERS", False))
    min_query_coverage_llm: float = field(default_factory=lambda: _env_float("MIN_QUERY_COVERAGE_LLM", 0.25))
    min_query_coverage: float = field(default_factory=lambda: _env_float("MIN_QUERY_COVERAGE", 0.40))
    max_context_chars: int = field(default_factory=lambda: _env_int("MAX_CONTEXT_CHARS", 9000))
    # A matched piece of an article that was split into several parts is widened to the WHOLE article (all its parts
    # in order) when the article is at most this long, so later steps and notes are not lost. 0 = off (one part only).
    article_context_chars: int = field(default_factory=lambda: _env_int("ARTICLE_CONTEXT_CHARS", 6000))

    # ---- Golden dataset ----
    golden_direct_threshold: float = field(default_factory=lambda: _env_float("GOLDEN_DIRECT_THRESHOLD", 0.78))
    golden_assist_threshold: float = field(default_factory=lambda: _env_float("GOLDEN_ASSIST_THRESHOLD", 0.50))

    # ---- Routing / grounding ----
    router_mode: str = field(default_factory=lambda: _env("ROUTER_MODE", "hybrid").lower())
    grounding_mode: str = field(default_factory=lambda: _env("GROUNDING_MODE", "lexical").lower())
    grounding_min_support: float = field(default_factory=lambda: _env_float("GROUNDING_MIN_SUPPORT", 0.6))


    # ---- Product configuration (config/products/*.yaml, backend/products/) ----
    # Off: every request uses the default product (today's combined assistant); the legacy `assistant` value still
    # narrows the knowledge bases. On: the product is resolved per request (id / alias / domain / API key / default).
    product_config_enabled: bool = field(default_factory=lambda: _env_bool("PRODUCT_CONFIG_ENABLED", False))
    vector_collection_prefix: str = field(default_factory=lambda: _env("VECTOR_COLLECTION_PREFIX", "sapphirus_"))
    crawler_user_agent: str = field(default_factory=lambda: _env(
        "CRAWLER_USER_AGENT", "SapphirusAssistantCrawler/1.0 (+knowledge-base indexer)"))
    webhook_signature_header: str = field(default_factory=lambda: _env("WEBHOOK_SIGNATURE_HEADER", "x-sapphirus-signature"))
    # generic webhooks must send a signed <header>-timestamp (replay protection); Zendesk always signs one
    webhook_require_timestamp: bool = field(default_factory=lambda: _env_bool("WEBHOOK_REQUIRE_TIMESTAMP", False))
    log_file_name: str = field(default_factory=lambda: _env("LOG_FILE_NAME", "sapphirus_assistant.log"))

    # ---- Structured LLM answers (backend/generation/structured.py): {"reply", "ui_action", "conversation_state"} ----
    structured_reply: bool = field(default_factory=lambda: _env_bool("STRUCTURED_REPLY", True))

    # ---- Index versioning (backend/indexing/versions.py) ----
    # Off: one collection per KB, rebuilt in place (today). On: a rebuild fills a new collection, is scored by the
    # retrieval eval gate and only then becomes live; the previous version stays for an instant rollback.
    index_versioning_enabled: bool = field(default_factory=lambda: _env_bool("INDEX_VERSIONING_ENABLED", False))
    eval_tolerance: float = field(default_factory=lambda: _env_float("EVAL_TOLERANCE", 0.02))
    eval_min_score: float = field(default_factory=lambda: _env_float("EVAL_MIN_SCORE", 0.85))     # absolute floor
    eval_max_drift: float = field(default_factory=lambda: _env_float("EVAL_MAX_DRIFT", 0.05))     # vs best ever
    eval_min_cases: int = field(default_factory=lambda: _env_int("EVAL_MIN_CASES", 5))           # fail closed below
    keep_index_versions: int = field(default_factory=lambda: _env_int("KEEP_INDEX_VERSIONS", 5))
    eval_gate_max_cases: int = field(default_factory=lambda: _env_int("EVAL_GATE_MAX_CASES", 40))
    evals_dir: Path = field(default_factory=lambda: _resolve(_env("EVALS_DIR", "evals")))

    # ---- Provider failover (backend/generation/failover.py) ----
    # Off: today's behaviour (one provider + its same-endpoint fallback models; LLM errors -> extractive answer).
    # On: per-provider circuit breakers, a provider chain, a static reply when all are down, BM25-only search when
    # the query embedder fails.
    llm_failover_enabled: bool = field(default_factory=lambda: _env_bool("LLM_FAILOVER_ENABLED", False))
    llm_failover_timeout_seconds: int = field(default_factory=lambda: _env_int("LLM_FAILOVER_TIMEOUT_SECONDS", 15))
    breaker_failures: int = field(default_factory=lambda: _env_int("BREAKER_FAILURES", 5))
    breaker_window_seconds: float = field(default_factory=lambda: _env_float("BREAKER_WINDOW_SECONDS", 60))
    breaker_cooldown_seconds: float = field(default_factory=lambda: _env_float("BREAKER_COOLDOWN_SECONDS", 120))
    # optional second provider: any OpenAI-compatible endpoint (e.g. a free-tier Gemini / OpenRouter key)
    llm_secondary_base_url: str = field(default_factory=lambda: _env("LLM_SECONDARY_BASE_URL", ""))
    llm_secondary_api_key: str = field(default_factory=lambda: _env("LLM_SECONDARY_API_KEY", ""))
    llm_secondary_model: str = field(default_factory=lambda: _env("LLM_SECONDARY_MODEL", ""))

    # ---- Response cache (backend/services/response_cache.py; a database table - no Redis) ----
    response_cache_enabled: bool = field(default_factory=lambda: _env_bool("RESPONSE_CACHE_ENABLED", False))
    cache_ttl_hours: float = field(default_factory=lambda: _env_float("CACHE_TTL_HOURS", 24))
    cache_min_confidence: float = field(default_factory=lambda: _env_float("CACHE_MIN_CONFIDENCE", 0.5))

    # ---- Review queue / approved answers / eval cases (backend/services/review.py) ----
    review_queue_enabled: bool = field(default_factory=lambda: _env_bool("REVIEW_QUEUE_ENABLED", False))
    review_low_confidence: float = field(default_factory=lambda: _env_float("REVIEW_LOW_CONFIDENCE", 0.35))

    # ---- Document freshness tracking (ingestion/freshness.py) ----
    # Off: a 404 page is deleted at once (today). On: misses are counted and a page is tombstoned after N misses;
    # product sitemaps (config/products/*.yaml) are crawled every CRAWL_INTERVAL_MINUTES.
    doc_tracking_enabled: bool = field(default_factory=lambda: _env_bool("DOC_TRACKING_ENABLED", False))
    tombstone_after_misses: int = field(default_factory=lambda: _env_int("TOMBSTONE_AFTER_MISSES", 2))
    crawl_interval_minutes: int = field(default_factory=lambda: _env_int("CRAWL_INTERVAL_MINUTES", 1440))

    # ---- Observability (backend/observability/): Prometheus /metrics, alerts, nightly retrieval eval ----
    metrics_enabled: bool = field(default_factory=lambda: _env_bool("METRICS_ENABLED", False))
    metrics_token: str = field(default_factory=lambda: _env("METRICS_TOKEN", ""))   # optional bearer token for /metrics
    alerts_enabled: bool = field(default_factory=lambda: _env_bool("ALERTS_ENABLED", False))
    alert_check_minutes: float = field(default_factory=lambda: _env_float("ALERT_CHECK_MINUTES", 5))
    nightly_eval_enabled: bool = field(default_factory=lambda: _env_bool("NIGHTLY_EVAL_ENABLED", False))
    nightly_eval_hour: int = field(default_factory=lambda: _env_int("NIGHTLY_EVAL_HOUR", 2))     # UTC
    # end-to-end answer check in the nightly run (uses the LLM: about NIGHTLY_ANSWER_CASES answers per product)
    nightly_answer_eval: bool = field(default_factory=lambda: _env_bool("NIGHTLY_ANSWER_EVAL", True))
    nightly_answer_cases: int = field(default_factory=lambda: _env_int("NIGHTLY_ANSWER_CASES", 25))
    alert_slack_webhook_url: str = field(default_factory=lambda: _env("ALERT_SLACK_WEBHOOK_URL", ""))
    alert_email_to: str = field(default_factory=lambda: _env("ALERT_EMAIL_TO", ""))
    smtp_host: str = field(default_factory=lambda: _env("SMTP_HOST", ""))
    smtp_port: int = field(default_factory=lambda: _env_int("SMTP_PORT", 587))
    smtp_user: str = field(default_factory=lambda: _env("SMTP_USER", ""))
    smtp_password: str = field(default_factory=lambda: _env("SMTP_PASSWORD", ""))
    smtp_from: str = field(default_factory=lambda: _env("SMTP_FROM", "assistant-alerts@localhost"))
    smtp_starttls: bool = field(default_factory=lambda: _env_bool("SMTP_STARTTLS", True))

    # ---- Query normalization + lenient scope check (backend/routing/normalize.py) ----
    # Fix typos / short forms / product-name variants before scope, retrieval and answering; the LLM is used only
    # when unknown words remain or to double-check an out-of-scope decision.
    query_normalization: bool = field(default_factory=lambda: _env_bool("QUERY_NORMALIZATION", True))
    normalization_llm: bool = field(default_factory=lambda: _env_bool("NORMALIZATION_LLM", True))
    # a reranked passage this relevant means the question is in scope, whatever the keyword check said
    scope_retrieval_min_score: float = field(default_factory=lambda: _env_float("SCOPE_RETRIEVAL_MIN_SCORE", 0.5))

    # ---- Conversational intelligence layer (backend/routing/intent.py) ----
    conversation_layer: bool = field(default_factory=lambda: _env_bool("CONVERSATION_LAYER", True))
    conversation_llm_intent: bool = field(default_factory=lambda: _env_bool("CONVERSATION_LLM_INTENT", True))

    # ---- Security ----
    auth_mode: str = field(default_factory=lambda: _env("AUTH_MODE", "token").lower())
    token_hash_secret: str = field(default_factory=lambda: _env("TOKEN_HASH_SECRET", ""))
    bootstrap_admin_token: str = field(default_factory=lambda: _env("BOOTSTRAP_ADMIN_TOKEN", ""))
    bootstrap_employee_token: str = field(default_factory=lambda: _env("BOOTSTRAP_EMPLOYEE_TOKEN", ""))
    bootstrap_hr_token: str = field(default_factory=lambda: _env("BOOTSTRAP_HR_TOKEN", ""))
    bootstrap_public_token: str = field(default_factory=lambda: _env("BOOTSTRAP_PUBLIC_TOKEN", ""))
    allow_anonymous_public: bool = field(default_factory=lambda: _env_bool("ALLOW_ANONYMOUS_PUBLIC", True))
    dev_roles: list[str] = field(default_factory=lambda: [r.strip() for r in _env("DEV_ROLES", "employee").split(",") if r.strip()])
    proxy_user_header: str = field(default_factory=lambda: _env("PROXY_USER_HEADER", "X-Portal-User"))
    proxy_roles_header: str = field(default_factory=lambda: _env("PROXY_ROLES_HEADER", "X-Portal-Roles"))
    proxy_shared_secret: str = field(default_factory=lambda: _env("PROXY_SHARED_SECRET", ""))
    cors_origins: list[str] = field(default_factory=lambda: [o.strip() for o in _env("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()])
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 25))
    max_query_chars: int = field(default_factory=lambda: _env_int("MAX_QUERY_CHARS", 1000))
    chat_retention_days: int = field(default_factory=lambda: _env_int("CHAT_RETENTION_DAYS", 90))
    block_prompt_injection: bool = field(default_factory=lambda: _env_bool("BLOCK_PROMPT_INJECTION", True))
    rate_limit_per_minute: int = field(default_factory=lambda: _env_int("RATE_LIMIT_PER_MINUTE", 30))
    # ---- Token budget (backend/services/token_budget.py): AI tokens per user and per product over a rolling window.
    # RATE_LIMIT_PER_MINUTE counts requests; a long question can cost many times a short one, so the shared provider
    # quota (e.g. Groq's tokens per day) is protected by counting tokens. Over budget: no AI call for that request -
    # approved answers still work, anything else gets a clear "limit reached" reply. 0 = no limit for that scope.
    token_budget_enabled: bool = field(default_factory=lambda: _env_bool("TOKEN_BUDGET_ENABLED", False))
    token_budget_user_tokens: int = field(default_factory=lambda: _env_int("TOKEN_BUDGET_USER_TOKENS", 200000))
    token_budget_product_tokens: int = field(default_factory=lambda: _env_int("TOKEN_BUDGET_PRODUCT_TOKENS", 1000000))
    # per-product overrides, e.g. "learningchain=120000,sapphirus=60000"
    token_budget_product_limits: str = field(default_factory=lambda: _env("TOKEN_BUDGET_PRODUCT_LIMITS", ""))
    token_budget_window_hours: float = field(default_factory=lambda: _env_float("TOKEN_BUDGET_WINDOW_HOURS", 24))
    # conversation memory: the whole chat (up to CHAT_HISTORY_MESSAGES messages) goes to the model; the last
    # CHAT_HISTORY_RECENT_TURNS exchanges in detail, older messages as a one-line gist, all within
    # CHAT_HISTORY_MAX_CHARS characters (the oldest lines are dropped first in a very long chat)
    # embed the approved questions in the background when the chat service starts (the first question is fast)
    golden_warmup: bool = field(default_factory=lambda: _env_bool("GOLDEN_WARMUP", True))
    # the clean-up call also says what kind of message a short non-question is (reaction, opinion, complaint ...)
    message_type_llm: bool = field(default_factory=lambda: _env_bool("MESSAGE_TYPE_LLM", True))
    # one recovery step before declining: a rewritten search, then one more answer attempt (declines only)
    recovery_on_decline: bool = field(default_factory=lambda: _env_bool("RECOVERY_ON_DECLINE", True))
    # decision agents (backend/agents): a query planner before retrieval, a clarifier that asks one follow-up
    # question instead of guessing or declining on a vague question, and an answer verifier after generation
    planner_agent: bool = field(default_factory=lambda: _env_bool("PLANNER_AGENT", True))
    clarifier_agent: bool = field(default_factory=lambda: _env_bool("CLARIFIER_AGENT", True))
    verifier_agent: bool = field(default_factory=lambda: _env_bool("VERIFIER_AGENT", True))
    # facts: verify only answers that state checkable facts (numbers, limits, links, rules); all: every answer
    verifier_scope: str = field(default_factory=lambda: _env("VERIFIER_SCOPE", "facts").lower())
    # pre-generation clarification when the best re-ranked passage scores below this and the question is vague
    # domain agents (backend/agents/domain.py): instead of declining, the knowledge-base agent answers with what the
    # documents do say (names for a "how many" question), or a follow-up question is asked; questions about neither
    # knowledge base keep the out-of-scope reply
    domain_agents: bool = field(default_factory=lambda: _env_bool("DOMAIN_AGENTS", True))
    clarify_max_score: float = field(default_factory=lambda: _env_float("CLARIFY_MAX_SCORE", 0.3))
    chat_history_messages: int = field(default_factory=lambda: _env_int("CHAT_HISTORY_MESSAGES", 100))
    chat_history_recent_turns: int = field(default_factory=lambda: _env_int("CHAT_HISTORY_RECENT_TURNS", 4))
    chat_history_max_chars: int = field(default_factory=lambda: _env_int("CHAT_HISTORY_MAX_CHARS", 8000))
    # users never limited (e.g. the evaluation runner's service account), comma-separated usernames
    token_budget_exempt_users: list[str] = field(default_factory=lambda: [u.strip() for u in _env(
        "TOKEN_BUDGET_EXEMPT_USERS", "").split(",") if u.strip()])

    # ---- OCR ----
    ocr_enabled: bool = field(default_factory=lambda: _env_bool("OCR_ENABLED", False))
    tesseract_cmd: str = field(default_factory=lambda: _env("TESSERACT_CMD", ""))
    ocr_language: str = field(default_factory=lambda: _env("OCR_LANGUAGE", "eng"))

    # ---- Frontend ----
    api_base_url: str = field(default_factory=lambda: _env("API_BASE_URL", "http://localhost:8000"))
    ui_mode: str = field(default_factory=lambda: _env("UI_MODE", "api").lower())

    def __post_init__(self) -> None:
        if not self.database_url:
            self.database_url = f"sqlite:///{(self.data_dir / 'sapphirus.db').as_posix()}"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    # ---- Derived helpers ----
    @property
    def pgvector_dsn(self) -> str:
        url = self.pgvector_url or (self.database_url if self.database_url.startswith("postgresql") else "")
        return url.replace("postgresql+psycopg://", "postgresql://", 1)

    @property
    def effective_llm_provider(self) -> str:
        """Provider actually used: the primary if its key (Ollama: URL + model) is set, else LLM_FALLBACK_PROVIDER
        if its key is set, else extractive (no LLM)."""
        has_key = {"openai": bool(self.openai_api_key), "anthropic": bool(self.anthropic_api_key),
                   "ollama": bool(self.ollama_base_url and self.ollama_model)}     # self-hosted: no key needed
        for provider in (self.llm_provider, self.llm_fallback_provider):
            if provider in has_key and has_key[provider]:
                return provider
        return "extractive"

    @property
    def llm_model_name(self) -> str:
        provider = self.effective_llm_provider
        if provider == "openai":
            return self.openai_model
        if provider == "anthropic":
            return self.anthropic_model
        if provider == "ollama":
            return self.ollama_model
        return "extractive-fallback"

    @property
    def insufficient_info_text(self) -> str:
        """The "no confirmed information" reply of the current product (or the INSUFFICIENT_INFO_TEXT override)."""
        from backend.products import current_product
        return self.insufficient_info_override or current_product().replies.no_confirmed_information

    @property
    def out_of_scope_text(self) -> str:
        from backend.products import current_product
        return self.out_of_scope_override or current_product().replies.out_of_scope

    def kb_config(self) -> dict[str, Any]:
        return load_kb_config(str(self.kb_config_path))


@lru_cache(maxsize=4)
def load_kb_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if "knowledge_bases" not in config:
        raise ValueError(f"{path} must define a top-level 'knowledge_bases' mapping")
    return config


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Used by tests to pick up new environment variables."""
    global _settings
    _settings = None
    load_kb_config.cache_clear()
