# 12 - Moving the chatbot to the GPU server (Ollama models + PostgreSQL/pgvector)

Everything runs on our own GPU server: the answer model (Ollama), the embedding model and re-ranker (local),
and the knowledge vectors (PostgreSQL + pgvector). No cloud API key or per-token cost is needed.

```
users -> nginx (HTTPS) -> api (FastAPI, RAG pipeline) -> PostgreSQL + pgvector  (vectors + app tables)
                                                   \-> Ollama on the host        (answer model, OLLAMA_BASE_URL)
```

## 1. Ollama on the GPU server

The models are already installed (`ollama list`). Ollama must accept calls from the chatbot's container, so make it
listen on all interfaces (default is 127.0.0.1 only), then restart it:

```bash
sudo systemctl edit ollama        # add:
# [Service]
# Environment="OLLAMA_HOST=0.0.0.0:11434"
# Environment="OLLAMA_KEEP_ALIVE=30m"
sudo systemctl restart ollama
curl http://localhost:11434/api/tags          # lists the models
```

Keep port 11434 closed to the internet (firewall): only the chatbot needs it.

## 2. Chatbot configuration (.env)

```ini
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434   # Ollama on the same server
OLLAMA_MODEL=<model chosen by the evaluation>
OLLAMA_FALLBACK_MODELS=<second model>               # used if the main model fails to load
OLLAMA_NUM_CTX=16384
OLLAMA_THINK=false
LLM_FAILOVER_ENABLED=false
TOKEN_BUDGET_ENABLED=false                          # no API quota to protect
VECTOR_BACKEND=pgvector
POSTGRES_PASSWORD=<strong password>
```

Why the native Ollama API and not its OpenAI-compatible `/v1` endpoint: `/v1` cannot set the context window, and
Ollama's default window silently drops the start of a long RAG prompt (the retrieved passages). The chatbot sends
`num_ctx` on every call and switches "thinking" off, so reasoning models (Qwen3) answer quickly and never show
their reasoning.

## 3. Start the stack

```bash
cp .env.example .env            # fill in the values above
docker compose up -d --build    # db (PostgreSQL 16 + pgvector), api, nginx
docker compose exec api python -m ingestion.cli sync                 # build the index in pgvector
#   or copy the existing index: python scripts/migrate_chroma_to_pgvector.py --dsn postgresql://...
curl http://localhost/health                                         # "llm": "<ollama model>"
```

The embedding model (BAAI/bge-small-en-v1.5) and the re-ranker run inside the api container; they use the GPU when
PyTorch with CUDA is installed and are fast enough on CPU otherwise. Re-embedding is not needed when moving: the
same embedding model is used.

## 4. Before switching users over

Run the 208-question evaluation against the chosen model and compare with the cloud results:

```bash
python -I scripts/final_eval.py --ollama <model> --ollama-url http://localhost:11434
```

Results go to `reports/final_eval_local/<model>/summary.json`. See the evaluation report for the model comparison.
