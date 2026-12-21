"""Self-hosted Ollama provider (LLM_PROVIDER=ollama): native /api/chat, context window and think flag sent on every
call, <think> text never shown, fallback model before the first token, zero cost. A fake Ollama server is used."""
import json
from dataclasses import replace

import httpx
import pytest

from backend.generation import llm_client
from backend.generation.failover import build_failover_llm
from config.settings import get_settings


def _ndjson(*chunks):
    return "\n".join(json.dumps(c) for c in chunks) + "\n"


def _server(models: dict, seen: list):
    """models: name -> list of content pieces (or an int HTTP status for an error)."""
    def handler(request: httpx.Request):
        body = json.loads(request.content)
        seen.append(body)
        reply = models.get(body["model"], 404)
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": f"model '{body['model']}' not found"})
        chunks = [{"message": {"content": piece}, "done": False} for piece in reply]
        chunks.append({"message": {"content": ""}, "done": True, "done_reason": "stop",
                       "prompt_eval_count": 120, "eval_count": 7})
        return httpx.Response(200, text=_ndjson(*chunks))
    return httpx.MockTransport(handler)


def _client(models, fallbacks=(), **overrides):
    s = replace(get_settings(), llm_provider="ollama", ollama_base_url="http://gpu:11434", ollama_model="main:latest",
                ollama_fallback_models=list(fallbacks), **overrides)
    c = llm_client.OllamaClient(s)
    seen: list = []
    c.client = httpx.Client(transport=_server(models, seen))
    return c, seen, s


def test_answer_tokens_options_and_zero_cost():
    c, seen, s = _client({"main:latest": ["The fee is ", "$10 [S1]."]}, ollama_num_ctx=16384)
    r = c.complete("system", "question", max_tokens=300)
    assert r.text == "The fee is $10 [S1]."
    assert (r.prompt_tokens, r.completion_tokens, r.provider, r.model) == (120, 7, "ollama", "main:latest")
    assert r.cost_usd(s) == 0.0
    body = seen[0]
    assert body["options"]["num_ctx"] == 16384 and body["options"]["num_predict"] == 300
    assert body["think"] is False and body["stream"] is True
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_think_text_is_never_shown():
    c, _, _ = _client({"main:latest": ["<think>let me reason", " more</think>", "Answer [S1]."]})
    chunks = [x for x in c.stream("s", "q") if isinstance(x, str)]
    assert "".join(chunks) == "Answer [S1]."


def test_json_mode_sets_format():
    c, seen, _ = _client({"main:latest": ['{"a": 1}']})
    data, _ = c.complete_json("s", "q")
    assert data == {"a": 1} and seen[0]["format"] == "json"


def test_missing_model_falls_back():
    c, seen, _ = _client({"small:latest": ["ok"]}, fallbacks=["small:latest"])
    r = c.complete("s", "q")
    assert r.text == "ok" and r.model == "small:latest"
    assert [b["model"] for b in seen] == ["main:latest", "small:latest"]


def test_all_models_down_raises():
    c, _, _ = _client({"main:latest": 500})
    with pytest.raises(llm_client.OllamaError):
        c.complete("s", "q")


def test_provider_selection_needs_no_key():
    s = replace(get_settings(), llm_provider="ollama", ollama_base_url="http://gpu:11434", ollama_model="m:1",
                openai_api_key="", anthropic_api_key="")
    assert s.effective_llm_provider == "ollama" and s.llm_model_name == "m:1"
    chain = build_failover_llm(replace(s, llm_failover_enabled=True))
    assert chain is not None and [n for n, _ in chain.providers] == ["ollama"]


def test_ollama_not_added_to_chain_when_not_primary():
    s = replace(get_settings(), llm_provider="openai", openai_api_key="k", anthropic_api_key="",
                ollama_base_url="http://gpu:11434", llm_secondary_api_key="")
    chain = build_failover_llm(s)
    assert [n for n, _ in chain.providers] == ["openai"]


def test_ollama_embedder_adds_nomic_prefixes_and_normalises():
    import numpy as np

    from ingestion.embedding import OllamaEmbedder

    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0] for _ in body["input"]]})

    e = OllamaEmbedder("nomic-embed-text:latest", "http://gpu:11434")
    e.client = httpx.Client(transport=httpx.MockTransport(handler))
    docs = e.embed_documents(["a", "b"])
    q = e.embed_query("c")
    assert seen[0]["input"] == ["search_document: a", "search_document: b"]
    assert seen[1]["input"] == ["search_query: c"]
    assert e.model_id == "ollama:nomic-embed-text:latest"
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0) and np.isclose(np.linalg.norm(q), 1.0)


def test_looping_reply_is_retried_with_repeat_penalty():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        if "repeat_penalty" not in body["options"]:
            return httpx.Response(200, text=_ndjson({"message": {"content": "the the the"}, "done": False},
                                                    {"error": "prediction aborted, token repeat limit reached"}))
        return httpx.Response(200, text=_ndjson({"message": {"content": "Answer [S1]."}, "done": False},
                                                {"message": {"content": ""}, "done": True, "done_reason": "stop",
                                                 "prompt_eval_count": 10, "eval_count": 3}))

    c, _, _ = _client({})
    c.client = httpx.Client(transport=httpx.MockTransport(handler))
    r = c.complete("s", "q")
    assert r.text == "Answer [S1]." and len(seen) == 2
    assert seen[1]["options"]["repeat_penalty"] == 1.15
