"""Per-question traces as JSONL (TRACE_ENABLED, TRACE_DIR - default logs/traces/traces-YYYY-MM-DD.jsonl).

One line per answered question: the original question, every rewrite used for search (normalised, standalone
follow-up rewrite, synonym-expanded search query, search variants, implied subject), the re-ranked chunks with id,
score and rank, the chunks sent to the LLM, every prompt sent to the LLM for the answer, and the final output.

ChatService.answer opens a trace (begin), the pipeline adds to it (note / add_prompt / set_ranking) and the end of
answer() writes it (finish). Nothing is recorded outside an open trace, and a failure to write never breaks a reply.
"""
from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_current: contextvars.ContextVar[dict | None] = contextvars.ContextVar("trace", default=None)
_write_lock = threading.Lock()
RANKING_LIMIT = 25          # re-ranked chunks kept per trace (rank 1..25)
TEXT_PREVIEW = 300          # characters kept for chunks that are not sent to the LLM


def begin(question: str, **fields: Any) -> contextvars.Token:
    trace = {"trace_id": uuid.uuid4().hex, "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
             "original_query": question, "rewrites": {}, "ranking": [], "context_chunk_ids": [], "llm_prompts": [],
             "_t0": time.perf_counter()} | fields
    return _current.set(trace)


def active() -> dict | None:
    return _current.get()


def note(**fields: Any) -> None:
    """Add query rewrites (keys: normalized, standalone, expanded, variants, implied_subject, ...)."""
    trace = _current.get()
    if trace is not None:
        trace["rewrites"].update({k: v for k, v in fields.items() if v not in (None, "", [])})


def set_ranking(ranked: list, context_ids: list[str] | None = None) -> None:
    """The re-ranked candidates (best first) and the ids of the chunks that go to the LLM. Called again by a later
    pass (the recovery step), the latest ranking wins."""
    trace = _current.get()
    if trace is None:
        return
    try:
        in_context = set(context_ids or [])
        trace["ranking"] = [{"rank": i + 1, "id": c.id, "kb": c.kb, "score": round(float(c.rerank_score), 4),
                             "fused_score": round(float(c.fused_score or 0.0), 4),
                             "source": c.meta.get("source_file") or c.meta.get("doc_name") or "",
                             "section": c.meta.get("section") or "", "qid": c.meta.get("qid") or "",
                             "in_context": c.id in in_context,
                             # full text for the chunks the LLM reads (evaluation judges need it), a preview otherwise
                             "text": (getattr(c.chunk, "text", "") or "")[:None if c.id in in_context else TEXT_PREVIEW]}
                            for i, c in enumerate(ranked[:RANKING_LIMIT])]
        if context_ids is not None:
            trace["context_chunk_ids"] = list(context_ids)
    except Exception:                       # tracing never breaks a reply
        logger.exception("Could not record the ranking in the trace")


def add_prompt(system: str, user: str, purpose: str = "answer") -> None:
    trace = _current.get()
    if trace is not None:
        trace["llm_prompts"].append({"purpose": purpose, "system": system, "user": user})


def finish(token: contextvars.Token, response: Any, settings: Any) -> dict | None:
    """Complete the trace with the final output and append it to today's JSONL file; returns the record."""
    trace = _current.get()
    _current.reset(token)
    if trace is None:
        return None
    t0 = trace.pop("_t0", None)
    route = getattr(response, "route", {}) or {}
    trace.update(
        answer=getattr(response, "answer", ""), answer_type=getattr(response, "answer_type", ""),
        model=getattr(response, "model", ""), confidence=getattr(response, "confidence", 0.0),
        intent=route.get("intent", ""), knowledge_bases=getattr(response, "knowledge_bases", []),
        citations=[getattr(c, "id", None) or str(c)
                   for c in getattr(response, "citations", [])],
        warnings=getattr(response, "warnings", []),
        golden_qid=(getattr(response, "golden_match", None) or {}).get("qid", ""),
        latency_ms=round((time.perf_counter() - t0) * 1000, 1) if t0 else getattr(response, "latency_ms", 0.0))
    trace["rewrites"].setdefault("normalized", route.get("normalized_query", ""))
    trace["rewrites"].setdefault("standalone", route.get("rewritten_query", ""))
    if not getattr(settings, "trace_enabled", False):
        return trace
    try:
        directory = Path(settings.trace_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"traces-{datetime.now().strftime('%Y-%m-%d')}.jsonl"
        line = json.dumps(trace, ensure_ascii=False, default=str)
        with _write_lock, path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        logger.exception("Could not write the query trace")
    return trace
