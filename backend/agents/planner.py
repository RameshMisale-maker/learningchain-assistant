"""Query planner agent: one LLM call before retrieval.

It rewrites the question into search queries that use the documentation's own vocabulary (and adds the company
when an organisation question names nobody), and decides whether the question is too vague to answer - in which
case it drafts one follow-up question for the clarifier.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from functools import lru_cache

logger = logging.getLogger(__name__)

MAX_QUERIES = 2
MAX_OPTIONS = 4


@dataclass
class QueryPlan:
    search_queries: list[str] = field(default_factory=list)
    vague: bool = False
    clarifying_question: str = ""
    options: list[str] = field(default_factory=list)
    reason: str = ""
    ok: bool = False                     # False: the call failed or returned nothing usable

    def to_dict(self) -> dict:
        return asdict(self)


def _as_bool(value) -> bool:
    return value is True or str(value).strip().lower() in ("true", "yes", "1")


def _clean_list(value, limit: int, max_chars: int = 200) -> list[str]:
    items = value if isinstance(value, list) else ([value] if value else [])
    out: list[str] = []
    for item in items:
        text = " ".join(str(item).split())[:max_chars]
        if text and text.lower() not in {o.lower() for o in out}:
            out.append(text)
    return out[:limit]


@lru_cache(maxsize=512)
def _plan_call(llm, question: str, history: str) -> QueryPlan:
    from backend.generation.prompt_builder import load_prompt

    data, _ = llm.complete_json("You plan document searches for a support chatbot. Output JSON only.",
                                load_prompt("planner_prompt.txt").format(question=question, history=history),
                                max_tokens=350)
    if not isinstance(data, dict) or not data:
        return QueryPlan()
    queries = _clean_list(data.get("search_queries"), MAX_QUERIES)
    vague = _as_bool(data.get("vague"))
    ask = " ".join(str(data.get("clarifying_question") or "").split())[:300]
    options = _clean_list(data.get("options"), MAX_OPTIONS, 120)
    if not ask:
        vague = False                    # nothing to ask: treat as clear
    return QueryPlan(search_queries=queries, vague=vague, clarifying_question=ask if vague else "",
                     options=options if vague else [], reason=str(data.get("reason") or "")[:200], ok=True)


def plan_query(llm, question: str, history: list[dict] | None = None) -> QueryPlan:
    """The plan for `question`, or an empty QueryPlan (ok=False) when the LLM is unavailable. Never raises.
    Search queries that carry injected instructions or drop a number the user wrote are discarded."""
    if llm is None or not (question or "").strip():
        return QueryPlan()
    history_text = "(none)"
    if history:
        from backend.generation.prompt_builder import format_history
        history_text = format_history(history, 2)
    try:
        plan = _plan_call(llm, question.strip(), history_text)
    except Exception as exc:                                    # rate limit, outage, bad JSON
        logger.warning("Query planner unavailable (%s); continuing without it", exc)
        return QueryPlan()
    from backend.common.text_utils import extract_numbers
    from ingestion.text_cleaner import detect_injection

    asked = extract_numbers(question)
    queries = [q for q in plan.search_queries
               if not detect_injection(q) and asked <= extract_numbers(q) and q.strip().lower() != question.lower()]
    ask = plan.clarifying_question if plan.vague and not detect_injection(plan.clarifying_question) else ""
    options = [o for o in plan.options if not detect_injection(o)] if ask else []
    return QueryPlan(search_queries=queries, vague=bool(ask), clarifying_question=ask, options=options,
                     reason=plan.reason, ok=plan.ok)
