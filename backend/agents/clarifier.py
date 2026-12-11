"""Clarifier agent: asks one follow-up question when the planner found the question vague.

No LLM call of its own. It is used at two points:
- before generation, when the question is vague AND the evidence is weak or split over several subjects
  (the model would otherwise guess one of them);
- instead of a decline, when the question is vague and nothing answered it (a guard's decline about an
  undocumented term or count is kept: that question was clear, the documentation just does not cover it).
"""
from __future__ import annotations

from backend.agents.planner import QueryPlan

# declines that came from a guard on a clear question: never turned into a follow-up question
KEEP_DECLINE_WARNINGS = ("answer asserts undocumented", "answer says yes about undocumented",
                         "answer states a count", "question asks about undocumented", "llm_refusal", "verifier:")


def _subject(cand) -> str:
    meta = getattr(cand, "meta", None) or {}
    return str(meta.get("product_name") or meta.get("entity_name") or "").strip().lower()


def spans_several_subjects(top: list, n: int = 3) -> bool:
    """The best passages are about different products / entities or come from different knowledge bases."""
    head = top[:n]
    subjects = {s for s in (_subject(c) for c in head) if s}
    kbs = {getattr(c, "kb", "") for c in head}
    return len(subjects) >= 2 or len(kbs) >= 2


def format_question(plan: QueryPlan) -> str:
    text = plan.clarifying_question.strip()
    if plan.options:
        text += "\n\n" + "\n".join(f"- {o}" for o in plan.options)
    return text


def clarification_for(plan: QueryPlan | None, *, top: list | None = None, stage: str = "pre",
                      min_score: float = 0.3, warnings: list[str] | None = None) -> str:
    """The follow-up question to send, or "" to carry on.
    stage "pre": before generation; "decline": the pipeline is about to decline."""
    if plan is None or not plan.vague or not plan.clarifying_question:
        return ""
    if stage == "decline":
        if any(w.startswith(KEEP_DECLINE_WARNINGS) for w in (warnings or [])):
            return ""
        return format_question(plan)
    top = top or []
    weak = not top or getattr(top[0], "rerank_score", 0.0) < min_score
    return format_question(plan) if weak or spans_several_subjects(top) else ""
