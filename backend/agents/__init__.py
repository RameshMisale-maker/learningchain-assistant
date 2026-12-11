"""Decision agents around answer generation.

- planner:    before retrieval - search queries in the documentation's words, implied subject, "is it vague?"
- clarifier:  asks one follow-up question instead of guessing or declining when the question is vague
- verifier:   after generation - checks every specific fact of the answer against the sources

Each agent is one small LLM call (the clarifier makes none: it uses the planner's result), is switched by its own
setting, and never raises: on any failure the pipeline continues exactly as without it.
"""
from backend.agents.clarifier import clarification_for, spans_several_subjects
from backend.agents.planner import QueryPlan, plan_query
from backend.agents.verifier import Verification, apply_verification, needs_verification, verify_answer

__all__ = ["QueryPlan", "plan_query", "clarification_for", "spans_several_subjects", "Verification",
           "verify_answer", "apply_verification", "needs_verification"]
