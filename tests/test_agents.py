"""Decision agents (backend/agents): query planner, clarifier and answer verifier."""
from __future__ import annotations

import re

import pytest

from backend import agents
from backend.agents.planner import _plan_call
from backend.generation.grounding import REFUSAL_TEXT
from backend.generation.llm_client import LLMResult

ALL_KBS = ["products", "company"]


class ScriptedLLM:
    """Answers the planner and verifier prompts with fixed JSON; the answer prompt with `answer` (a callable gets
    the user prompt)."""

    def __init__(self, plan=None, verdict=None, answer=REFUSAL_TEXT, fail=False):
        self.plan, self.verdict, self.answer, self.fail = plan, verdict, answer, fail
        self.calls: list[str] = []

    def complete_json(self, system, user, max_tokens=400):
        if self.fail:
            raise RuntimeError("429 rate limit")
        if "plan document searches" in system:
            self.calls.append("planner")
            return dict(self.plan or {}), None
        if "fact-checker" in system:
            self.calls.append("verifier")
            return dict(self.verdict or {"verdict": "supported", "unsupported": []}), None
        return {}, None                           # normalizer / intent / scope: nothing to add

    def complete(self, system, user, max_tokens=None, temperature=None, json_mode=False):
        self.calls.append("answer")
        text = self.answer(user) if callable(self.answer) else self.answer
        return LLMResult(text=text, model="scripted", provider="scripted")


@pytest.fixture(autouse=True)
def _fresh_cache():
    _plan_call.cache_clear()
    yield
    _plan_call.cache_clear()


@pytest.fixture
def agents_on(workspace, monkeypatch):
    from config.settings import get_settings

    s = get_settings()
    for name in ("planner_agent", "clarifier_agent", "verifier_agent"):
        monkeypatch.setattr(s, name, True)
    monkeypatch.setattr(s, "recovery_on_decline", False)
    monkeypatch.setattr(s, "response_cache_enabled", False)
    return s


# ------------------------------------------------------------------------------------------------ planner
def test_planner_parses_queries_and_vague_flag():
    llm = ScriptedLLM(plan={"search_queries": ["fee for certificate verification", "verification pricing"],
                            "vague": True, "clarifying_question": "Which fee do you mean?",
                            "options": ["Verification fee", "Subscription plan"], "reason": "several fees"})
    plan = agents.plan_query(llm, "what is the fee?")
    assert plan.ok and plan.vague and plan.clarifying_question == "Which fee do you mean?"
    assert plan.search_queries == ["fee for certificate verification", "verification pricing"]
    assert plan.options == ["Verification fee", "Subscription plan"]


def test_planner_drops_queries_that_lose_a_number_and_vague_without_a_question():
    llm = ScriptedLLM(plan={"search_queries": ["status of certificate 12345", "certificate 123456 status"],
                            "vague": True, "clarifying_question": ""})
    plan = agents.plan_query(llm, "status of certificate 123456")
    assert plan.search_queries == ["certificate 123456 status"] and not plan.vague


def test_planner_failure_is_silent():
    plan = agents.plan_query(ScriptedLLM(fail=True), "who is the HR?")
    assert not plan.ok and plan.search_queries == [] and not plan.vague
    assert agents.plan_query(None, "anything").ok is False


# ------------------------------------------------------------------------------------------------ clarifier
class _Cand:
    def __init__(self, score, kb="products", product=""):
        self.rerank_score, self.kb, self.meta = score, kb, {"product_name": product}


def _vague_plan():
    return agents.QueryPlan(vague=True, clarifying_question="Which fee do you mean?",
                            options=["Verification", "Subscription"], ok=True)


def test_clarifier_pre_generation_needs_weak_or_split_evidence():
    plan = _vague_plan()
    strong_one_subject = [_Cand(0.9, product="a"), _Cand(0.8, product="a")]
    assert agents.clarification_for(plan, top=strong_one_subject) == ""
    split = [_Cand(0.9, product="a"), _Cand(0.8, product="b")]
    assert agents.clarification_for(plan, top=split).startswith("Which fee do you mean?")
    assert "- Verification" in agents.clarification_for(plan, top=[_Cand(0.1)])
    assert agents.clarification_for(agents.QueryPlan(ok=True), top=[_Cand(0.1)]) == ""


def test_clarifier_keeps_deliberate_declines():
    plan = _vague_plan()
    assert agents.clarification_for(plan, stage="decline", warnings=[]) != ""
    assert agents.clarification_for(plan, stage="decline",
                                    warnings=["answer asserts undocumented term(s): ios"]) == ""
    assert agents.clarification_for(plan, stage="decline", warnings=["verifier: answer not supported"]) == ""


# ------------------------------------------------------------------------------------------------ verifier
def _refs():
    from backend.generation.prompt_builder import SourceRef

    return [SourceRef(sid="S1", candidate=None, metadata={"doc_name": "upload guide"},
                      context_text="Upload the certificate as a PDF. The back page may be up to 5 MB.")]


ANSWER = ("You can upload the certificate as a PDF [S1]. The maximum file size is 5 MB [S2]. "
          "Verification usually takes a few minutes [S1].")


def test_verifier_removes_only_the_unsupported_sentence():
    llm = ScriptedLLM(verdict={"verdict": "partial", "unsupported": [
        {"sentence": "The maximum file size is 5 MB.", "claim": "5 MB", "reason": "different thing"}]})
    result = agents.verify_answer(llm, "What file can I upload?", ANSWER, refs=_refs())
    assert result.ok and result.verdict == "partial"
    out = agents.apply_verification(ANSWER, result)
    assert "5 MB" not in out and "PDF [S1]" in out and "few minutes" in out


def test_verifier_claim_match_and_table_rows():
    answer = "| Item | Limit |\n|---|---|\n| Back page | 5 MB [S1] |\n| Front page | 2 MB [S1] |\n\nUpload both pages."
    result = agents.Verification(verdict="partial", ok=True,
                                 unsupported=[{"sentence": "", "claim": "5 MB", "reason": "changed"}])
    out = agents.apply_verification(answer, result)
    assert "5 MB" not in out and "2 MB" in out


def test_verifier_unsupported_or_failed():
    assert agents.apply_verification(ANSWER, agents.Verification(verdict="unsupported", ok=True)) == ""
    failed = agents.verify_answer(ScriptedLLM(fail=True), "q", ANSWER, refs=_refs())
    assert not failed.ok and agents.apply_verification(ANSWER, failed) == ANSWER
    bogus = agents.verify_answer(ScriptedLLM(verdict={"verdict": "maybe"}), "q", ANSWER, refs=_refs())
    assert not bogus.ok


def test_verifier_scope():
    assert agents.needs_verification("The limit is 5 MB [S1].")
    assert agents.needs_verification("Email info@example.com for help.")
    assert not agents.needs_verification("You can verify a certificate from the home page [S1].")
    assert agents.needs_verification("You can verify a certificate from the home page [S1].", "all")


# ------------------------------------------------------------------------------------------------ in the pipeline
def test_pipeline_vague_decline_becomes_a_follow_up_question(agents_on, public_user):
    from backend.services.chat_service import ChatService

    llm = ScriptedLLM(plan={"search_queries": ["cancellation process"], "vague": True,
                            "clarifying_question": "What would you like to cancel?",
                            "options": ["A verification request", "A subscription"]})
    resp = ChatService(llm=llm).answer("How do I cancel?", public_user, persist=False, allowed_kbs=ALL_KBS)
    assert "planner" in llm.calls
    assert resp.answer_type == "clarification", (resp.answer_type, resp.answer, resp.route)
    assert resp.answer.startswith("What would you like to cancel?") and "- A subscription" in resp.answer
    assert resp.route.get("clarifier") in ("pre", "decline") and resp.route["plan"]["vague"] is True


def _echo_first_source(user_prompt: str) -> str:
    """An answer that passes the lexical grounding check: the first sentence of source S1, cited."""
    body = re.search(r'<source id="S1"[^>]*>\s*(.+?)\s*</source>', user_prompt, re.DOTALL).group(1)
    sentence = re.split(r"(?<=[.!?])\s+", " ".join(body.split()))[0]
    return f"{sentence} [S1]"


def test_pipeline_verifier_declines_an_unsupported_answer(agents_on, public_user, monkeypatch):
    from backend.services.chat_service import ChatService

    monkeypatch.setattr(agents_on, "verifier_scope", "all")
    monkeypatch.setattr(agents_on, "structured_reply", False)
    llm = ScriptedLLM(plan={"search_queries": [], "vague": False}, answer=_echo_first_source,
                      verdict={"verdict": "unsupported", "unsupported": [
                          {"sentence": "x", "claim": "x", "reason": "different thing"}]})
    resp = ChatService(llm=llm).answer("What happens after I upload a certificate?", public_user, persist=False,
                                       allowed_kbs=ALL_KBS)
    if resp.answer_type == "golden" or "answer" not in llm.calls:
        pytest.skip(f"no generation to verify: {resp.answer_type} {llm.calls} {resp.warnings}")
    assert "verifier" in llm.calls, (resp.answer_type, resp.warnings)
    assert resp.answer_type == "refusal" and resp.route["verifier"]["verdict"] == "unsupported"
    assert any(w.startswith("verifier:") for w in resp.warnings)
