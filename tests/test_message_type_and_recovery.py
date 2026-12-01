"""Message type from the clean-up call (reaction, opinion, follow-up, complaint, small talk) for short messages the
rules cannot place, and one recovery step (a rewritten search) before a plain decline."""
from __future__ import annotations

import json

import pytest

from backend.routing import intent as convo

HISTORY = [{"role": "user", "content": "who is your CEO?"},
           {"role": "assistant", "content": "The CEO is named in the sources [S1]."}]


# ------------------------------------------------------------------------------------------------ when to ask
@pytest.mark.parametrize("text, expected", [
    ("perfect, exactly what I needed", True),           # "what" inside a clause is not a question
    ("that's exactly what I needed", True),
    ("great work everyone", False),                      # nothing addressed to anyone: no extra call
    ("you are not helping me at all", True),
    ("I think it will have many problems", True),
    ("hmm ok I see", True),
    ("revoke certificate", False),                       # bare keyword search: no extra call
    ("How do I revoke a certificate", False),            # a question word
    ("that is great but how do I revoke", False),
    ("Is it secure", False),
    ("what about students?", False),
])
def test_needs_message_type(text, expected):
    assert convo.needs_message_type(text) is expected


# ------------------------------------------------------------------------------------------------ label -> route
def _default():
    return convo.MessageIntent(convo.KNOWLEDGE, reason=convo.DEFAULT_KNOWLEDGE_REASON)


def test_reaction_after_an_answer_gets_the_acknowledgement():
    from backend.products import current_product

    m = convo.apply_message_type(_default(), "reaction", "that's exactly what I needed", HISTORY)
    assert m.intent == convo.SMALL_TALK and m.reply == current_product().replies.acknowledged and m.method == "llm"


def test_complaint_needs_a_negative_word():
    m = convo.apply_message_type(_default(), "complaint", "you are not helping me", HISTORY)
    assert m.intent == convo.FRUSTRATION and m.reply
    kept = convo.apply_message_type(_default(), "complaint", "you are amazing", HISTORY)
    assert kept.intent == convo.KNOWLEDGE


def test_follow_up_needs_history_and_opinion_stays_a_question():
    assert convo.apply_message_type(_default(), "follow_up", "and the second one", []).intent == convo.KNOWLEDGE
    assert convo.apply_message_type(_default(), "follow_up", "and the second one", HISTORY).intent == convo.FOLLOW_UP
    op = convo.apply_message_type(_default(), "opinion", "I think it will have many problems", HISTORY)
    assert op.intent == convo.KNOWLEDGE and op.method == "llm"


def test_rule_decisions_are_never_overridden():
    greeting = convo.MessageIntent(convo.GREETING, reason="greeting")
    assert convo.apply_message_type(greeting, "complaint", "hi", HISTORY) is greeting
    follow = convo.MessageIntent(convo.KNOWLEDGE, reason="opinion question (alternatives)")
    assert convo.apply_message_type(follow, "reaction", "any alternative", HISTORY) is follow


def test_clean_up_result_carries_the_message_type():
    from backend.routing.normalize import llm_clean

    class LLM:
        def complete_json(self, system, user, max_tokens=400):
            return {"corrected": "that's exactly what I needed", "scope": "GREETING", "search_queries": [],
                    "message_type": "Reaction", "opinion_kind": "none"}, None

    out = llm_clean("that's exactly what I needed", LLM(), "(none)")
    assert out["message_type"] == "reaction" and out["opinion_kind"] == ""


# ------------------------------------------------------------------------------------------------ end to end
class ScriptedLLM:
    """Clean-up, answer, recovery and correction calls told apart by their system prompt."""

    def __init__(self, settings, clean=None, answers=(), recovery=""):
        from backend.generation.llm_client import LLMClient

        self.calls: list[str] = []
        outer = self

        class _LLM(LLMClient):
            provider, model = "openai", "scripted"

            def complete(self, system, user, max_tokens=None, temperature=None, json_mode=False):
                from backend.generation.llm_client import LLMResult

                if system.startswith("You normalize"):
                    outer.calls.append("clean")
                    text = json.dumps(clean or {})
                elif system.startswith("You rewrite"):
                    outer.calls.append("recovery")
                    text = json.dumps({"search_query": recovery})
                elif system.startswith("You correct"):
                    outer.calls.append("correction")
                    text = "NONE"
                elif "Return ONLY this JSON" in user or "Classify" in user:
                    text = "{}"
                else:
                    outer.calls.append("answer")
                    i = sum(c == "answer" for c in outer.calls) - 1
                    reply = answers[min(i, len(answers) - 1)] if answers else settings.insufficient_info_text
                    text = json.dumps({"reply": reply, "ui_action": "none", "conversation_state": "active"})
                return LLMResult(text=text, prompt_tokens=10, completion_tokens=5, model=self.model,
                                 provider="openai")

        self.llm = _LLM(settings)


def test_a_reaction_is_answered_without_searching(workspace, public_user):
    from backend.products import current_product
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    s = get_settings()
    scripted = ScriptedLLM(s, clean={"corrected": "that's exactly what I needed", "scope": "GREETING",
                                     "message_type": "reaction"})
    chat = ChatService(llm=scripted.llm)
    resp = chat.answer("that's exactly what I needed", public_user, persist=False, history=HISTORY)
    assert resp.answer == current_product().replies.acknowledged
    assert scripted.calls == ["clean"]                     # one small call, no search, no answer call


def test_a_decline_is_recovered_by_a_second_search(workspace, public_user, monkeypatch):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    s = get_settings()
    scripted = ScriptedLLM(s, answers=["To revoke a certificate, open Reports [S1]."],
                           recovery="revoke certificate steps")
    chat = ChatService(llm=scripted.llm)
    # the first search finds nothing usable; the rewritten one does
    monkeypatch.setattr(chat, "_insufficient", lambda query, *a, **k: "revoke" not in query.lower())
    monkeypatch.setattr(chat.settings, "grounding_mode", "off")
    resp = chat.answer("How can I cancel an issued credential", public_user, persist=False, history=[])
    assert scripted.calls.count("recovery") == 1 and scripted.calls.count("answer") == 1
    assert resp.answer_type == "generated" and "revoke" in resp.answer.lower()
    assert any(w.startswith("recovered by a second search") for w in resp.warnings)


def test_no_better_search_keeps_the_decline(workspace, public_user, monkeypatch):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    s = get_settings()
    scripted = ScriptedLLM(s, recovery="")
    chat = ChatService(llm=scripted.llm)
    monkeypatch.setattr(chat, "_insufficient", lambda *a, **k: False)
    resp = chat.answer("How can I cancel an issued credential", public_user, persist=False, history=[])
    assert resp.answer_type == "refusal" and resp.route.get("recovery") == "no better search"
    assert scripted.calls.count("answer") <= 1 and scripted.calls.count("recovery") == 1


def test_recovery_can_be_switched_off(workspace, public_user, monkeypatch):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    s = get_settings()
    scripted = ScriptedLLM(s, recovery="revoke certificate steps")
    chat = ChatService(llm=scripted.llm)
    monkeypatch.setattr(chat, "_insufficient", lambda *a, **k: False)
    monkeypatch.setattr(chat.settings, "recovery_on_decline", False)
    chat.answer("How can I cancel an issued credential", public_user, persist=False, history=[])
    assert "recovery" not in scripted.calls


def test_deliberate_declines_are_not_recovered():
    from backend.services.chat_service import ChatResponse, ChatService

    svc = ChatService.__new__(ChatService)
    from types import SimpleNamespace

    svc.settings, svc.llm = SimpleNamespace(recovery_on_decline=True), object()
    base = dict(answer="x", session_id="s", message_id=None, answer_type="refusal")
    assert svc._should_recover(ChatResponse(**base, route={}, warnings=[]))
    assert not svc._should_recover(ChatResponse(**base, route={"refusal_kind": "alternatives"}, warnings=[]))
    assert not svc._should_recover(ChatResponse(**base, route={}, warnings=["answer asserts undocumented term(s): ios"]))
    assert not svc._should_recover(ChatResponse(**{**base, "answer_type": "generated"}, route={}, warnings=[]))


def test_a_question_about_something_no_document_mentions_is_not_recovered(workspace):
    from backend.services.chat_service import ChatResponse, ChatService

    chat = ChatService(llm=None)
    chat.llm = object()                    # recovery needs a model; it is never called here
    resp = ChatResponse(answer="x", session_id="s", message_id=None, answer_type="refusal", route={}, warnings=[])
    assert not chat._should_recover(resp, "Does it have an iOS app?")
    assert chat._should_recover(resp, "How can I cancel an issued credential")


# ------------------------------------------------------------------------------------------------ 1 Dec run fixes
@pytest.mark.parametrize("question", ["Does LearningChain support Aadhaar-based identity verification?",
                                      "How many universities currently use LearningChain?",
                                      "Is there a free trial?", "Hi, can I pay by card?"])
def test_yes_no_and_count_questions_are_not_recovered(question):
    from types import SimpleNamespace

    from backend.services.chat_service import ChatResponse, ChatService

    svc = ChatService.__new__(ChatService)
    svc.settings, svc.llm = SimpleNamespace(recovery_on_decline=True), object()
    resp = ChatResponse(answer="x", session_id="s", message_id=None, answer_type="refusal", route={}, warnings=[])
    assert not svc._should_recover(resp, question)


def test_a_count_written_as_a_word_is_caught():
    from backend.generation.grounding import uncounted_numbers
    from tests.test_answer_quality_1127 import _ref

    q = "How many universities currently use it?"
    assert uncounted_numbers(q, "It is used by **three** universities: A, B and C [S1].", [_ref("Used by A, B and C.")])
    assert not uncounted_numbers(q, "It is used by three universities [S1].", [_ref("used by three universities")])
