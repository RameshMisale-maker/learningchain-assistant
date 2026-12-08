"""30 Nov fixes after the 119/132 run: focused correction of wrong assumptions (also "how do I <unsupported thing>"),
no closing summary / empty rows after a comparison table, each part of a two-part question gets its own best page."""
from __future__ import annotations

import json

import pytest

from backend.generation.grounding import tidy_table_answer


# ------------------------------------------------------------------------------------------------ table tidy-up
TABLE = ("| Feature | Product A | Product B |\n|---|---|---|\n"
         "| Storage | Decentralized database [S1] | Centralized database [S2] |\n"
         "| Cost | Not specified (infrastructure) | Expensive IT infrastructure [S2] |\n"
         "| Privacy | Option not to publish [S1] | No mention of privacy controls [S2] |\n")


def test_closing_summary_after_a_table_is_removed():
    answer = TABLE + "\nBoth aim to give quick access, but Product A is far more secure."
    out = tidy_table_answer(answer)
    assert "far more secure" not in out and "| Storage |" in out


def test_rows_without_a_fact_are_removed():
    out = tidy_table_answer(TABLE)
    assert "| Storage |" in out and "Not specified" not in out and "No mention" not in out
    assert out.splitlines()[1].startswith("|---")         # header and divider kept


def test_tagged_or_contact_closing_lines_are_kept():
    for tail in ("Verification is instant [S1].", "For pricing, email info@example.com."):
        assert tail in tidy_table_answer(TABLE + "\n" + tail)


def test_answer_without_a_table_is_unchanged():
    answer = "Step one [S1].\n\nThese steps keep your data safe."
    assert tidy_table_answer(answer) == answer


# ------------------------------------------------------------------------------------------------ how-to trigger
@pytest.mark.parametrize("text, expected", [
    ("How do I upload Word documents to secure them?", True),
    ("how to import an Excel sheet", True),
    ("Steps to revoke a certificate", True),
    ("Does it support Aadhaar-based identity verification?", False),
    ("What is internal printing?", False),
])
def test_how_to_detection(text, expected):
    from backend.routing import intent as convo

    assert convo.asks_how_to(text) is expected


def _llm(settings, calls, correction):
    from backend.generation.llm_client import LLMClient, LLMResult

    class FirstDeclinesLLM(LLMClient):
        provider, model = "openai", "first-declines"

        def complete(self, system, user, max_tokens=None, temperature=None, json_mode=False):
            if "Return ONLY this JSON" in user or "Classify" in user or "clean up user messages" in user:
                return LLMResult(text="{}", model=self.model, provider="openai")
            calls.append(user)
            if len(calls) == 1:
                return LLMResult(text=json.dumps({"reply": settings.insufficient_info_text, "ui_action": "none",
                                                  "conversation_state": "active"}), model=self.model, provider="openai")
            return LLMResult(text=correction, prompt_tokens=10, completion_tokens=5, model=self.model,
                             provider="openai")

    return FirstDeclinesLLM(settings)


def test_how_to_with_an_unsupported_named_thing_is_corrected(workspace, public_user, monkeypatch):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    settings, calls = get_settings(), []
    # a file type no source mentions ("Word" is now in the sources: AQ-040 says the back page accepts PDF only)
    chat = ChatService(llm=_llm(settings, calls, "Only PDF files can be uploaded, not OpenOffice documents [S1]."))
    monkeypatch.setattr(chat, "_insufficient", lambda *a, **k: False)
    monkeypatch.setattr(chat.settings, "grounding_mode", "off")
    resp = chat.answer("How do I upload OpenOffice documents to secure them?", public_user, persist=False, history=[])
    assert len(calls) == 2 and "assumes that something exists or is true" in calls[1]
    assert resp.answer_type == "generated" and "not OpenOffice documents" in resp.answer


def test_none_from_the_correction_keeps_the_decline(workspace, public_user, monkeypatch):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    settings, calls = get_settings(), []
    chat = ChatService(llm=_llm(settings, calls, "NONE"))
    monkeypatch.setattr(chat, "_insufficient", lambda *a, **k: False)
    resp = chat.answer("Which of your offices in Bangalore handles support?", public_user, persist=False, history=[])
    assert len(calls) == 2 and resp.answer_type == "refusal"


# ------------------------------------------------------------------------------------------------ two-part coverage
def test_each_part_gets_its_own_best_page(workspace):
    from types import SimpleNamespace

    from backend.retrieval.hybrid import Candidate
    from backend.services.chat_service import ChatService
    from config.settings import get_settings
    from ingestion.vector_store import StoredChunk

    def cand(cid, section, score):
        c = Candidate(chunk=StoredChunk(id=cid, text=section, metadata={"doc_name": "Help", "section": section}),
                      kb="products")
        c.rerank_score = score
        return c

    recall_a, recall_b, revoke = cand("r1", "Recall", 0.9), cand("r2", "Recall", 0.8), cand("v1", "Revoke", 0.7)
    order = {"Revoking a certificate": [revoke, recall_a], "Recalling a certificate": [recall_a, recall_b]}

    class Reranker:
        def rerank(self, q, cands):
            ids = [c.id for c in order[q]]
            return sorted(cands, key=lambda c: ids.index(c.id) if c.id in ids else 99)

    chat = ChatService.__new__(ChatService)
    chat.settings, chat.reranker = SimpleNamespace(min_rerank_score=get_settings().min_rerank_score), Reranker()
    top = chat._ensure_sub_question_coverage([recall_a, recall_b], [recall_a, recall_b, revoke],
                                             {k: list(v) for k, v in order.items()})
    assert [c.id for c in top][:2] == ["r1", "v1"]


# ------------------------------------------------------------------------------------------------ reactions
@pytest.mark.parametrize("text", ["That is great", "that's very helpful, thanks", "great answer", "Wow, awesome",
                                  "got it", "Makes sense", "You are amazing", "that's perfect thank you"])
def test_a_reaction_to_the_answer_is_small_talk(text):
    from backend.routing import intent as convo

    history = [{"role": "user", "content": "who is your CEO?"},
               {"role": "assistant", "content": "The CEO is named in the sources [S1]."}]
    assert convo.is_acknowledgement(text)
    assert convo.classify_message(text, history, llm=None).intent == convo.SMALL_TALK


@pytest.mark.parametrize("text", ["That is not good", "is that good?", "That is great but how do I revoke?",
                                  "what is great about blockchain", "helpful features of the product"])
def test_questions_with_praise_words_are_not_reactions(text):
    from backend.routing import intent as convo

    assert not convo.is_acknowledgement(text)


def test_that_is_great_after_an_answer_gets_a_friendly_reply(chat, public_user):
    from backend.products import current_product

    history = [{"role": "user", "content": "who is your CEO?"},
               {"role": "assistant", "content": "The CEO is named in the sources [S1]."}]
    resp = chat.answer("That is great", public_user, persist=False, history=history)
    assert resp.answer == current_product().replies.acknowledged
    assert "confirmed information" not in resp.answer
