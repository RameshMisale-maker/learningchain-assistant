"""8 Dec fixes from the 4 Dec live test: (1) more wordings of a wrong-assumption question are recognised, (2) a
correction that the fallback model answered NONE is retried once on the primary model, (3) a two-part question is not
answered with an approved answer that covers only one part."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.routing.intent import has_premise


# ------------------------------------------------------------------------------------------------ 1. premise wording
@pytest.mark.parametrize("text", ["What does the Sapphirus office in Bangalore do?",
                                  "Which of Sapphirus's offices in Bangalore handles LearningChain support?",
                                  "Is your Chennai office open on Saturday?", "What does your branch at Kochi do?",
                                  "Since it stores data on AWS, is it secure?"])
def test_wrong_assumption_wordings_are_recognised(text):
    assert has_premise(text)


@pytest.mark.parametrize("text", ["Where is the head office?", "Where are your offices?", "What are the office timings?",
                                  "How do I contact the Hyderabad office?", "Does Sapphirus have an office in Pune?",
                                  "How do I verify a certificate?"])
def test_plain_questions_are_not_taken_for_assumptions(text):
    assert not has_premise(text)


# ------------------------------------------------------------------------------------------------ 2. correction retry
def _refs():
    from backend.generation.prompt_builder import SourceRef
    from backend.retrieval.hybrid import Candidate
    from ingestion.vector_store import StoredChunk

    chunk = StoredChunk(id="offices", text="Offices: Hyderabad (head office), Pune and Atlanta.",
                        metadata={"doc_name": "Contact and Offices"})
    return [SourceRef(sid="S1", candidate=Candidate(chunk=chunk, kb="company"), metadata={"doc_name": "Contact and Offices"})]


class _LLM:
    model = "gpt-oss-120b"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def complete(self, system, user, max_tokens=None):
        self.calls += 1
        text, model = self.replies.pop(0)
        return SimpleNamespace(text=text, model=model, prompt_tokens=10, completion_tokens=5)

    def primary_wait_seconds(self):
        return 0.0


def _service(llm):
    from backend.services.chat_service import ChatService

    chat = ChatService.__new__(ChatService)
    chat.llm = llm
    return chat


def _result():
    return SimpleNamespace(prompt_tokens=0, completion_tokens=0)


def test_a_none_from_the_fallback_model_is_retried_on_the_primary():
    llm = _LLM([("NONE", "gpt-oss-20b"), ("Offices are in Hyderabad, Pune and Atlanta [S1] - Bangalore is not among them.",
                                          "gpt-oss-120b")])
    text = _service(llm)._correct_assumption("What does the office in Bangalore do?", _refs(), ["bangalore"], _result())
    assert llm.calls == 2 and "Bangalore is not among them" in text


def test_a_none_from_the_primary_model_is_final():
    llm = _LLM([("NONE", "gpt-oss-120b")])
    assert _service(llm)._correct_assumption("What does the office in Bangalore do?", _refs(), ["bangalore"],
                                             _result()) == ""
    assert llm.calls == 1


def test_no_retry_when_the_primary_is_cooling_down_for_long():
    llm = _LLM([("NONE", "gpt-oss-20b")])
    llm.primary_wait_seconds = lambda: 60.0
    assert _service(llm)._correct_assumption("What does the office in Bangalore do?", _refs(), ["bangalore"],
                                             _result()) == ""
    assert llm.calls == 1


# ------------------------------------------------------------------------------------------------ 3. two-part question
def test_a_two_part_question_is_not_answered_with_a_one_part_approved_answer(chat, public_user):
    single = chat.answer("Who can use LearningChain?", public_user, persist=False)
    double = chat.answer("What is LearningChain and who can use it?", public_user, persist=False)
    if single.answer_type == "golden_direct" and double.route.get("partial_golden"):
        assert double.answer_type != "golden_direct"
    assert not (double.answer_type == "golden_direct" and double.route.get("partial_golden"))


def test_an_exact_approved_question_is_still_answered_directly(chat, public_user):
    resp = chat.answer("How do I reset my password?", public_user, persist=False)
    assert resp.answer_type == "golden_direct"


# ------------------------------------------------------------------------------------------------ 4. "yes" to undocumented
def _yes_guard(unknown):
    from backend.services.chat_service import ChatService

    chat = ChatService.__new__(ChatService)
    chat._undocumented_terms = lambda q, a: unknown
    return chat


def test_yes_to_a_question_about_something_undocumented_is_caught():
    chat = _yes_guard(["ios"])
    q = "Does LearningChain have an iOS mobile app?"
    assert chat._yes_to_undocumented(q, q, "Yes, LearningChain offers a mobile app for students. [S1]")


def test_yes_is_fine_when_everything_asked_is_documented():
    chat = _yes_guard([])
    q = "Does LearningChain have a mobile app?"
    assert not chat._yes_to_undocumented(q, q, "Yes, there is a mobile app [S1].")


def test_only_yes_no_questions_and_yes_answers_are_checked():
    chat = _yes_guard(["ios"])
    assert not chat._yes_to_undocumented("Which apps exist?", "Which apps exist?", "Yes, a mobile app [S1].")
    q = "Does LearningChain have an iOS mobile app?"
    assert not chat._yes_to_undocumented(q, q, "There is a mobile app; the sources do not name iOS [S1].")


# ------------------------------------------------------------------------------------------------ 5. office existence
OFFICES = SimpleNamespace(office_locations=["Hyderabad (head office)", "Pune", "Atlanta, USA"],
                          office_place_names=["Kondapur", "India", "USA"])


@pytest.fixture()
def offices(monkeypatch):
    import backend.services.chat_service as cs
    monkeypatch.setattr(cs, "current_product", lambda: OFFICES)
    monkeypatch.setattr(cs, "_replies", lambda: SimpleNamespace(
        no_office="No - we don't have an office in {place}. Our offices are in {offices}."))
    return cs.ChatService


@pytest.mark.parametrize("text, place", [("do we have office in bangalore?", "Bangalore"),
                                         ("Is there a branch in the city of Chennai?", "Chennai"),
                                         ("Does the company have a presence in Dubai?", "Dubai")])
def test_no_office_there_gets_a_confident_no_with_the_office_list(offices, text, place):
    reply = offices._office_answer(text)
    assert reply.startswith(f"No - we don't have an office in {place}.")
    assert "Hyderabad (head office), Pune and Atlanta, USA" in reply


@pytest.mark.parametrize("text", ["Does it have an office in Pune?", "Do you have an office in India?",
                                  "Is there an office in Kondapur?", "Do you have offices in Hyderabad and Pune?",
                                  "Where are your offices?", "Do you offer blockchain services?"])
def test_known_places_and_other_questions_use_the_normal_pipeline(offices, text):
    assert offices._office_answer(text) == ""


def test_the_feature_is_off_when_the_product_lists_no_offices(monkeypatch):
    import backend.services.chat_service as cs
    monkeypatch.setattr(cs, "current_product", lambda: SimpleNamespace(office_locations=[], office_place_names=[]))
    assert cs.ChatService._office_answer("Do we have an office in Bangalore?") == ""
