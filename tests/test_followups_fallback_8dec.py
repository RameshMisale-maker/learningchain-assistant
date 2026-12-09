"""8 Dec (night): subjectless follow-ups ("how many are named?"), a real word typed for a product word
("certificate insurance modes"), and better behaviour when the LLM fails (daily limit) on a well-matched question."""
from __future__ import annotations

import pytest

from backend.routing import intent as convo

HISTORY = [{"role": "user", "content": "Which institutions use the product?"},
           {"role": "assistant", "content": "Used by University A and by University B and C.", "answer_type": "generated"}]


@pytest.mark.parametrize("text", ["how many are named?", "which one uses API integration?", "how many are there?",
                                  "which ones are free?", "who else?"])
def test_subjectless_question_after_an_answer_is_a_follow_up(text):
    assert convo.is_subjectless_follow_up(text)
    msg = convo.classify_message(text, HISTORY)
    assert msg.intent == convo.FOLLOW_UP and msg.uses_history


@pytest.mark.parametrize("text", ["How many universities use it?", "how many modes are there",
                                  "Which institutions use the product, how many are named?"])
def test_question_with_its_own_subject_is_not_subjectless(text):
    assert not convo.is_subjectless_follow_up(text)


def test_subjectless_question_without_history_is_a_normal_question():
    assert convo.classify_message("how many are there?", []).intent != convo.FOLLOW_UP


def test_phrase_fixes_correct_a_real_word_only_in_its_phrase():
    from backend.products.context import use_product
    from backend.routing.normalize import fuzzy_normalize

    with use_product("learningchain"):
        fixed, fixes = fuzzy_normalize("List the certificate insurance modes")
        assert fixed == "List the certificate issuance modes"
        assert ("certificate insurance", "certificate issuance") in fixes
        assert fuzzy_normalize("Is my data covered by insurance?")[0] == "Is my data covered by insurance?"


def _cand(cid, text, score=0.9):
    from backend.retrieval.hybrid import Candidate
    from ingestion.vector_store import StoredChunk

    c = Candidate(chunk=StoredChunk(id=cid, text=text, metadata={"doc_name": "FAQ"}), kb="products")
    c.rerank_score = score
    return c


def test_fallback_check_ignores_instruction_words_and_splits_hyphenated_words():
    from backend.services.chat_service import ChatService

    chat = ChatService.__new__(ChatService)
    chat._undocumented_terms = lambda *a: []
    top = [_cand("a", "Certificate modes: Pre-Printed, Customer Supplied, Digital issuance.")]
    q = "List the certificate modes, and tell me how many of them involve a pre-printed template"
    assert chat._fallback_unsafe(q, top) == "" or "template" in chat._fallback_unsafe(q, top)
    assert "list" not in chat._fallback_unsafe(q, top) and "pre-printed" not in chat._fallback_unsafe(q, top)
    # an undocumented topic is still declined
    assert chat._fallback_unsafe("Does it offer an uptime SLA guarantee?", top).startswith("not in the sources")


# ------------------------------------------------------------------------------------------------ listed counts
@pytest.mark.parametrize("q, listed", [
    ("Which institution use learningchain, how many are named?", True),
    ("How many institutions are listed in the presentation?", True),
    ("List the certificate issuance modes, and tell me how many of them involve a pre-printed template", True),
    ("How many universities use LearningChain?", False),
    ("How many steps are there?", False),
])
def test_count_of_named_items_is_allowed(q, listed):
    from backend.generation.grounding import asks_listed_count, uncounted_numbers
    from backend.generation.prompt_builder import SourceRef
    from backend.retrieval.hybrid import Candidate
    from ingestion.vector_store import StoredChunk

    assert asks_listed_count(q) is listed
    cand = Candidate(chunk=StoredChunk(id="s", text="Used by University A, and by B and C.", metadata={}), kb="products")
    ref = SourceRef(sid="S1", candidate=cand, metadata={})
    bad = uncounted_numbers(q, "Three universities are named: A, B and C [S1].", [ref])
    assert (bad == []) is listed           # a total the sources never state is still rejected


@pytest.mark.parametrize("q", ["Which institutions use the product,and how many are named?",
                               "Which institutions use the product,how many are named?",
                               "Which institutions use the product, and how many are named?"])
def test_two_part_question_without_a_space_after_the_comma(q):
    from backend.routing.decompose import heuristic_split, is_multi_part

    assert is_multi_part(q)
    assert heuristic_split(q) == ["Which institutions use the product?", "How many are named?"]


# ------------------------------------------------------------------------------------------------ "IT" acronym
def test_it_acronym_is_not_a_pronoun_that_refers_back():
    from backend.routing.router import refers_back

    history = [{"role": "user", "content": "What does certificate mean?"},
               {"role": "assistant", "content": "A certificate is an official document.", "answer_type": "general"}]
    assert not refers_back("Acme is IT or non IT?")
    assert convo.classify_message("Acme is IT or non IT?", history).intent != convo.FOLLOW_UP
    assert refers_back("is it secure?") and refers_back("IS IT SECURE?")      # all capitals: still the pronoun
    assert convo.classify_message("is it secure?", history).intent == convo.FOLLOW_UP


def test_it_acronym_is_expanded_for_search_only_when_written_in_capitals():
    from backend.products.context import use_product
    from backend.routing.normalize import fuzzy_normalize

    with use_product("sapphirus"):
        assert fuzzy_normalize("Is Acme an IT company?")[0] == "Is Acme an IT (information technology) company?"
        assert fuzzy_normalize("is it secure?")[0] == "is it secure?"
        assert fuzzy_normalize("IS IT SECURE?")[0] == "IS IT SECURE?"


# ------------------------------------------------------------------------------------------------ role abbreviations
def test_role_abbreviations_are_expanded_but_hr_policy_stays_excluded():
    from backend.products.context import use_product
    from backend.routing.normalize import fuzzy_normalize

    with use_product("sapphirus"):
        assert fuzzy_normalize("who is the HR of Acme?")[0] == "who is the HR (human resources) of Acme?"
        assert fuzzy_normalize("who is the cto")[0] == "who is the CTO (chief technology officer)"
        assert fuzzy_normalize("What is the HR policy?")[0] == "What is the HR policy?"     # excluded topic kept
        assert fuzzy_normalize("Who is the CEO (chief executive officer)?")[0] == \
            "Who is the CEO (chief executive officer)?"                                     # not expanded twice


# ------------------------------------------------------------------------------------------------ implied subject
def test_question_without_a_company_is_reranked_with_the_company_named():
    from types import SimpleNamespace
    from backend.products.context import use_product
    from backend.services.chat_service import ChatService

    svc = ChatService.__new__(ChatService)
    svc.settings = SimpleNamespace(min_rerank_score=0.15)
    route = SimpleNamespace(entities=[], intent="kb_query")
    weak, strong = [SimpleNamespace(rerank_score=0.02)], [SimpleNamespace(rerank_score=0.9)]
    with use_product("sapphirus"):
        from backend.products import current_product
        company = current_product().display_name
        assert svc._with_implied_subject("who is the HR?", route, weak) == f"who is the HR of {company}?"
        assert svc._with_implied_subject("who is the HR?", route, strong) == ""            # already found
        assert svc._with_implied_subject(f"who is the HR of {company}?", route, weak) == ""  # company named
        assert svc._with_implied_subject("who is the HR?", SimpleNamespace(entities=["X"], intent="kb_query"),
                                         weak) == ""
