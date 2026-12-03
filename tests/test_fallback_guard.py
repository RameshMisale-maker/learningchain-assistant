"""3 Dec fix after the 2 Dec evaluation: when the LLM is configured but fails (Groq 429 daily limit), the extractive
fallback must decline the questions the model would have declined (MS2-MS5, O11) instead of quoting a neighbouring
passage - while answerable and premise questions still get the quoted passage."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.generation.grounding import COUNT_CLAIM_RE, COUNT_QUESTION_RE
from backend.services.chat_service import YEAR_QUESTION_RE, YEAR_RE


def _cand(text):
    from backend.retrieval.hybrid import Candidate
    from ingestion.vector_store import StoredChunk

    c = Candidate(chunk=StoredChunk(id=text[:12], text=text, metadata={"doc_name": "Help"}), kb="products")
    c.rerank_score = 0.95
    return c


SUPPORT = _cand("Contact support by email at support@example.com. Our team replies within one business day.")
FEES = _cand("The verification fee a verifier pays goes to the institution that issued the certificate.")


@pytest.fixture()
def guard():
    from backend.services.chat_service import ChatService

    chat = ChatService.__new__(ChatService)
    chat.settings = SimpleNamespace()
    chat._undocumented_terms = lambda q, a: []          # the corpus-wide check is covered elsewhere
    return chat


def test_two_question_words_missing_from_the_passage_declines(guard):
    assert "24x7" in guard._fallback_unsafe("Does Sapphirus offer a 24x7 phone support line?", [SUPPORT])


def test_a_paraphrase_missing_one_word_is_answered(guard):
    assert guard._fallback_unsafe("Who receives the verification fee that a verifier pays?", [FEES]) == ""


def test_a_premise_question_is_answered_so_the_passage_can_correct_it(guard):
    assert guard._fallback_unsafe("Since LearningChain stores data on AWS, which AWS region is used?", [FEES]) == ""


def test_no_sources_declines(guard):
    assert guard._fallback_unsafe("anything", []) == "no sources"


def test_undocumented_term_declines(guard):
    guard._undocumented_terms = lambda q, a: ["uptime", "sla"]
    assert "uptime" in guard._fallback_unsafe("What uptime SLA does LearningChain guarantee?", [SUPPORT])


@pytest.mark.parametrize("q, year_q", [("In which year was Sapphirus founded?", True),
                                       ("When was the company established?", True),
                                       ("What year did LearningChain launch?", True),
                                       ("When do certificates expire?", False),
                                       ("Which date ranges can the activity graph show?", False)])
def test_year_question_detection(q, year_q):
    assert bool(YEAR_QUESTION_RE.search(q)) is year_q


def test_count_and_year_need_the_value_in_the_answer():
    assert COUNT_QUESTION_RE.search("How many universities currently use LearningChain?")
    assert not COUNT_CLAIM_RE.search("LearningChain issues tamper-proof certificates on the blockchain.")
    assert COUNT_CLAIM_RE.search("More than 40 universities use LearningChain.")
    assert YEAR_RE.search("Sapphirus was founded in 2009.") and not YEAR_RE.search("Founded by engineers.")


def test_rate_limited_llm_declines_a_count_it_cannot_state(workspace, public_user, monkeypatch):
    from backend.generation.llm_client import LLMClient
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    class RateLimited(LLMClient):
        provider, model = "openai", "rate-limited"

        def complete(self, *a, **k):
            raise RuntimeError("429 tokens per day (simulated)")

    chat = ChatService(llm=RateLimited(get_settings()))
    resp = chat.answer("How many universities currently use LearningChain?", public_user, persist=False, history=[])
    assert resp.answer_type == "refusal"
    assert any("extractive fallback declined" in w for w in resp.warnings) or not resp.retrieved


# ------------------------------------------------------------------------------------------------ 3 Dec full run
@pytest.mark.parametrize("q, answer, source, bad", [
    ("How many steps does a verifier complete?", "Verification takes four steps [S1].",
     "Verification follows a four-step process.", []),
    ("In how many ways can an admin approve records?", "There are two ways: bulk and single [S1].",
     "What are the two approval modes? Bulk approval and Single approval.", []),
    ("How many universities use LearningChain?", "40 universities use it [S1].",
     "Courses take 40 hours. Universities trust LearningChain.", ["40 universities"]),
    ("How many universities use LearningChain?", "It lists three universities [S1].",
     "YCMOU, MIT and DY Patil use LearningChain.", ["three universities"]),
])
def test_count_guard_accepts_a_stated_count_in_other_words(q, answer, source, bad):
    from backend.generation.grounding import uncounted_numbers

    assert uncounted_numbers(q, answer, [SimpleNamespace(text=source, metadata={})]) == bad


def test_reasoning_effort_override_applies_only_inside_the_block():
    from backend.generation.llm_client import OpenAIClient, reasoning_effort
    from config.settings import get_settings

    sent = []

    class Completions:
        def create(self, **kw):
            sent.append(kw.get("reasoning_effort"))
            msg = SimpleNamespace(content="ok")
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

    client = OpenAIClient.__new__(OpenAIClient)
    client.settings = SimpleNamespace(**{**vars(get_settings()), "openai_reasoning_effort": "low"})
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    client._complete("m", "s", "u")
    with reasoning_effort("medium"):
        client._complete("m", "s", "u")
    client._complete("m", "s", "u")
    assert sent == ["low", "medium", "low"]
