"""General concept questions of the product's field ("What is a smart contract?") that the documentation does not
answer get a short, labelled general explanation instead of a decline - never facts about the company / product."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.generation.llm_client import LLMClient, LLMResult
from backend.routing import intent as convo


@pytest.fixture(autouse=True)
def _general_answers_on(monkeypatch):
    """The labelled general explanations are off by default since 11 Dec (GENERAL_ANSWERS); these tests switch
    them on."""
    from config.settings import get_settings

    monkeypatch.setattr(get_settings(), "general_answers", True)


@pytest.mark.parametrize("q, concept", [
    ("What is a smart contract?", "smart contract"),
    ("How does blockchain work?", "blockchain"),
    ("What are the benefits of cloud computing?", "cloud computing"),
    ("explain hashing", "hashing"),
    ("What are digital certificates?", "digital certificate"),
    ("Is blockchain secure?", "blockchain"),
])
def test_general_concept_questions(q, concept):
    from backend.products.context import use_product
    with use_product("sapphirus"):
        assert convo.general_concept(q) == concept


@pytest.mark.parametrize("q", [
    "What is Sapphirus?", "What is your blockchain platform?", "How do I upload a certificate?",
    "What is the capital of France?", "What is cricket?", "What is the price of a certificate?",
    "How does LearningChain verify certificates?", "Can I revoke my certificate?",
])
def test_company_product_and_unrelated_questions_are_not_general(q):
    from backend.products.context import use_product
    with use_product("sapphirus"):
        assert convo.general_concept(q) == ""


class Scripted(LLMClient):
    provider, model = "openai", "scripted"

    def __init__(self, settings, general_text: str):
        super().__init__(settings)
        self.general_text = general_text

    def complete(self, system, user, max_tokens=None, temperature=None, json_mode=False):
        if "general technology concepts" in system:
            return LLMResult(text=self.general_text, prompt_tokens=5, completion_tokens=5, model="scripted",
                             provider="openai")
        text = "I don't have confirmed information on that."
        if json_mode:
            text = '{"reply": "I don\'t have confirmed information on that.", "ui_action": "none"}'
        return LLMResult(text=text, prompt_tokens=5, completion_tokens=5, model="scripted", provider="openai")

    def complete_json(self, *a, **k):
        raise RuntimeError("no clean-up call in this test")


def _service(text):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    chat = ChatService.__new__(ChatService)
    chat.settings, chat.llm = get_settings(), Scripted(get_settings(), text)
    return chat


GOOD = "A smart contract is a program on a blockchain that runs automatically when agreed conditions are met."


def test_general_response_is_labelled_and_lists_documented_topics():
    from backend.products.context import use_product

    with use_product("learningchain"):
        resp = _service(GOOD)._general_response("What is a smart contract?", "smart contract", {"route": {}, "session_id": "s", "message_id": None},
                                                related=["How do I verify a certificate"])
    assert resp.answer_type == "general" and resp.answer.startswith("A smart contract is")
    assert "_General information - not from Sapphirus documentation._" in resp.answer
    assert "- How do I verify a certificate" in resp.answer and not resp.citations
    assert resp.route["general_concept"] == "smart contract"


@pytest.mark.parametrize("bad", [
    "NONE",
    "Sapphirus offers smart contracts on its LearningChain platform.",
    "We build smart contracts for our clients.",
    "See https://example.com for details on smart contracts.",
    "Call +91 98765 43210 to learn about smart contracts.",
])
def test_general_response_rejects_company_claims_contacts_and_none(bad):
    from backend.products.context import use_product

    with use_product("learningchain"):
        assert _service(bad)._general_response("What is a smart contract?", "smart contract", {"route": {}, "session_id": "s", "message_id": None}) is None


def test_no_general_answer_without_an_llm_or_when_switched_off(monkeypatch):
    from backend.products.context import use_product

    chat = _service(GOOD)
    with use_product("sapphirus"):
        assert chat._general_concept("What is a smart contract?") == "smart contract"
        chat.settings = SimpleNamespace(general_answers=False)
        assert chat._general_concept("What is a smart contract?") == ""
        chat.settings, chat.llm = SimpleNamespace(general_answers=True), None
        assert chat._general_concept("What is a smart contract?") == ""


def test_general_question_without_documentation_gets_general_answer(workspace, public_user):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    chat = ChatService(llm=Scripted(get_settings(), GOOD))
    resp = chat.answer("What is a smart contract?", public_user, persist=False, history=[])
    assert resp.answer_type in ("general", "golden_direct", "golden_semantic", "generated")
    if resp.answer_type == "general":
        assert "General information" in resp.answer
    # a company fact question never gets a general answer
    resp = chat.answer("What is the capital of France?", public_user, persist=False, history=[])
    assert resp.answer_type != "general"


# ------------------------------------------------------------------------------------------------ false-decline eval
def test_false_decline_dataset_loads_and_summary_scores_both_directions():
    from backend.evaluation.run_false_decline import load_cases, summarize

    cases = load_cases()
    kinds = {c["kind"] for c in cases}
    assert {"general_concept", "reworded", "follow_up", "out_of_domain"} <= kinds
    assert all(len(c["turn_list"]) == len(c["expect_list"]) for c in cases)

    rows = [{"kind": "general_concept", "expect": "answer", "declined": False, "answer_type": "general",
             "llm_fallback": False},
            {"kind": "general_concept", "expect": "answer", "declined": True, "answer_type": "refusal",
             "llm_fallback": True},
            {"kind": "out_of_domain", "expect": "decline", "declined": True, "answer_type": "out_of_scope",
             "llm_fallback": False}]
    s = summarize(rows)
    assert s["overall"]["false_decline_rate"] == 0.5 and s["overall"]["false_answer_rate"] == 0.0
    assert s["overall"]["general_answers"] == 1 and not s["valid"]       # 1/3 turns used the no-LLM fallback


# ------------------------------------------------------------------------------------------------ website / counts
@pytest.mark.parametrize("q, expected", [
    ("give me the sapphirus website link", ["Sapphirus"]),
    ("LearningChain URL", ["LearningChain"]),
    ("what is your website?", []),
    ("How do I log in on the website?", None),
    ("links to third-party websites", None),
    ("Our website terms of use", None),
    ("what is a website?", None),
])
def test_website_requests(q, expected):
    from backend.products.context import use_product
    with use_product("sapphirus"):
        assert convo.website_names(q) == expected


def test_website_answer_comes_from_the_product_config():
    from backend.products.context import use_product
    from backend.services.chat_service import ChatService

    with use_product("sapphirus"):
        assert ChatService._website_answer("give me the sapphirus website link") == \
            "The Sapphirus website is https://sapphirus.in/"
        assert "https://learningchain.in/" in ChatService._website_answer("what is your website?")
        assert ChatService._website_answer("How do I verify a certificate?") == ""


def test_count_must_be_of_the_thing_asked():
    from backend.generation.grounding import counted_noun, states_count_of

    assert counted_noun("how many employees have in sapphirus?") == "employees"
    assert not states_count_of("how many employees have in sapphirus?",
                               "Hear from employees who have been with us for **five years and beyond**.")
    assert states_count_of("how many employees?", "Sapphirus has 200 people.")
    assert states_count_of("How many universities use it?", "More than 40 universities use it.")
    assert states_count_of("In how many ways can an admin approve?", "There are two modes.")


# ------------------------------------------------------------------------------------------------ approved answers
@pytest.mark.parametrize("a, b, conflict", [
    ("who can use the product", "Why should we use the product?", True),
    ("Who can verify a certificate?", "How do I verify a certificate?", True),
    ("How many universities use it?", "Which universities use it?", True),
    ("What is the process to verify?", "How do I verify?", False),     # what / how are paraphrases
    ("Which plan is best?", "What plan is best?", False),
    ("Does it support QR codes?", "How do QR codes work?", False),      # yes/no question: no kind
])
def test_question_kind_conflicts(a, b, conflict):
    from backend.retrieval.golden_matcher import kinds_conflict
    assert kinds_conflict(a, b) is conflict


def test_wrong_kind_approved_answer_is_not_used_as_a_paraphrase():
    from backend.services.chat_service import ChatService

    golden = SimpleNamespace(components={"dense": 0.95, "question_kind_penalty": 0.15})
    assert ChatService._semantic_golden_ok(golden, SimpleNamespace(id="x")) is False


def test_general_prompt_asks_for_the_meaning_that_fits_the_product():
    from backend.generation.prompt_builder import load_prompt
    from backend.products.context import use_product

    with use_product("learningchain"):
        prompt = load_prompt("general_prompt.txt")
    assert "academic or professional certificate" in prompt and "{field}" in prompt
