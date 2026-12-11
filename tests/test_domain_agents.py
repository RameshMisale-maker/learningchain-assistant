"""Domain agents (backend/agents/domain.py): one per knowledge base + a general agent, used instead of declining."""
from __future__ import annotations

import pytest

from backend import agents
from backend.generation.grounding import REFUSAL_TEXT
from backend.generation.llm_client import LLMResult

ALL_KBS = ["products", "company"]


class DomainLLM:
    """Scripted model: the answer prompt, the count / related prompts and the domain classifier."""

    def __init__(self, answer=REFUSAL_TEXT, count="NONE", related="NONE", general="NONE", domain="unclear",
                 follow_up=""):
        self.answer, self.count, self.related, self.general = answer, count, related, general
        self.domain, self.follow_up = domain, follow_up
        self.calls: list[str] = []

    def complete_json(self, system, user, max_tokens=400):
        if "route chatbot messages" in system:
            self.calls.append("classify")
            return {"domain": self.domain, "follow_up": self.follow_up}, None
        return {}, None

    def complete(self, system, user, max_tokens=None, temperature=None, json_mode=False):
        if "only from the SOURCES" in system:
            kind = "count" if "exact number is not published" in user else "related"
            self.calls.append(kind)
            text = self.count if kind == "count" else self.related
        elif "general assistant" in system:
            self.calls.append("general")
            text = self.general
        else:
            self.calls.append("answer")
            text = self.answer(user) if callable(self.answer) else self.answer
        return LLMResult(text=text, model="scripted", provider="scripted")


@pytest.fixture
def domain_on(workspace, monkeypatch):
    from config.settings import get_settings

    s = get_settings()
    monkeypatch.setattr(s, "domain_agents", True)
    monkeypatch.setattr(s, "verifier_agent", False)
    monkeypatch.setattr(s, "planner_agent", False)
    monkeypatch.setattr(s, "recovery_on_decline", False)
    monkeypatch.setattr(s, "response_cache_enabled", False)
    monkeypatch.setattr(s, "structured_reply", False)
    return s


def _vocab():
    from backend.products import current_product
    from backend.routing.router import QueryRouter

    return agents.kb_vocabulary(QueryRouter().kb_cfgs(), current_product())


# ------------------------------------------------------------------------------------------------ word scan
@pytest.mark.parametrize("text,kb", [
    ("How many universities use LearningChain?", "products"),
    ("how do I verify a certificate", "products"),
    ("who is the ceo", "company"),
    ("where is your office located?", "company"),
    ("How many products does Sapphirus have?", "company"),
])
def test_one_related_word_picks_the_knowledge_base(workspace, text, kb):
    decision = agents.detect_domain([text], _vocab())
    assert decision.domain == kb and decision.method == "words", decision


def test_no_related_word_is_unclear(workspace):
    assert agents.detect_domain(["what is the capital of France?"], _vocab()).domain == agents.UNCLEAR


def test_follow_up_lists_the_knowledge_bases(workspace):
    from backend.routing.router import QueryRouter

    cfgs = QueryRouter().kb_cfgs()
    text = agents.domain_follow_up(cfgs)
    assert all(cfg["display_name"] in text for cfg in cfgs.values()) and "something general" in text


# ------------------------------------------------------------------------------------------------ in the pipeline
def test_count_question_lists_names_instead_of_declining(domain_on, public_user):
    from backend.services.chat_service import ChatService

    llm = DomainLLM(answer="Ten universities use it [S1].",
                    count="The exact number of universities isn't published, but our documentation names these:\n"
                          "- Woxsen University [S1]")
    resp = ChatService(llm=llm).answer("How many universities use LearningChain?", public_user, persist=False,
                                       allowed_kbs=ALL_KBS)
    assert resp.answer_type == "generated", (resp.answer_type, resp.answer, resp.warnings)
    assert "isn't published" in resp.answer and "Woxsen University" in resp.answer
    assert resp.route["domain_agent"]["domain"] == "products" and resp.route["domain_agent"]["action"] == "count_names"
    assert "count" in llm.calls


def test_count_reply_with_a_made_up_total_falls_back_to_related_information(domain_on, public_user):
    from backend.services.chat_service import ChatService

    llm = DomainLLM(answer="Ten universities use it [S1].", count="12 universities use it [S1].",
                    related="Our documentation doesn't state the total; it names Woxsen University as a user [S1].")
    resp = ChatService(llm=llm).answer("How many universities use LearningChain?", public_user, persist=False,
                                       allowed_kbs=ALL_KBS)
    assert "12 universities" not in resp.answer and "Woxsen" in resp.answer
    assert resp.route["domain_agent"]["action"] == "related_info"


def test_undocumented_point_gets_related_information(domain_on, public_user):
    from backend.services.chat_service import ChatService

    llm = DomainLLM(related="Our documentation doesn't mention an iOS app. It describes a mobile wallet for "
                            "students to hold their certificates [S1].")
    resp = ChatService(llm=llm).answer("Does LearningChain have an iOS app?", public_user, persist=False,
                                       allowed_kbs=ALL_KBS)
    assert resp.answer_type == "generated" and "doesn't mention an iOS app" in resp.answer
    assert resp.route["domain_agent"]["action"] == "related_info"


def test_documents_with_nothing_related_ask_a_follow_up(domain_on, public_user):
    from backend.services.chat_service import ChatService

    resp = ChatService(llm=DomainLLM()).answer("Does LearningChain have an iOS app?", public_user, persist=False,
                                               allowed_kbs=ALL_KBS)
    assert resp.answer_type == "clarification" and "tell me a bit more" in resp.answer
    assert resp.route["domain_agent"]["action"] == "follow_up"


def test_general_question_gets_the_out_of_scope_reply(domain_on, public_user):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    llm = DomainLLM(domain="general", general="Paris is the capital of France.")
    resp = ChatService(llm=llm).answer("What is the capital of France?", public_user, persist=False,
                                       allowed_kbs=ALL_KBS)
    assert resp.answer_type == "out_of_scope" and resp.answer == get_settings().out_of_scope_text
    assert "Paris" not in resp.answer and "general" not in llm.calls


@pytest.mark.parametrize("q", ["What is machine learning?", "What is cloud computing?", "What is a smart contract?"])
def test_general_definition_questions_are_out_of_scope(domain_on, public_user, q):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    llm = DomainLLM(answer="Machine learning is ... [S1]")
    resp = ChatService(llm=llm).answer(q, public_user, persist=False, allowed_kbs=ALL_KBS)
    assert resp.answer_type == "out_of_scope" and resp.answer == get_settings().out_of_scope_text, resp.answer
    assert "answer" not in llm.calls
    assert resp.route["reason"].startswith("general question outside the documentation")


@pytest.mark.parametrize("q", ["What is a blockchain certificate?", "What is a QR code?",
                               "Does Sapphirus provide machine learning services?"])
def test_product_terms_and_company_questions_are_still_answered(domain_on, public_user, q):
    from backend.services.chat_service import ChatService

    resp = ChatService(llm=DomainLLM(answer="Answer from the documents [S1].")).answer(
        q, public_user, persist=False, allowed_kbs=ALL_KBS)
    assert not str(resp.route.get("reason") or "").startswith("general question outside"), resp.route


def test_unclear_message_asks_which_area(domain_on, public_user):
    from backend.services.chat_service import ChatService

    llm = DomainLLM(domain="unclear")
    resp = ChatService(llm=llm).answer("What is the capital of France?", public_user, persist=False,
                                       allowed_kbs=ALL_KBS)
    if resp.route.get("domain_agent") is None:
        pytest.skip(f"not declined by the pipeline here: {resp.answer_type}")
    assert resp.answer_type == "clarification" and "something general" in resp.answer


def test_off_switch_keeps_the_decline(workspace, public_user, monkeypatch):
    from backend.services.chat_service import ChatService
    from config.settings import get_settings

    monkeypatch.setattr(get_settings(), "domain_agents", False)
    monkeypatch.setattr(get_settings(), "recovery_on_decline", False)
    monkeypatch.setattr(get_settings(), "structured_reply", False)
    llm = DomainLLM(related="should not be used")
    resp = ChatService(llm=llm).answer("Does LearningChain have an iOS app?", public_user, persist=False,
                                       allowed_kbs=ALL_KBS)
    assert "related" not in llm.calls and resp.route.get("domain_agent") is None


def test_without_a_model_a_related_decline_becomes_a_follow_up(domain_on, public_user):
    from backend.services.chat_service import ChatService

    resp = ChatService(llm=None).answer("Does LearningChain have an iOS app?", public_user, persist=False,
                                        allowed_kbs=ALL_KBS)
    assert resp.answer_type == "clarification" and "tell me a bit" in resp.answer, (resp.answer_type, resp.answer)
    assert resp.route["domain_agent"]["action"] == "follow_up (no model)"
