"""No sources panel: a link to the original page only for step-by-step answers or "more details" requests."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.generation.guide_link import guide_link

ROOT = Path(__file__).resolve().parents[1]
HOME = "https://help.example.com/hc/en-gb"
ARTICLE = "https://help.example.com/hc/en-gb/articles/123-How-do-I-revoke-a-certificate"


def cite(url="", section="", doc_name="Admin Guide", question="", is_golden=False):
    return SimpleNamespace(url=url, section=section, doc_name=doc_name, question=question, is_golden=is_golden)


STEPS = "To revoke a certificate:\n1. Open Reports.\n2. Select the certificate.\n3. Click Revoke [S1]."


@pytest.mark.parametrize("question, answer", [
    ("What is LearningChain?", "LearningChain is a blockchain-powered certificate platform [S1]."),
    ("Who is the CEO?", "The CEO is named on the About page [S1]."),
    ("Is my data secure?", "Data is stored on Microsoft Azure [S1]."),
])
def test_plain_answers_get_no_link(question, answer):
    assert guide_link(question, answer, "generated", [cite(ARTICLE, "About")]) is None


def test_how_to_answer_links_the_specific_article():
    link = guide_link("How do I revoke a certificate?", STEPS, "generated",
                      [cite(HOME, "LearningChain Help Centre"), cite(ARTICLE, "Admin: How do I revoke a certificate")])
    assert link == {"label": "Full steps", "title": "Admin: How do I revoke a certificate", "url": ARTICLE}


def test_numbered_steps_in_the_answer_get_a_link_even_without_a_how_to_question():
    assert guide_link("revoke certificate", STEPS, "golden_direct", [cite(ARTICLE)])["label"] == "Full steps"


@pytest.mark.parametrize("question", ["Can you give me more details on the student wallet?",
                                      "Where can I read more about verification?",
                                      "Tell me more about DigiLocker"])
def test_asking_for_more_information_gets_a_link(question):
    link = guide_link(question, "The wallet keeps a student's certificates [S1].", "generated",
                      [cite("https://learningchain.in/features/", "Student Wallet")])
    assert link["label"] == "More details" and link["url"] == "https://learningchain.in/features/"


@pytest.mark.parametrize("answer_type", ["refusal", "greeting", "out_of_scope", "clarification", "closing"])
def test_declines_and_fixed_replies_never_get_a_link(answer_type):
    assert guide_link("How do I revoke a certificate?", STEPS, answer_type, [cite(ARTICLE)]) is None


def test_no_page_address_means_no_link():
    assert guide_link("How do I revoke a certificate?", STEPS, "generated", [cite(""), cite("knowledge_bases/x.md")]) \
        is None


def test_approved_answer_uses_its_question_as_the_title():
    link = guide_link("how to reset my password", STEPS, "golden_direct",
                      [cite("https://learningchain.in/faqs/", question="How do I reset my password?", is_golden=True)])
    assert link["title"] == "How do I reset my password?"


def test_frontends_show_the_link_not_a_sources_panel():
    app = (ROOT / "streamlit_cloud" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "Sources (" not in app and "_render_guide(" in app
    page = (ROOT / "backend" / "static" / "chat.html").read_text(encoding="utf-8")
    assert "<b>Sources</b>" not in page and "m.guide" in page
