"""8 Dec: questions are understood by their key words, whatever the word order ("<Company> is what?"), and a
"what does <term> mean?" question that matches no definition asks what the user means instead of declining."""
from __future__ import annotations

import pytest

from backend.routing import intent as convo


@pytest.mark.parametrize("text, expected", [
    ("Acme is what?", "What is Acme?"),
    ("acme platform is what", "What is acme platform?"),
    ("certificate means what?", "What does certificate mean?"),
    ("certificate meaning?", "What does certificate mean?"),
    ("Acme located where?", "Where is Acme located?"),
    ("Blockchain is what?", "What is Blockchain?"),
])
def test_subject_first_questions_are_reordered(text, expected):
    assert convo.reorder_question(text) == expected


@pytest.mark.parametrize("text", ["What is Acme?", "how do I do what?", "What is it?", "certificate what?",
                                  "Tell me about certificates", "is what?"])
def test_normal_questions_are_unchanged(text):
    assert convo.reorder_question(text) == text


def test_product_name_alone_is_not_stripped_as_a_greeting(monkeypatch):
    monkeypatch.setattr("backend.routing.router.names_alternation", lambda: "acme")
    assert convo.strip_social("Acme is what?") == "Acme is what?"
    assert convo.strip_social("Hi Acme, how do I verify a certificate?") == "how do I verify a certificate?"
    assert convo.strip_social("Hi there, what is Acme?") == "what is Acme?"


@pytest.mark.parametrize("text, term", [
    ("What does mean by certificate?", "certificate"),
    ("What is meant by a certificate", "certificate"),
    ("What does certificate mean?", "certificate"),
    ("meaning of certificate", "certificate"),
    ("define revocation", "revocation"),
    ("What is a template?", "template"),
    ("What is blockchain?", ""),
    ("How do I verify a certificate?", ""),
])
def test_definition_topic(text, term):
    assert convo.definition_topic(text) == term


# ------------------------------------------------------------------------------------------------ clarification
def _cand(cid, title, score):
    from backend.retrieval.hybrid import Candidate
    from ingestion.vector_store import StoredChunk

    c = Candidate(chunk=StoredChunk(id=cid, text=title, metadata={"doc_name": "FAQ", "question": title}), kb="products")
    c.rerank_score = score
    return c


def test_definition_question_with_misleading_top_match_asks_what_is_meant():
    from backend.services.chat_service import ChatService

    top = [_cand("a", "How do I know if the certificate is valid?", 0.96),
           _cand("b", "List the Certificates modules", 0.66),
           _cand("c", "What does the Certificate Verification Report show?", 0.5)]
    reply = ChatService._broad_topic_clarification("What does certificate mean?", [], top, top)
    assert reply.startswith("Could you tell me which part of **certificate** you mean?")
    assert "certificate is valid" in reply and "Certificates modules" in reply


def test_definition_question_answers_when_a_source_defines_the_term():
    from backend.services.chat_service import ChatService

    top = [_cand("a", "About Blockchain Technology adoption", 0.9), _cand("b", "What is blockchain?", 0.7)]
    assert ChatService._broad_topic_clarification("What does blockchain mean?", [], top, top) == ""
    assert top[0].id == "b"                       # the definition is moved first for the answer


def test_unclear_term_question_asks_instead_of_declining():
    from backend.services.chat_service import ChatService

    ranked = [_cand("a", "How do I verify a certificate?", 0.2), _cand("b", "Which certificates can be issued?", 0.1)]
    reply = ChatService._unclear_term_clarification("What does mean by certificate?", ranked)
    assert "**certificate**" in reply and "verify a certificate" in reply
    # a term that no documented topic mentions stays a decline
    assert ChatService._unclear_term_clarification("What is the certificate fee refund?", ranked) == ""
    assert ChatService._unclear_term_clarification("What does mean by certificate?", ranked[:1]) == ""
