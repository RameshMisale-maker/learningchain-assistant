"""A matched part of a split article is widened to the whole article, so later steps and notes reach the answer."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from backend.generation.prompt_builder import select_context, whole_article
from backend.retrieval.hybrid import Candidate
from backend.retrieval.kb_index import KBIndex
from ingestion.vector_store import StoredChunk

ROOT = Path(__file__).resolve().parents[1]


def chunk(cid, text, doc="d1", section="How do I send bulk emails", parent=None, index=0, roles="public",
          doc_type="document"):
    meta = {"doc_id": doc, "section": section, "chunk_index": index, "access_roles": roles, "doc_type": doc_type}
    if parent:
        meta.update(parent_id=parent[0], parent_text=parent[1])
    return StoredChunk(id=cid, text=text, metadata=meta)


def index_of(chunks):
    return KBIndex(kb="products", revision=1, chunks=chunks, tokens=[], bm25=None, doc_freq=Counter(),
                   id_to_pos={c.id: i for i, c in enumerate(chunks)})


P1 = ("d1:p0000", "Step 1. Open Student Review. Step 2. Select the students.")
P2 = ("d1:p0001", "Step 3. Click Send Email. Note: at most 500 students per email.")
SPLIT = [chunk("c0", "Step 1. Open Student Review.", parent=P1, index=0),
         chunk("c1", "Step 2. Select the students.", parent=P1, index=1),
         chunk("c2", "Step 3. Click Send Email.", parent=P2, index=2),
         chunk("c3", "Note: at most 500 students per email.", parent=P2, index=3)]


def lookup(idx):
    return lambda cand: idx.article_parts(cand.meta["doc_id"], cand.meta["section"])


def test_article_parts_are_in_reading_order():
    parts = index_of(list(reversed(SPLIT))).article_parts("d1", "How do I send bulk emails")
    assert [p[1] for p in parts] == ["d1:p0000", "d1:p0001"]


def test_a_match_in_the_first_part_also_brings_the_later_steps_and_note():
    idx = index_of(SPLIT)
    refs = select_context([Candidate(SPLIT[0], "products")], 9000, lookup(idx), 6000)
    assert len(refs) == 1 and "Step 3" in refs[0].text and "500 students" in refs[0].text
    assert refs[0].text.index("Step 1") < refs[0].text.index("Step 3")


def test_the_other_parts_of_the_same_article_are_not_repeated():
    idx = index_of(SPLIT)
    other = chunk("x0", "Revoke a certificate from Reports.", doc="d2", section="How do I revoke")
    refs = select_context([Candidate(SPLIT[2], "products"), Candidate(SPLIT[0], "products"),
                           Candidate(other, "products")], 9000, lookup(idx), 6000)
    assert len(refs) == 2 and refs[1].candidate.id == "x0"


def test_a_very_long_article_stays_split():
    long_parts = [(i, f"p{i}", "x" * 1800, "public") for i in range(5)]           # 9,000+ chars, e.g. release notes
    cand = Candidate(chunk("c", "x", parent=("p1", "x" * 1800)), "products")
    assert whole_article(cand, long_parts, 6000) == ""
    refs = select_context([cand], 9000, lambda c: long_parts, 6000)
    assert refs[0].text == "x" * 1800                                              # just its own part, as before


def test_parts_with_different_access_are_never_joined():
    mixed = [chunk("c0", "a", parent=("p0", "public part"), index=0),
             chunk("c1", "b", parent=("p1", "staff-only part"), index=1, roles="employee")]
    cand = Candidate(mixed[0], "products")
    assert whole_article(cand, index_of(mixed).article_parts("d1", "How do I send bulk emails"), 6000) == ""


def test_switched_off_or_no_lookup_keeps_one_part():
    idx = index_of(SPLIT)
    assert select_context([Candidate(SPLIT[0], "products")], 9000, lookup(idx), 0)[0].text == P1[1]
    assert select_context([Candidate(SPLIT[0], "products")], 9000)[0].text == P1[1]


def test_approved_answers_are_never_grouped():
    golden = [chunk("g1", "Q1", doc_type="golden_qa", index=0), chunk("g2", "Q2", doc_type="golden_qa", index=1)]
    assert index_of(golden).article_parts("d1", "How do I send bulk emails") == []


def test_real_help_centre_article_is_given_whole():
    """The 4,000-character 'Send Bulk Emails' admin article is split into several parts by the real chunker; a match
    in any part now gives the model the complete article."""
    from ingestion.chunking import chunk_document
    from ingestion.document_loader import load_document

    doc = load_document(ROOT / "knowledge_bases" / "products" / "LearningChain_05_Admin_Guide.md")
    chunks = chunk_document(doc, "admin", 1800, 0, strategy="parent_child", child_size=400, child_overlap=80)
    stored = [StoredChunk(id=c.chunk_id, text=c.text,
                          metadata={**c.metadata, "doc_id": "admin", "section": c.section, "chunk_index": c.chunk_index,
                                    "access_roles": "public", "doc_type": "document"}) for c in chunks]
    article = [s for s in stored if "Bulk Emails" in s.metadata["section"]]
    assert len({s.metadata.get("parent_id") for s in article}) >= 2                  # really split
    idx = index_of(stored)
    last = Candidate(article[-1], "products")
    ref = select_context([last], 9000, lookup(idx), 6000)[0]
    first_part = article[0].metadata.get("parent_text") or article[0].text
    assert first_part.strip()[:80] in ref.text and len(ref.text) > len(last.meta.get("parent_text") or "")


def test_prompt_asks_for_every_step():
    text = (ROOT / "prompts" / "system_prompt.txt").read_text(encoding="utf-8")
    assert "give EVERY step the SOURCE lists" in text
