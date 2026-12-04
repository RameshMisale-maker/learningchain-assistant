"""3 Dec precision@5 work: (1) a chunk that states the expected key facts counts as relevant even when the labels do
not name it, (2) near-duplicate chunks do not take two context slots, (3) generic headings ("Introduction") are kept
out of the searched chunk header."""
from __future__ import annotations

from backend.evaluation.metrics import holds_facts, retrieval_metrics


# ------------------------------------------------------------------------------------------------ 1. relevance
ITEMS = [{"doc_name": "Business Intelligence & Analytics", "section": "Data Visualisation"},
         {"doc_name": "Sapphirus Services", "section": "Business Intelligence & Analytics"},
         {"doc_name": "Careers", "section": "Open roles"}]
TEXTS = ["We build interactive dashboards and data visualisation for business users.",
         "Services: Business Intelligence & Analytics, dashboards, reporting.",
         "Join our team in Pune."]


def test_label_only_metrics_are_unchanged_without_texts():
    m = retrieval_metrics(ITEMS, ["Sapphirus Services"], k=3)
    assert m["precision_at_k"] == m["precision_at_k_labels"] == 1 / 3


def test_a_chunk_stating_the_key_facts_counts_as_relevant():
    m = retrieval_metrics(ITEMS, ["Sapphirus Services"], k=3, texts=TEXTS, facts=["dashboards"])
    assert m["precision_at_k"] == 2 / 3 and m["precision_at_k_labels"] == 1 / 3
    assert m["mrr"] == 1.0                     # the unlabelled BI page ranked first now counts


def test_facts_alone_give_recall_when_no_label_matches():
    m = retrieval_metrics(ITEMS[:1], ["Other page"], k=1, texts=TEXTS[:1], facts=["dashboards"])
    assert m["recall_at_k"] == 1.0


def test_holds_facts_needs_all_of_two_and_half_of_more():
    text = "PRN and verifier name are listed."
    assert holds_facts(text, ["PRN", "Verifier Name"]) and not holds_facts(text, ["PRN", "Export"])
    assert holds_facts(text, ["PRN", "Verifier Name", "Export", "Date"])
    assert not holds_facts(text, ["Export", "Date", "Amount"]) and not holds_facts("", ["PRN"])


# ------------------------------------------------------------------------------------------------ 2. near-duplicates
def _cand(cid, text, score):
    from backend.retrieval.hybrid import Candidate
    from ingestion.vector_store import StoredChunk

    c = Candidate(chunk=StoredChunk(id=cid, text=text, metadata={"doc_name": cid}), kb="products")
    c.rerank_score = score
    return c


FAQ = ("LearningChain stores certificate data on Microsoft Azure cloud servers with encryption, access control "
       "and regular backups in Indian data centres.")


def test_a_near_duplicate_gives_its_slot_to_the_next_distinct_source():
    from backend.services.chat_service import ChatService

    ranked = [_cand("faq", FAQ, 0.99), _cand("help", "Help centre: " + FAQ + " See also Security.", 0.98),
              _cand("verify", "Verifiers scan the QR code on a certificate to confirm it on the blockchain "
                              "instantly without contacting the issuing university office.", 0.90)]
    assert [c.id for c in ChatService._distinct_top(ranked, 2)] == ["faq", "verify"]


def test_skipped_duplicates_fill_slots_when_too_few_distinct_sources():
    from backend.services.chat_service import ChatService

    ranked = [_cand("faq", FAQ, 0.99), _cand("help", "Help centre: " + FAQ, 0.98)]
    assert [c.id for c in ChatService._distinct_top(ranked, 5)] == ["faq", "help"]


def test_short_chunks_are_never_treated_as_duplicates():
    from backend.services.chat_service import ChatService

    ranked = [_cand("a", "Click Login.", 0.9), _cand("b", "Click Login now.", 0.8)]
    assert len(ChatService._distinct_top(ranked, 5)) == 2


# ------------------------------------------------------------------------------------------------ 3. generic headings
def test_generic_heading_is_left_out_of_the_chunk_header():
    from ingestion.chunking import chunk_document
    from ingestion.document_loader import LoadedDocument, Section

    body = "QR codes printed on product labels let buyers confirm that the item is genuine. " * 6
    from pathlib import Path

    doc = LoadedDocument(path=Path("blog-qr.md"), name="blog-qr", file_type="md", sections=[
        Section(text="## Introduction\n\n" + body + "\n\n## Anti-counterfeiting\n\n" + body)])
    headers = [c.embed_text.split("\n", 1)[0] for c in chunk_document(doc, "d1", strategy="structure_recursive")]
    assert not any("Introduction" in h for h in headers)
    assert any("Anti-counterfeiting" in h for h in headers)
    assert not any("## Introduction" in c.embed_text for c in chunk_document(doc, "d1", strategy="structure_recursive"))


def test_searchable_drops_only_a_leading_generic_heading_line():
    from ingestion.chunking import searchable

    assert searchable("## Introduction\n\nIn the realm of QR codes") == "In the realm of QR codes"
    assert searchable("**Conclusion**\nWe saw") == "We saw"
    assert searchable("Introduction to blockchain is easy") == "Introduction to blockchain is easy"
    assert searchable("## Pricing\n\nText") == "## Pricing\n\nText"


# ------------------------------------------------------------------------------------------------ possessives
def test_possessive_matches_the_plain_word():
    from backend.common.text_utils import content_terms, stem

    assert stem("university's") == stem("university") == stem("universities")
    assert "sapphirus" in content_terms("Which of Sapphirus's offices?")
    assert content_terms("the university's process") == content_terms("university process")


def test_extractive_prefers_the_section_about_the_question():
    from backend.generation.extractive import extractive_answer
    from backend.generation.prompt_builder import SourceRef

    def ref(sid, text, section):
        from backend.retrieval.hybrid import Candidate
        from ingestion.vector_store import StoredChunk

        meta = {"doc_name": "Help Centre", "section": section, "kb": ""}
        c = Candidate(chunk=StoredChunk(id=sid, text=text, metadata=meta), kb="products")
        return SourceRef(sid=sid, candidate=c, metadata=meta)

    refs = [ref("S1", "Integrates with the university ERP. Generate certificates using the Bulk Issuance process.",
                "How it Works for Universities"),
            ref("S2", "Admins can enable or disable the student review process for the university's workflow.",
                "Release notes")]
    out = extractive_answer("How does LearningChain fit into a university's process?", refs)
    assert "[S1]" in out


# ------------------------------------------------------------------------------------------------ 4 Dec: cutoff
def test_relative_cutoff_drops_passages_far_below_the_best():
    from backend.services.chat_service import ChatService

    top = [_cand("a", "x", 0.95), _cand("b", "y", 0.60), _cand("c", "z", 0.30), _cand("d", "w", 0.05)]
    assert [c.id for c in ChatService._relative_cutoff(top, 0.4)] == ["a", "b"]


def test_relative_cutoff_keeps_the_best_passage_and_can_be_disabled():
    from backend.services.chat_service import ChatService

    one = [_cand("a", "x", 0.2)]
    assert ChatService._relative_cutoff(one, 0.9) == one
    top = [_cand("a", "x", 0.9), _cand("b", "y", 0.01)]
    assert ChatService._relative_cutoff(top, 0.0) == top


def test_precision_sent_counts_only_passages_given_to_the_model():
    from backend.evaluation.metrics import precision_sent

    assert precision_sent(ITEMS[:1], ["Other page"], TEXTS[:1], ["dashboards"]) == 1.0   # one passage, relevant
    assert precision_sent(ITEMS, ["Sapphirus Services"], TEXTS, []) == 1 / 3
    assert precision_sent([], ["x"], [], []) is None and precision_sent(ITEMS, [], TEXTS, []) is None


# ------------------------------------------------------------------------------------------------ 4 Dec: relevancy
class _Emb:
    def embed_query(self, text):
        return [1.0, 0.0] if "password" in text.lower() else [0.0, 1.0]


class _LLM:
    def __init__(self, reply=None, fail=False):
        self.reply, self.fail, self.calls = reply, fail, 0

    def complete(self, system, user, max_tokens=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("429 tokens per day")
        from types import SimpleNamespace
        return SimpleNamespace(text=self.reply)


def _svc(llm):
    from types import SimpleNamespace
    return SimpleNamespace(llm=llm, embedder=_Emb())


def test_relevancy_compares_the_generated_question_with_the_real_one(tmp_path, monkeypatch):
    from backend.evaluation import run_evaluation as rv
    monkeypatch.setattr(rv, "RELEVANCY_CACHE", tmp_path / "cache.json"); monkeypatch.setattr(rv, "_relevancy_cache", None)
    assert rv._llm_relevancy(_svc(_LLM("How do I reset my password?")), "Reset password?", "Click Forgot Password") == 1.0
    assert rv._llm_relevancy(_svc(_LLM("Where are the offices?")), "Reset password?", "Hyderabad") == 0.0


def test_relevancy_is_unscored_when_the_llm_fails_and_cached_otherwise(tmp_path, monkeypatch):
    from backend.evaluation import run_evaluation as rv
    monkeypatch.setattr(rv, "RELEVANCY_CACHE", tmp_path / "cache.json"); monkeypatch.setattr(rv, "_relevancy_cache", None)
    assert rv._llm_relevancy(_svc(_LLM(fail=True)), "Reset password?", "Click Forgot Password") is None
    llm = _LLM("How do I reset my password?")
    rv._llm_relevancy(_svc(llm), "Reset password?", "Click Forgot Password")
    rv._llm_relevancy(_svc(llm), "Reset my password", "Click Forgot Password")       # same answer: from the cache
    assert llm.calls == 1 and (tmp_path / "cache.json").exists()
