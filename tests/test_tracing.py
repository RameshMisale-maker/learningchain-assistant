"""Query traces (backend/observability/tracing.py): one JSONL line per question."""
from __future__ import annotations

import json
from types import SimpleNamespace

from backend.observability import tracing


def _cand(cid, score, text="passage"):
    return SimpleNamespace(id=cid, kb="products", rerank_score=score, fused_score=0.5,
                           meta={"source_file": "doc.md", "section": "S", "qid": ""},
                           chunk=SimpleNamespace(text=text))


def test_trace_records_rewrites_ranking_prompt_and_answer(tmp_path):
    settings = SimpleNamespace(trace_enabled=True, trace_dir=tmp_path)
    token = tracing.begin("who is the HR ?", product="acme")
    tracing.note(standalone="who is the HR ?", expanded="who is the HR (human resources) ?", variants=[])
    tracing.set_ranking([_cand("a", 0.9), _cand("b", 0.2)], context_ids=["a"])
    tracing.add_prompt("system text", "user text with sources")
    response = SimpleNamespace(answer="Jane Doe.", answer_type="generated", model="m", confidence=0.8,
                               route={"intent": "kb_query", "normalized_query": "who is the HR (human resources) ?"},
                               knowledge_bases=["company"], citations=[SimpleNamespace(id="a")], warnings=[],
                               golden_match=None, latency_ms=1.0)
    tracing.finish(token, response, settings)

    lines = next(tmp_path.glob("traces-*.jsonl")).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    t = json.loads(lines[0])
    assert t["original_query"] == "who is the HR ?"
    assert t["rewrites"]["expanded"] == "who is the HR (human resources) ?"
    assert t["rewrites"]["normalized"] == "who is the HR (human resources) ?"
    assert "variants" not in t["rewrites"]                                    # empty values left out
    assert [(c["rank"], c["id"], c["score"]) for c in t["ranking"]] == [(1, "a", 0.9), (2, "b", 0.2)]
    assert t["context_chunk_ids"] == ["a"]
    assert t["llm_prompts"] == [{"purpose": "answer", "system": "system text", "user": "user text with sources"}]
    assert t["answer"] == "Jane Doe." and t["citations"] == ["a"] and t["answer_type"] == "generated"
    assert tracing.active() is None                                           # closed


def test_nothing_is_recorded_outside_a_trace_and_disabled_tracing_writes_nothing(tmp_path):
    tracing.note(standalone="x")                       # no open trace: ignored, no error
    tracing.set_ranking([_cand("a", 0.9)])
    token = tracing.begin("q")
    tracing.finish(token, None, SimpleNamespace(trace_enabled=False, trace_dir=tmp_path))
    assert not list(tmp_path.glob("*.jsonl"))


def test_a_bad_candidate_never_breaks_the_reply():
    token = tracing.begin("q")
    tracing.set_ranking([object()])                    # no id / score: logged, not raised
    tracing.finish(token, None, SimpleNamespace(trace_enabled=False, trace_dir="."))
