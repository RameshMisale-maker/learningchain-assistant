"""End-to-end evaluation of the live chatbot on the chunking test set, judged by Google Gemini Flash.

Every question of datasets/evaluation_dataset/chunking_golden.csv goes through the real ChatService (routing, approved
answers, structure-aware retrieval, hybrid search, re-ranking, LLM, grounding). The query trace
(backend/observability/tracing.py) gives the exact context the LLM read; a Gemini Flash judge (different model family
from the Groq / Claude generator) grades each answer with a fixed rubric:

  faithfulness        every claim supported by the context the chatbot used (0 / 0.5 / 1)
  answer_correctness  agrees with the reference answer (0 / 0.5 / 1)
  answer_relevance    addresses what was asked (0 / 0.5 / 1)
  hallucination       true if the answer states a fact found neither in the context nor in the reference
  abstained           the answer says it cannot answer

Retrieval is scored from the trace: a context chunk is relevant when it comes from the gold source file and shares
a contiguous piece of the gold span (scripts/chunking_eval.is_relevant).

Usage
  python scripts/e2e_eval.py                       # all questions (resumes: answers and grades are cached)
  python scripts/e2e_eval.py --limit 5 --label smoke
  python scripts/e2e_eval.py --judge-model gemini-3.5-flash-lite   # another judge, same saved answers
Needs GEMINI_API_KEY in .env (free tier). Results: reports/e2e_eval/<label>_answers.jsonl, <label>_results_<judge>.jsonl, <label>_summary_<judge>.json
The free Gemini tier allows 20 requests per model per day: answers are graded 8 per request.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASET = ROOT / "datasets" / "evaluation_dataset" / "chunking_golden.csv"
OUT_DIR = ROOT / "reports" / "e2e_eval"
JUDGE_MODEL = "gemini-3.5-flash"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
EXPECTED = {"answer": "answers the question from the documents",
            "abstain": "says the information is not available (the documents do not contain it)",
            "clarify": "asks what the user means or explains the general meaning (the question is unclear)"}


BATCH_SIZE = 8                # answers graded per request: the free tier allows 20 requests per model per day
BATCH_PROMPT = """You are a strict evaluator of a company chatbot. Grade EACH item below independently with the
fixed rubric, using only that item's material. Reply with JSON only.

Rubric:
- faithfulness (0, 0.5 or 1): 1 = every factual claim in the answer is supported by the item's CONTEXT; 0.5 = a minor
  unsupported detail; 0 = a material claim not supported by the context. A reply with no factual claims (a decline,
  a clarifying question, a greeting) scores 1.
- answer_correctness (0, 0.5 or 1): agreement with the REFERENCE ANSWER on the facts asked. For a question the
  documents cannot answer: 1 if the chatbot says the information is not available, 0 if it gives an answer.
  For an unclear question: 1 if it asks what is meant or explains the general meaning, 0 otherwise.
- answer_relevance (0, 0.5 or 1): how directly the answer addresses what was asked (ignore correctness).
- hallucination (true / false): true if the answer states any specific fact (name, number, date, feature, step)
  that appears neither in the CONTEXT nor in the REFERENCE ANSWER.
- abstained (true / false): the answer says it cannot answer / does not have the information, or only refers the
  user to support.

{items}

Return exactly: {{"grades": [{{"id": "<item id>", "faithfulness": x, "answer_correctness": x, "answer_relevance": x,
"hallucination": true|false, "abstained": true|false, "reason": "<one sentence>"}}, ...]}} with one entry per item."""
ITEM = """=== ITEM {id} ===
QUESTION: {question}
WHAT A GOOD REPLY DOES: {expected}
REFERENCE ANSWER: {reference}
CONTEXT THE CHATBOT USED:
{context}
CHATBOT ANSWER:
{answer}
"""


class DailyQuotaExceeded(RuntimeError):
    pass


def judge_batch(items: list[dict], key: str, model: str = JUDGE_MODEL, tries: int = 4) -> dict:
    """Grade several answers in one request; returns {id: verdict}. A daily-quota 429 stops at once (retrying only
    burns requests); a 503 'high demand' / timeout is retried a few times with a pause."""
    import httpx

    text = BATCH_PROMPT.format(items="\n".join(ITEM.format(
        id=it["id"], question=it["question"], expected=EXPECTED.get(it["expected"], EXPECTED["answer"]),
        reference=it["reference"], context=(it["context"] or "(no context - the chatbot answered without documents)")[:8000],
        answer=it["answer"]) for it in items))
    body = {"contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                 "thinkingConfig": {"thinkingLevel": "low"}}}      # a fixed rubric needs little thinking
    last = ""
    for attempt in range(tries):
        try:
            r = httpx.post(GEMINI_URL.format(model=model), params={"key": key}, json=body, timeout=240)
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}"
            time.sleep(30); continue
        if r.status_code == 200:
            parts = r.json()["candidates"][0]["content"]["parts"]
            out = "".join(p.get("text", "") for p in parts)
            obj, _ = json.JSONDecoder().raw_decode(out[out.find("{"):])     # ignores trailing text
            grades = obj.get("grades", [])
            return {str(g.get("id")): g for g in grades}
        last = f"{r.status_code}: {r.text[:200]}"
        if r.status_code == 429 and "PerDay" in r.text:
            raise DailyQuotaExceeded(f"{model}: daily free-tier request limit reached - run again tomorrow")
        if r.status_code in (429, 500, 503):
            time.sleep(30 * (attempt + 1)); continue
        raise RuntimeError(f"{model} {last}")
    raise RuntimeError(f"{model} busy after {tries} tries - {last}")


def context_from_trace(trace: dict, response) -> tuple[str, list[dict]]:
    """The context the chatbot used: the chunks sent to the LLM (full text), else the approved answer."""
    chunks = [c for c in trace.get("ranking", []) if c.get("in_context")]
    if chunks:
        text = "\n\n".join(f"[S{i}] ({c['source'].rsplit('/', 1)[-1]}) {c['text']}" for i, c in enumerate(chunks, 1))
        return text, chunks
    if response.answer_type.startswith("golden"):
        return f"[S1] (approved answer {trace.get('golden_qid', '')}) {response.answer}", []
    return "", []


def retrieval_scores(case: dict, chunks: list[dict]) -> dict | None:
    from scripts.chunking_eval import Unit, add_duplicate_sources, is_relevant  # noqa: F401

    if not case["evidence"]:
        return None
    covered, first = set(), None
    for rank, c in enumerate(chunks, 1):
        unit = Unit(c["id"], c["source"], c["text"], c["text"])
        hits = [j for j, ev in enumerate(case["evidence"]) if is_relevant(unit, ev)]
        if hits and first is None:
            first = rank
        covered.update(hits)
    return {"context_hit": bool(covered), "context_recall": len(covered) / len(case["evidence"]),
            "first_relevant_rank": first, "context_precision":
            (sum(1 for c in chunks if any(is_relevant(Unit(c["id"], c["source"], c["text"], c["text"]), ev)
                                          for ev in case["evidence"])) / len(chunks)) if chunks else 0.0}


def run(label: str, limit: int, judge_model: str, redo_unavailable: bool = False) -> list[dict]:
    from dotenv import dotenv_values

    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / f"{label}_traces"
    os.environ["TRACE_DIR"] = str(trace_dir)
    os.environ["TRACE_ENABLED"] = "true"
    key = os.environ.get("GEMINI_API_KEY") or dotenv_values(ROOT / ".env").get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set (.env)")

    from backend.security.auth import AuthenticatedUser
    from backend.services.chat_service import ChatService
    from config.settings import get_settings
    from scripts.chunking_eval import CORPUS_DIRS, Doc, add_duplicate_sources

    get_settings.cache_clear() if hasattr(get_settings, "cache_clear") else None
    cases = list(csv.DictReader(open(DATASET, encoding="utf-8")))[: limit or None]
    for c in cases:
        c["evidence"] = json.loads(c["evidence"] or "[]")
        c["expected_behavior"] = c.get("expected_behavior") or ("abstain" if c["category"] == "unanswerable" else "answer")
    # duplicate copies of the gold text (scripts/chunking_eval.py `duplicates`): all in Markdown files, so the slow
    # PDF loader is not needed here
    md_docs = [Doc(f.relative_to(ROOT).as_posix(), "", f.read_text(encoding="utf-8"))
               for base in CORPUS_DIRS for f in sorted(base.rglob("*.md"))]
    add_duplicate_sources(cases, md_docs)
    results_path = out_dir / f"{label}_results_{judge_model}.jsonl"     # one file per judge: re-grading keeps the answers
    done = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["id"]] = rec
    answers_path = out_dir / f"{label}_answers.jsonl"
    answered = {}
    if answers_path.exists():
        for line in answers_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            answered[rec["id"]] = rec
    if redo_unavailable:       # re-answer LLM-outage replies (e.g. after the daily quota reset); grades redone too
        redo = {i for i, r in answered.items() if r["answer_type"] in ("extractive", "service_unavailable")}
        answered = {i: r for i, r in answered.items() if i not in redo}
        done = {i: r for i, r in done.items() if i not in redo}
        answers_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in answered.values()), encoding="utf-8")
        results_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
        print(f"re-answering {len(redo)} LLM-outage replies", flush=True)
    # ---- phase 1: the live chatbot answers every question (Groq / Claude via the production failover chain)
    svc = None
    for i, c in enumerate(cases, 1):
        if c["id"] in answered:
            continue
        if svc is None:
            svc = ChatService()
            user = AuthenticatedUser("e2e-eval", {"public"})
        t0 = time.perf_counter()
        resp = svc.answer(c["question"], user, persist=False, product="sapphirus", record_metrics=False)
        latency = (time.perf_counter() - t0) * 1000
        files = sorted(trace_dir.glob("traces-*.jsonl"))
        trace = json.loads(files[-1].read_text(encoding="utf-8").splitlines()[-1]) if files else {}
        context, chunks = context_from_trace(trace, resp)
        rec = {"id": c["id"], "category": c["category"], "expected": c["expected_behavior"], "question": c["question"],
               "reference": c["reference_answer"], "answer": resp.answer, "answer_type": resp.answer_type,
               "model": resp.model or resp.answer_type, "latency_ms": round(latency), "warnings": resp.warnings,
               "retrieval": retrieval_scores(c, chunks), "context_chunks": [ch["id"] for ch in chunks],
               "context": context, "context_tokens_est": len(context) // 4, "trace_id": trace.get("trace_id", "")}
        with answers_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        answered[c["id"]] = rec
        print(f"[answer {i}/{len(cases)}] {c['id']} {resp.answer_type:14s} {rec['model'][:24]}", flush=True)
    # ---- phase 2: Gemini Flash grades the answers, BATCH_SIZE per request
    outage = ("extractive", "service_unavailable")      # LLM unreachable: not graded, re-answer with --redo-unavailable
    todo = [answered[c["id"]] for c in cases if c["id"] in answered and c["id"] not in done
            and answered[c["id"]]["answer_type"] not in outage]
    pending = [i for i, r in answered.items() if r["answer_type"] in outage]
    if pending:
        print(f"{len(pending)} answers were made while the LLM was unavailable: {pending}", flush=True)
    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start:start + BATCH_SIZE]
        try:
            grades = judge_batch(batch, key, judge_model)
        except Exception as exc:
            print(f"judging stopped: {exc}", flush=True)
            break
        for rec in batch:
            g = grades.get(rec["id"])
            if not g:
                continue
            out = {k: v for k, v in rec.items() if k != "context"} | {"judge": judge_model, "verdict": g}
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            done[rec["id"]] = out
        print(f"[judged {min(start + BATCH_SIZE, len(todo))}/{len(todo)}] with {judge_model}", flush=True)
        time.sleep(8)
    records = [enforce_rubric(dict(done[c["id"]])) for c in cases if c["id"] in done]
    summary = summarise(records)
    summary["pending_llm_unavailable"] = pending
    summary["valid"] = summary["valid"] and not pending
    (out_dir / f"{label}_summary_{judge_model}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return records


def enforce_rubric(rec: dict) -> dict:
    """The test set guarantees that every 'answer' question is answerable from the documents, so a decline there is a
    miss: correctness 0 (the judge sometimes accepts a decline when the context the chatbot got lacked the answer -
    found in the hand spot-check). Marked with rubric_override."""
    v = rec["verdict"]
    if rec["expected"] == "answer" and v.get("abstained") and float(v.get("answer_correctness") or 0) > 0:
        rec["verdict"] = v | {"answer_correctness": 0.0, "rubric_override": True,
                              "judge_correctness": v.get("answer_correctness")}
    return rec


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def summarise(records: list[dict]) -> dict:
    ans = [r for r in records if r["expected"] == "answer"]
    abst = [r for r in records if r["expected"] == "abstain"]
    ret = [r["retrieval"] for r in records if r.get("retrieval")]
    llm_answers = [r for r in records if r["answer_type"] == "generated"]
    # the LLM could not be reached (daily quota / outage): not the chatbot's real answer -> the run is not valid
    fallback = [r for r in records if r["answer_type"] in ("extractive", "service_unavailable")]
    by_cat = {}
    for cat in sorted({r["category"] for r in records}):
        rs = [r for r in records if r["category"] == cat]
        by_cat[cat] = {"n": len(rs), "answer_correctness": _mean(r["verdict"].get("answer_correctness") for r in rs),
                       "faithfulness": _mean(r["verdict"].get("faithfulness") for r in rs),
                       "answer_relevance": _mean(r["verdict"].get("answer_relevance") for r in rs),
                       "hallucination_rate": _mean(1.0 if r["verdict"].get("hallucination") else 0.0 for r in rs)}
    return {
        "questions": len(records), "judges": {m: sum(1 for r in records if r["judge"] == m) for m in sorted({r["judge"] for r in records})},
        "answer_correctness": _mean(r["verdict"].get("answer_correctness") for r in records),
        "faithfulness": _mean(r["verdict"].get("faithfulness") for r in records),
        "answer_relevance": _mean(r["verdict"].get("answer_relevance") for r in records),
        "hallucination_rate": _mean(1.0 if r["verdict"].get("hallucination") else 0.0 for r in records),
        "correct_abstention": _mean(1.0 if r["verdict"].get("abstained") else 0.0 for r in abst),
        "false_abstention": _mean(1.0 if r["verdict"].get("abstained") else 0.0 for r in ans),
        "retrieval_context_hit": _mean(1.0 if x["context_hit"] else 0.0 for x in ret),
        "retrieval_context_recall": _mean(x["context_recall"] for x in ret),
        "retrieval_context_precision": _mean(x["context_precision"] for x in ret),
        "retrieval_mrr": _mean((1.0 / x["first_relevant_rank"]) if x["first_relevant_rank"] else 0.0 for x in ret),
        "llm_answers": len(llm_answers), "approved_answers": sum(1 for r in records if r["answer_type"].startswith("golden")),
        "no_llm_fallback_answers": len(fallback),
        "rubric_overrides": sum(1 for r in records if r["verdict"].get("rubric_override")),
        "valid": len(fallback) <= 0.10 * max(1, len(records)),
        "models": sorted({r["model"] for r in llm_answers if "/" in r["model"]}),
        "latency_p50_ms": round(statistics.median(r["latency_ms"] for r in records)) if records else None,
        "by_category": by_cat,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="after_chunking")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--redo-unavailable", action="store_true", help="re-answer replies made while the LLM was unavailable")
    a = ap.parse_args()
    run(a.label, a.limit, a.judge_model, a.redo_unavailable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
