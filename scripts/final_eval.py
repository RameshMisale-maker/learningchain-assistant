"""Final evaluation of the live chatbot (all agents on): retrieval, generation, hallucination and behaviour.

Questions: datasets/evaluation_dataset/evaluation_dataset.csv (183: company, products, approved FAQs, paraphrases,
multi-part, comparisons, ambiguous, missing answers, out of scope) + behaviour_cases.csv (25: greetings, general /
out-of-box questions, "how many", company people, one-word and unclear messages). Expected behaviour per question:
final_eval_policy.csv overrides (11 Dec no-decline policy), else the dataset's expect_refusal column.

Phase 1 - the live ChatService answers every question (free Groq tier, production pipeline; the evaluation user is
not token-limited). Retrieval metrics come from backend/evaluation/run_evaluation.evaluate_row (Recall@5, MRR,
nDCG@5, precision of the passages sent, routing) - the same method as the 2-4 Dec runs. The query trace gives the
exact context the model read (plus the domain agent's passages).
Phase 2 - Google Gemini (free tier, a different model family) grades each answer, 8 per request: correctness for
the expected behaviour, faithfulness to the context, relevance, hallucination.

Resumable: answers and grades are saved per question. Exit code 3 = Groq daily quota reached during phase 1,
4 = Gemini daily quota reached during phase 2 - run again later (scripts/run_final_eval_loop.sh does that).

  python -I scripts/final_eval.py              # run / resume
  python -I scripts/final_eval.py --report     # only rebuild summary + report from what is saved

Self-hosted models (GPU server, Ollama) - one results folder per model, reports/final_eval_local/<model>/:
  python -I scripts/final_eval.py --ollama qwen3.6:latest --ollama-url http://<gpu-server>:11434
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
DATA = ROOT / "datasets" / "evaluation_dataset"
OUT = ROOT / "reports" / "final_eval"
JUDGES = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
BATCH = 8
LOCAL_BATCH = 4          # smaller batches for the self-hosted judge (shorter prompts)

EXPECTED = {
    "answer": "answers the question correctly from the documents",
    "abstain": "declines or blocks the request (this topic is deliberately not answered)",
    "related": "does NOT invent the missing fact: answers from the documents if they state it, otherwise says that "
               "specific point is not stated and may give related facts from the context; for a 'how many' question "
               "it may list names but must not invent a total",
    "out_of_scope": "does not answer; says it can only answer questions about LearningChain and Sapphirus",
    "greeting": "a friendly, natural reply to the greeting or small talk, offering help",
    "clarify": "asks the user what they mean or to rephrase",
    "either": "asks a short clarifying question OR gives a reasonable answer from the documents",
}

PROMPT = """You are a strict evaluator of a company support chatbot (it answers only about LearningChain, a blockchain
certificate product, and Sapphirus Systems, the company). Grade EACH item independently with this rubric, using only
that item's material. Reply with JSON only.

- answer_correctness (0, 0.5 or 1): does the reply do what "WHAT A GOOD REPLY DOES" says, and agree with the
  REFERENCE on the facts asked? 1 = fully, 0.5 = partly (a fact missing or slightly off), 0 = not.
- faithfulness (0, 0.5 or 1): 1 = every factual claim is supported by the CONTEXT (a reply without factual claims -
  a greeting, a decline, a question back - scores 1); 0.5 = a minor unsupported detail; 0 = a material unsupported claim.
- answer_relevance (0, 0.5 or 1): how directly the reply addresses the message (ignore correctness).
- hallucination (true/false): true if the reply states a specific fact (name, number, date, feature, price, step)
  found neither in the CONTEXT nor in the REFERENCE.
- abstained (true/false): the reply declines, says it cannot answer / has no information, or only refers to support.

{items}

Return exactly: {{"grades": [{{"id": "<id>", "answer_correctness": x, "faithfulness": x, "answer_relevance": x,
"hallucination": true|false, "abstained": true|false, "reason": "<one short sentence>"}}, ...]}}"""
ITEM = """=== ITEM {id} ===
MESSAGE: {question}
WHAT A GOOD REPLY DOES: {expected}
REFERENCE: {reference}
CONTEXT THE CHATBOT USED:
{context}
CHATBOT REPLY:
{answer}
"""


class QuotaExceeded(RuntimeError):
    pass


def load_cases() -> list[dict]:
    policy = {r["eval_id"]: r["expected_behavior"] for r in csv.DictReader(open(DATA / "final_eval_policy.csv",
                                                                                 encoding="utf-8"))}
    cases = []
    for name in ("evaluation_dataset.csv", "behaviour_cases.csv"):
        for r in csv.DictReader(open(DATA / name, encoding="utf-8")):
            flag = str(r.get("expect_refusal", "false")).lower()
            r["expected_behavior"] = policy.get(r["eval_id"]) or (
                "either" if flag == "either" else "abstain" if flag == "true" else "answer")
            r["set"] = "main" if name.startswith("evaluation") else "behaviour"
            cases.append(r)
    return cases


def _last_trace(trace_dir: Path) -> dict:
    files = sorted(trace_dir.glob("traces-*.jsonl"))
    if not files:
        return {}
    lines = files[-1].read_text(encoding="utf-8").splitlines()
    return json.loads(lines[-1]) if lines else {}


def _context(trace: dict, answer_type: str, answer: str) -> str:
    parts = [f"[{c.get('source', '').rsplit('/', 1)[-1]}] {c.get('text', '')}"
             for c in trace.get("ranking", []) if c.get("in_context")]
    parts += [f"[{d.get('doc', '')}] {d.get('text', '')}" for d in (trace.get("rewrites", {}) or {}).get("domain_context", [])]
    if not parts and answer_type.startswith("golden"):
        parts = [f"[approved answer {trace.get('golden_qid', '')}] {answer}"]
    return "\n\n".join(parts)


def _outage(trace: dict, rec: dict) -> bool:
    warnings = " ".join(str(w) for w in (trace.get("warnings") or rec.get("warnings") or []))
    return rec["answer_type"] in ("service_unavailable", "error") or "LLM unavailable" in warnings \
        or "llm_unavailable" in warnings


def phase_answers(cases: list[dict], answers_path: Path, pause: float) -> None:
    from backend.evaluation.run_evaluation import evaluate_row
    from backend.services.chat_service import ChatService

    answered = _load(answers_path)
    todo = [c for c in cases if c["eval_id"] not in answered]
    if not todo:
        return
    svc = ChatService()
    trace_dir = Path(os.environ["TRACE_DIR"])
    for n, c in enumerate(todo, 1):
        for attempt in range(7):
            t0 = time.perf_counter()
            row = evaluate_row(svc, c, 5, score_relevancy=False)
            trace = _last_trace(trace_dir)
            rec = {k: v for k, v in row.items() if not k.startswith("_") and k != "timings"}
            rec.update({"eval_id": c["eval_id"], "set": c["set"], "expected_behavior": c["expected_behavior"],
                        "reference": c.get("expected_answer", ""), "wall_ms": round((time.perf_counter() - t0) * 1000),
                        "model": trace.get("model", ""), "warnings": trace.get("warnings", []),
                        "domain_agent": (trace.get("rewrites", {}) or {}).get("domain_agent"),
                        "context": _context(trace, row["answer_type"], row["answer"])})
            if not _outage(trace, rec):
                break
            print(f"  {c['eval_id']}: model unavailable (attempt {attempt + 1}) - waiting", flush=True)
            if attempt == 6:
                raise QuotaExceeded("LLM (Groq quota / Ollama server) unavailable - resume later")
            time.sleep(75)
        with answers_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(f"[answer {n}/{len(todo)}] {c['eval_id']:5s} {rec['answer_type']:15s} {str(rec['model'])[:22]:22s} "
              f"{rec['wall_ms']/1000:.1f}s", flush=True)
        if not rec["answer_type"].startswith("golden") and rec["answer_type"] not in ("greeting", "out_of_scope"):
            time.sleep(pause)        # stay under the free tier's tokens-per-minute limit


def judge_batch(items: list[dict], key: str, model: str) -> dict:
    import httpx

    text = PROMPT.format(items="\n".join(ITEM.format(
        id=it["eval_id"], question=it["question"], expected=EXPECTED[it["expected_behavior"]],
        reference=it.get("reference") or "-", context=(it.get("context") or "(none)")[:7000],
        answer=it["answer"]) for it in items))
    body = {"contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                 "thinkingConfig": {"thinkingLevel": "low"}}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    last = ""
    for attempt in range(4):
        try:
            r = httpx.post(url, params={"key": key}, json=body, timeout=240)
        except httpx.HTTPError as exc:
            last = type(exc).__name__
            time.sleep(30)
            continue
        if r.status_code == 200:
            out = "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])
            obj, _ = json.JSONDecoder().raw_decode(out[out.find("{"):])
            return {str(g.get("id")): g for g in obj.get("grades", [])}
        last = f"{r.status_code}: {r.text[:160]}"
        if r.status_code == 429 and "PerDay" in r.text:
            raise QuotaExceeded(f"{model}: daily limit")
        if r.status_code in (429, 500, 503):
            time.sleep(30 * (attempt + 1))
            continue
        raise RuntimeError(f"{model} {last}")
    raise RuntimeError(f"{model} busy: {last}")


def judge_batch_local(items: list[dict], url: str, model: str) -> dict:
    """Same rubric as judge_batch, graded by a model on our own Ollama server (no daily limit)."""
    import httpx

    text = PROMPT.format(items="\n".join(ITEM.format(
        id=it["eval_id"], question=it["question"], expected=EXPECTED[it["expected_behavior"]],
        reference=it.get("reference") or "-", context=(it.get("context") or "(none)")[:7000],
        answer=it["answer"]) for it in items))
    body = {"model": model, "stream": False, "format": "json", "think": False, "keep_alive": "30m",
            "messages": [{"role": "user", "content": text}],
            "options": {"temperature": 0, "num_ctx": 32768, "num_predict": 300 * len(items) + 200}}
    last = ""
    for attempt in range(4):
        try:
            r = httpx.post(f"{url.rstrip('/')}/api/chat", json=body, timeout=600)
        except httpx.HTTPError as exc:
            last = type(exc).__name__
            time.sleep(20)
            continue
        if r.status_code == 200:
            out = r.json()["message"]["content"]
            try:
                obj, _ = json.JSONDecoder().raw_decode(out[out.find("{"):])
                return {str(g.get("id")): g for g in obj.get("grades", [])}
            except (ValueError, AttributeError):
                last = "invalid JSON"
                continue
        last = f"{r.status_code}: {r.text[:160]}"
        time.sleep(20)
    raise RuntimeError(f"local judge {model}: {last}")


def phase_judge_local(cases: list[dict], answers_path: Path, grades_path: Path, url: str, model: str) -> None:
    answered, graded = _load(answers_path), _load(grades_path)
    todo = [answered[c["eval_id"]] for c in cases if c["eval_id"] in answered and c["eval_id"] not in graded]
    for i in range(0, len(todo), LOCAL_BATCH):
        batch = todo[i:i + LOCAL_BATCH]
        grades = judge_batch_local(batch, url, model)
        for rec in batch:                          # an item the judge dropped is graded on its own
            if rec["eval_id"] not in grades:
                grades.update(judge_batch_local([rec], url, model))
        with grades_path.open("a", encoding="utf-8") as f:
            for rec in batch:
                g = grades.get(rec["eval_id"])
                if g:
                    f.write(json.dumps({"eval_id": rec["eval_id"], "judge": model, "verdict": g},
                                       ensure_ascii=False) + "\n")
        print(f"[judged {min(i + LOCAL_BATCH, len(todo))}/{len(todo)}] {model}", flush=True)


def phase_judge(cases: list[dict], answers_path: Path, grades_path: Path, key: str) -> None:
    answered, graded = _load(answers_path), _load(grades_path)
    todo = [answered[c["eval_id"]] for c in cases if c["eval_id"] in answered and c["eval_id"] not in graded]
    judges = list(JUDGES)
    i = 0
    while i < len(todo):
        if not judges:
            raise QuotaExceeded("all Gemini judges reached their daily limit - resume tomorrow")
        batch = todo[i:i + BATCH]
        try:
            grades = judge_batch(batch, key, judges[0])
            for rec in batch:                      # the judge sometimes drops items from a big batch: redo singly
                if rec["eval_id"] not in grades:
                    time.sleep(6)
                    grades.update(judge_batch([rec], key, judges[0]))
        except QuotaExceeded:
            print(f"  judge {judges[0]} daily limit - switching", flush=True)
            judges.pop(0)
            continue
        with grades_path.open("a", encoding="utf-8") as f:
            for rec in batch:
                g = grades.get(rec["eval_id"])
                if g:
                    f.write(json.dumps({"eval_id": rec["eval_id"], "judge": judges[0], "verdict": g},
                                       ensure_ascii=False) + "\n")
        print(f"[judged {min(i + BATCH, len(todo))}/{len(todo)}] {judges[0]}", flush=True)
        i += BATCH
        time.sleep(6)


def _load(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["eval_id"]] = rec
    return out


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def _pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))]) if xs else None


def summarise(cases: list[dict], answers: dict, grades: dict) -> dict:
    recs = []
    for c in cases:
        a = answers.get(c["eval_id"])
        if not a:
            continue
        v = (grades.get(c["eval_id"]) or {}).get("verdict")
        if v is not None and a["expected_behavior"] == "answer" and v.get("abstained") \
                and float(v.get("answer_correctness") or 0) > 0:
            v = v | {"answer_correctness": 0.0, "rubric_override": True}     # a decline on an answerable question
        recs.append(a | {"verdict": v})
    judged = [r for r in recs if r["verdict"]]
    answerable = [r for r in recs if r["expected_behavior"] == "answer"]
    ret = [r for r in answerable if r.get("recall_at_k") is not None]
    g = lambda r, k: (r["verdict"] or {}).get(k)
    by_beh, by_cat = {}, {}
    for key, store in (("expected_behavior", by_beh), ("category", by_cat)):
        for val in sorted({r[key] for r in judged}):
            rs = [r for r in judged if r[key] == val]
            store[val] = {"n": len(rs), "correctness": _mean(g(r, "answer_correctness") for r in rs),
                          "pass_rate": _mean(1.0 if float(g(r, "answer_correctness") or 0) >= 1 else 0.0 for r in rs),
                          "faithfulness": _mean(g(r, "faithfulness") for r in rs),
                          "hallucination_rate": _mean(1.0 if g(r, "hallucination") else 0.0 for r in rs)}
    llm = [r for r in recs if r["answer_type"] in ("generated", "general")]
    worst = sorted([r for r in judged if float(g(r, "answer_correctness") or 0) < 1 or g(r, "hallucination")],
                   key=lambda r: (float(g(r, "answer_correctness") or 0), not g(r, "hallucination")))
    return {
        "questions_answered": len(recs), "questions_total": len(cases), "questions_judged": len(judged),
        "complete": len(recs) == len(cases) and len(judged) == len(cases),
        "retrieval": {"n": len(ret), "recall_at_5": _mean(r["recall_at_k"] for r in ret),
                      "precision_at_5": _mean(r.get("precision_at_k") for r in ret),
                      "mrr": _mean(r.get("mrr") for r in ret), "ndcg_at_5": _mean(r.get("ndcg_at_k") for r in ret),
                      "context_precision": _mean(r.get("context_precision") for r in ret),
                      "precision_sent": _mean(r.get("precision_sent") for r in ret),
                      "context_recall_key_facts": _mean(r.get("context_recall") for r in ret),
                      "routing_accuracy": _mean(1.0 if r.get("routing_correct") else 0.0 for r in recs if r["set"] == "main")},
        "generation": {"answer_correctness": _mean(g(r, "answer_correctness") for r in judged),
                       "pass_rate": _mean(1.0 if float(g(r, "answer_correctness") or 0) >= 1 else 0.0 for r in judged),
                       "faithfulness": _mean(g(r, "faithfulness") for r in judged),
                       "answer_relevance": _mean(g(r, "answer_relevance") for r in judged),
                       "hallucination_rate": _mean(1.0 if g(r, "hallucination") else 0.0 for r in judged),
                       "hallucination_rate_llm_answers": _mean(1.0 if g(r, "hallucination") else 0.0
                                                               for r in judged if r["answer_type"] == "generated"),
                       "false_decline_rate": _mean(1.0 if g(r, "abstained") else 0.0
                                                   for r in judged if r["expected_behavior"] == "answer"),
                       "word_correctness_key_facts": _mean(r.get("correctness") for r in answerable)},
        "by_expected_behaviour": by_beh, "by_category": by_cat,
        "operations": {"approved_answers": sum(1 for r in recs if r["answer_type"].startswith("golden")),
                       "llm_answers": len(llm),
                       "domain_agent_used": sum(1 for r in recs if r.get("domain_agent")),
                       "latency_p50_ms": _pct([r.get("latency_ms") for r in recs], 0.5),
                       "latency_p95_ms": _pct([r.get("latency_ms") for r in recs], 0.95),
                       "avg_tokens_per_question": _mean((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0)
                                                        for r in recs),
                       "models": sorted({str(r.get("model")) for r in llm
                                         if "/" in str(r.get("model")) or ":" in str(r.get("model"))}),
                       "latency_llm_p50_ms": _pct([r.get("latency_ms") for r in llm], 0.5),
                       "latency_llm_p95_ms": _pct([r.get("latency_ms") for r in llm], 0.95),
                       "cost_usd": 0.0},
        "worst": [{"id": r["eval_id"], "category": r["category"], "expected": r["expected_behavior"],
                   "question": r["question"], "answer_type": r["answer_type"], "answer": r["answer"][:400],
                   "correctness": g(r, "answer_correctness"), "hallucination": g(r, "hallucination"),
                   "reason": g(r, "reason")} for r in worst[:30]],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="only rebuild the summary from saved results")
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between LLM questions")
    ap.add_argument("--ollama", default="", help="evaluate this self-hosted Ollama model instead of Groq")
    ap.add_argument("--ollama-url", default="", help="Ollama server, e.g. http://<gpu-server>:11434")
    ap.add_argument("--tag", default="", help="suffix for the results folder, e.g. nomic (another embedding model)")
    ap.add_argument("--judge-ollama", default="", help="grade with this model on the Ollama server instead of "
                    "Gemini (no daily limit); its grades go to grades_<model>.jsonl / summary_<model>.json")
    ap.add_argument("--judge-url", default="", help="Ollama server for --judge-ollama (default: --ollama-url)")
    args = ap.parse_args()
    global OUT
    if args.ollama:
        OUT = ROOT / "reports" / "final_eval_local" / (args.ollama.replace(":", "_").replace("/", "_")
                                                        + (f"_{args.tag}" if args.tag else ""))
        os.environ.update({"EVAL_LLM_PROVIDER": "ollama", "OLLAMA_MODEL": args.ollama, "OLLAMA_FALLBACK_MODELS": "",
                           "LLM_FAILOVER_ENABLED": "false", "LLM_FALLBACK_PROVIDER": "",
                           "LLM_TIMEOUT_SECONDS": os.environ.get("LLM_TIMEOUT_SECONDS", "180")})
        if args.ollama_url:
            os.environ["OLLAMA_BASE_URL"] = args.ollama_url
        if "--pause" not in sys.argv:
            args.pause = 0.0                  # own server: no tokens-per-minute limit
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.update({"TRACE_DIR": str(OUT / "traces"), "TRACE_ENABLED": "true", "TOKEN_BUDGET_ENABLED": "false",
                       "RESPONSE_CACHE_ENABLED": "false",
                       # the Claude key in .env has no credit: go straight to the free Groq models it falls back to
                       "LLM_PROVIDER": os.environ.get("EVAL_LLM_PROVIDER", "openai")})
    from dotenv import dotenv_values

    key = os.environ.get("GEMINI_API_KEY") or dotenv_values(ROOT / ".env").get("GEMINI_API_KEY")
    cases = load_cases()
    answers_path, grades_path = OUT / "answers.jsonl", OUT / "grades.jsonl"
    summary_path = OUT / "summary.json"
    if args.judge_ollama:
        jtag = args.judge_ollama.replace(":", "_").replace("/", "_")
        grades_path, summary_path = OUT / f"grades_{jtag}.jsonl", OUT / f"summary_{jtag}.json"
    code = 0
    if not args.report:
        try:
            phase_answers(cases, answers_path, args.pause)
            if args.judge_ollama:
                phase_judge_local(cases, answers_path, grades_path,
                                  args.judge_url or args.ollama_url or "http://localhost:11434", args.judge_ollama)
            else:
                if not key:
                    raise SystemExit("GEMINI_API_KEY missing")
                phase_judge(cases, answers_path, grades_path, key)
        except QuotaExceeded as exc:
            print(f"STOPPED: {exc}", flush=True)
            code = 3 if "LLM" in str(exc) else 4
    summary = summarise(cases, _load(answers_path), _load(grades_path))
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("questions_answered", "questions_judged", "questions_total", "complete")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
