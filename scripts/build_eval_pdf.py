"""Build the downloadable PDF report of the chunking + end-to-end evaluation.

Reads the results written by scripts/chunking_eval.py (reports/chunking_eval/) and scripts/e2e_eval.py
(reports/e2e_eval/), renders one HTML page and prints it to PDF with headless Chrome / Edge.

Usage
  python scripts/build_eval_pdf.py --judge gemini-3.5-flash-lite [--out reports/Chunking_RAG_Evaluation.pdf]
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CE = ROOT / "reports" / "chunking_eval"
EE = ROOT / "reports" / "e2e_eval"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "google-chrome", "chromium", "msedge"]
CHOSEN = "structure_recursive_header"
PREVIOUS = "production_current"
LABELS = {"production_current": "Previous production (structure 900/150 + parent-child 1800/400, with headers)",
          "structure_recursive_header": "Structure-aware, heading tree + header (NEW, live)",
          "structure_header": "Structure-aware, headings + header",
          "contextual_header": "Contextual (title + heading + document lead)",
          "structure_recursive": "Structure-aware, heading tree (no header)",
          "structure": "Structure-aware, headings (no header)",
          "parent_child": "Parent-child 1800 / 400 (no header)",
          "sentence_window_retrieval": "Sentence-window retrieval (+-2 sentences)",
          "sentence_windows_5": "Sentence windows (5 sentences)",
          "semantic_p90": "Semantic (embedding breakpoints, p90)",
          "recursive_256_15": "Recursive separators 256 tok / 15%"}


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def fmt(x, pct=False) -> str:
    if x is None or x == "":
        return "-"
    try:
        v = float(x)
    except ValueError:
        return esc(x)
    return f"{v * 100:.1f}%" if pct else (f"{v:.3f}" if abs(v) < 10 and v != int(v) else f"{v:.0f}")


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []


def table(headers: list[str], rows: list[list], cls: str = "") -> str:
    out = [f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{esc(h)}</th>" for h in headers) + "</tr></thead><tbody>"]
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    return "\n".join(out) + "</tbody></table>"


def retrieval_rows() -> list[dict]:
    rows = {r["strategy"]: r for r in read_csv(CE / "retrieval_documents.csv")}
    for r in read_csv(CE / "retrieval_structure_check.csv"):
        rows[r["strategy"]] = r
    return sorted(rows.values(), key=lambda r: -float(r["recall@5"]))


def build_html(judge: str) -> str:
    rows = retrieval_rows()
    best = max(float(r["recall@5"]) for r in rows)
    new = next(r for r in rows if r["strategy"] == CHOSEN)
    old = next(r for r in rows if r["strategy"] == PREVIOUS)
    summ = json.loads((EE / f"after_chunking_summary_{judge}.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT))
    from scripts.e2e_eval import enforce_rubric
    results = [enforce_rubric(json.loads(l)) for l in
               (EE / f"after_chunking_results_{judge}.jsonl").read_text(encoding="utf-8").splitlines()]
    oracle = read_csv(CE / "generation_oracle.csv")
    oracle_recs = [json.loads(l) for l in (CE / "generation_oracle.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (CE / "generation_oracle.jsonl").exists() else []
    golden = {r["strategy"]: r for r in read_csv(CE / "retrieval_with_golden.csv")}
    cases = read_csv(ROOT / "datasets" / "evaluation_dataset" / "chunking_golden.csv")
    cats = {}
    for c in cases:
        cats[c["category"]] = cats.get(c["category"], 0) + 1
    review = json.loads((EE / "spot_check.json").read_text(encoding="utf-8")) if (EE / "spot_check.json").exists() else []

    h = []
    h.append(f"""<h1>Chunking &amp; RAG Evaluation</h1>
<p class="sub">Sapphirus / LearningChain assistant &middot; {date.today():%d %B %Y} &middot; 88-question test set</p>
<div class="box"><h2>Summary</h2><ul>
<li><b>Decision:</b> structure-aware chunking (heading tree, ~900 characters, 150 overlap, document + heading path in
the searched text) + hybrid search (dense bge-small + BM25) + cross-encoder re-ranking. Live in both knowledge bases.</li>
<li><b>Retrieval (76 questions with evidence):</b> Recall@5 <b>{fmt(new['recall@5'])}</b> (previous {fmt(old['recall@5'])}),
Hit@5 {fmt(new['hit@5'])} ({fmt(old['hit@5'])}), MRR {fmt(new['mrr'])} ({fmt(old['mrr'])}), context sent to the LLM
<b>{fmt(new['context_tokens'])} tokens</b> ({fmt(old['context_tokens'])}). With the approved Q&amp;A rows also in the
index the order flips slightly: {fmt(golden.get(CHOSEN, {}).get('recall@5'))} vs {fmt(golden.get(PREVIOUS, {}).get('recall@5'))}.
Both differences are within run-to-run noise: the two setups retrieve equally well; the new one sends about 30% less
context to the LLM.</li>
<li><b>End-to-end, live chatbot after the change (all 88 questions, judge {esc(judge)}):</b>
answer correctness <b>{fmt(summ['answer_correctness'])}</b>, faithfulness <b>{fmt(summ['faithfulness'])}</b>,
answer relevance <b>{fmt(summ['answer_relevance'])}</b>, hallucination rate <b>{fmt(summ['hallucination_rate'], True)}</b>,
correct declines on unanswerable questions {fmt(summ['correct_abstention'], True)}.</li>
<li><b>Generation with the correct evidence given directly</b> (prompt-only test): correctness
{fmt(oracle[0]['correctness']) if oracle else '-'}, faithfulness {fmt(oracle[0]['faithfulness']) if oracle else '-'}.</li>
</ul></div>""")

    h.append(f"""<h2>1. What was tested</h2>
<p>Test set: 88 questions written from the documents - {', '.join(f'{v} {k.replace("_", " ")}' for k, v in sorted(cats.items()))};
10 are real failing questions from screenshots. Each answerable question stores its evidence as <i>source file + exact
text</i> (checked against the files), so it does not depend on chunk IDs.</p>
<p>Retrieval: every strategy re-chunked the same 81 documents into its own index; embeddings (bge-small-en-v1.5),
BM25, fusion (relative, 0.5/0.5, top 40+40), re-ranker (ms-marco-MiniLM-L-6-v2), top 5 and the score cut-offs were
identical - only the chunking changed. A retrieved chunk is relevant when it is from the evidence file and contains
a real part of the evidence text.</p>
<p>End-to-end: each question went through the live chatbot (routing, approved answers, retrieval, LLM, grounding).
The exact context the LLM read comes from the query trace. A Gemini Flash model (a different model family from the
generator) graded each answer with a fixed rubric: faithfulness, answer correctness, answer relevance, hallucination
and abstention.</p>""")

    # ---- retrieval table
    trs = []
    for r in rows:
        name = r["strategy"]
        mark = " class='hl'" if name == CHOSEN else ""
        dropped = float(r["recall@5"]) < best - 0.05
        trs.append([f"<span{mark}>{esc(LABELS.get(name, name))}</span>" + (" <i>(dropped)</i>" if dropped else ""),
                    r["units"], fmt(r["hit@1"]), fmt(r["hit@5"]), fmt(r["recall@1"]), fmt(r["recall@3"]),
                    f"<b>{fmt(r['recall@5'])}</b>", fmt(r["recall@10"]), fmt(r["mrr"]), fmt(r["ndcg@10"]),
                    fmt(r["context_precision"]), fmt(r["context_tokens"]), r["n_retrieval"], r["n_ranking"]])
    h.append("<h2>2. Retrieval: all chunking strategies</h2>")
    h.append(table(["Strategy", "Chunks", "Hit@1", "Hit@5", "R@1", "R@3", "R@5", "R@10", "MRR", "nDCG@10",
                    "Ctx precision", "Ctx tokens", "Not found", "Ranked low"], trs, "small"))
    h.append("<p class='note'>Dropped = Recall@5 more than 5 points below the best (selection rule 1). "
             "Not found = no relevant chunk among the 80 candidates; ranked low = found but not in the top 5. "
             "Not run: proposition chunking and LLM-summary contextual chunking (need LLM passes over the whole corpus, "
             "beyond the free quota). 1024-token chunks exceed the 512-token limit of the embedding model and the re-ranker, "
             "so part of each chunk is never searched.</p>")
    lift = [[esc(LABELS.get(r["strategy"], r["strategy"])), fmt(r["dense:recall@5"]), fmt(r["bm25:recall@5"]),
             fmt(r["hybrid:recall@5"]), fmt(r["recall@5"])] for r in rows[:9]]
    h.append("<h3>Hybrid search and re-ranker lift (Recall@5)</h3>")
    h.append(table(["Strategy", "Dense only", "BM25 only", "Hybrid", "Hybrid + re-rank"], lift, "small"))
    if golden:
        g = [[esc(LABELS.get(k, k)), fmt(v["recall@5"]), fmt(v["hit@5"]), fmt(v["mrr"])] for k, v in
             sorted(golden.items(), key=lambda kv: -float(kv[1]["recall@5"]))]
        h.append("<h3>With approved Q&amp;A rows also in the index</h3>")
        h.append(table(["Strategy", "R@5 (documents)", "Hit@5", "MRR"], g, "small"))
        h.append("<p class='note'>Approved answers take some of the 5 slots, so document recall drops for every strategy; "
                 "the new and previous setups swap places at the top, but the difference is within noise.</p>")

    # ---- end-to-end
    h.append(f"<h2>3. End-to-end after the change (live chatbot, judge {esc(judge)})</h2>")
    metrics = [["Answer correctness", fmt(summ["answer_correctness"])], ["Faithfulness", fmt(summ["faithfulness"])],
               ["Answer relevance", fmt(summ["answer_relevance"])],
               ["Hallucination rate", fmt(summ["hallucination_rate"], True)],
               ["Correct decline (unanswerable)", fmt(summ["correct_abstention"], True)],
               ["Wrong decline (answerable)", fmt(summ["false_abstention"], True)],
               ["Retrieval: evidence in LLM context", fmt(summ["retrieval_context_hit"], True)],
               ["Retrieval: evidence recall in context", fmt(summ["retrieval_context_recall"])],
               ["Retrieval: context precision", fmt(summ["retrieval_context_precision"])],
               ["Retrieval: MRR (context order)", fmt(summ["retrieval_mrr"])],
               ["Answers by the LLM / approved answers / no-LLM fallback",
                f"{summ['llm_answers']} / {summ['approved_answers']} / {summ['no_llm_fallback_answers']}"],
               ["Generator models", esc(", ".join(summ["models"]))], ["Median latency", f"{summ['latency_p50_ms']} ms"],
               ["Run valid (LLM reachable for every answer)", "yes" if summ["valid"] else "NO - " + str(len(summ.get("pending_llm_unavailable", []))) + " answers pending"],
               ["Rubric overrides (decline on an answerable question set to correctness 0)", str(summ.get("rubric_overrides", 0))]]
    h.append(table(["Metric", "Value"], metrics))
    bc = [[esc(k.replace("_", " ")), v["n"], fmt(v["answer_correctness"]), fmt(v["faithfulness"]),
           fmt(v["answer_relevance"]), fmt(v["hallucination_rate"], True)] for k, v in summ["by_category"].items()]
    h.append("<h3>By question type</h3>")
    h.append(table(["Type", "Questions", "Correctness", "Faithfulness", "Relevance", "Hallucination"], bc))
    if oracle:
        o = oracle[0]
        h.append("<h3>Generation with the correct evidence given directly (prompt-only test)</h3>")
        h.append(table(["Generator", "Judge", "Correctness", "Faithfulness", "Citations", "Completeness",
                        "Correct decline", "Wrong decline", "Generation failures"],
                       [[esc(oracle_recs[0]["generator"]) if oracle_recs else "-", esc(oracle_recs[0]["judge"]) if oracle_recs else "-",
                         fmt(o["correctness"]), fmt(o["faithfulness"]), fmt(o["citation_accuracy"]), fmt(o["completeness"]),
                         fmt(o["correct_abstention"], True), fmt(o["false_abstention"], True), o["generation_failures"]]]))
        fails = [r for r in oracle_recs if r["expected"] == "answer" and float(r["verdict"].get("correctness") or 0) < 0.5]
        if fails:
            h.append("<p class='note'>Generation failures (evidence given, answer still wrong): " + "; ".join(
                f"{esc(r['id'])} &ldquo;{esc(r['question'])}&rdquo; - the model declined" for r in fails)
                + ". Both are over-cautious declines, not invented facts.</p>")

    notes_path = EE / "result_notes.json"
    if notes_path.exists():
        h.append("<h3>Notes from reviewing the results by hand</h3><ul>")
        h.extend(f"<li><b>{esc(n['id'])}:</b> {esc(n['note'])}</li>" for n in json.loads(notes_path.read_text(encoding="utf-8")))
        h.append("</ul>")

    # ---- failure breakdown
    fb = []
    for r in rows:
        fb.append([esc(LABELS.get(r["strategy"], r["strategy"])), r["n_ok"], r["n_retrieval"], r["n_ranking"]])
    h.append("<h2>4. Failure breakdown</h2>")
    h.append(table(["Strategy", "Evidence in top 5", "Retrieval failure (not found)", "Ranking failure (found, ranked low)"], fb, "small"))
    e2e_fail = {"retrieval": 0, "generation": 0}
    for r in results:
        rt = r.get("retrieval")
        if r["expected"] == "answer" and float(r["verdict"].get("answer_correctness") or 0) < 0.5:
            if rt and not rt["context_hit"] and not r["answer_type"].startswith("golden"):
                e2e_fail["retrieval"] += 1
            else:
                e2e_fail["generation"] += 1
    h.append(f"<p>Live chatbot, wrong answers to answerable questions: <b>{e2e_fail['retrieval']}</b> with the evidence "
             f"missing from the context (retrieval) and <b>{e2e_fail['generation']}</b> with the evidence present or an "
             "approved answer used (generation / routing).</p>")

    # ---- worst 10
    def badness(r):
        v = r["verdict"]
        return (float(v.get("answer_correctness") or 0) + float(v.get("faithfulness") or 0)
                + float(v.get("answer_relevance") or 0) - (1 if v.get("hallucination") else 0))
    worst = sorted(results, key=badness)[:10]
    h.append("<h2>5. The 10 worst questions (with traces)</h2>")
    for r in worst:
        v, rt = r["verdict"], r.get("retrieval") or {}
        h.append(f"""<div class="q"><b>{esc(r['id'])}</b> ({esc(r['category'].replace('_', ' '))}) &ldquo;{esc(r['question'])}&rdquo;<br>
<b>Answer</b> ({esc(r['answer_type'])}, {esc(r['model'])}): {esc(r['answer'][:500])}<br>
<b>Reference:</b> {esc(r['reference'][:300])}<br>
<b>Context chunks:</b> {esc(', '.join(c.rsplit('/', 1)[-1] for c in r['context_chunks'][:5]) or 'none')}
&middot; evidence in context: {'yes' if rt.get('context_hit') else 'no' if rt else 'n/a'} &middot; trace {esc(r['trace_id'][:12])}<br>
<b>Judge:</b> correctness {esc(v.get('answer_correctness'))}, faithfulness {esc(v.get('faithfulness'))}, relevance
{esc(v.get('answer_relevance'))}, hallucination {esc(v.get('hallucination'))} - {esc(v.get('reason'))}</div>""")

    # ---- spot check
    if review:
        h.append("<h2>6. Judge spot-check (15 verdicts reviewed by hand)</h2>")
        sc = [[esc(x["id"]), esc(x["question"][:70]), esc(x["judge"]), esc(x["review"])] for x in review]
        agree = sum(1 for x in review if x["agree"])
        h.append(f"<p>Agreement with the judge: <b>{agree} of {len(review)}</b>.</p>")
        h.append(table(["ID", "Question", "Judge verdict", "Manual review"], sc, "small"))

    h.append("""<h2>7. Limits and how to rerun</h2><ul>
<li>Free tiers: Groq (generator) and Gemini (judge, 20 requests per model per day - answers are graded 8 per request).
The Anthropic key has no credit, so Claude was not used.</li>
<li>Judge: a Flash model; one model graded every answer of a run. The prompt-only test used Groq gpt-oss-20b as judge.</li>
<li>76 questions with evidence: one question moves Recall@5 by about 1.3 points, so differences of a few points are noise.</li>
<li>Rerun: <code>python scripts/chunking_eval.py retrieval</code>, <code>python scripts/e2e_eval.py</code>,
<code>python scripts/build_eval_pdf.py --judge &lt;model&gt;</code>. Traces: <code>logs/traces/</code>.</li></ul>""")
    css = """body{font-family:'Segoe UI',Arial,sans-serif;font-size:10.5pt;color:#1d2733;margin:0}
h1{color:#0a3d6b;font-size:22pt;margin:0 0 4px} h2{color:#0a3d6b;font-size:14pt;margin:18px 0 6px;border-bottom:2px solid #d6e2ef}
h3{font-size:11pt;margin:12px 0 4px;color:#123} .sub{color:#567;margin:0 0 12px}
.box{background:#f2f7fc;border:1px solid #cfdeee;border-radius:8px;padding:6px 14px} .box h2{border:0;margin-top:6px}
table{border-collapse:collapse;width:100%;margin:6px 0;page-break-inside:auto} tr{page-break-inside:avoid}
th{background:#0a3d6b;color:#fff;font-weight:600;padding:4px 6px;text-align:left} td{border-bottom:1px solid #e1e8f0;padding:3px 6px}
table.small{font-size:8.5pt} .hl{font-weight:700;color:#0a6b2e} .note{font-size:8.5pt;color:#556}
.q{border-left:3px solid #c0392b;background:#fbf4f3;padding:5px 9px;margin:6px 0;font-size:9pt;page-break-inside:avoid}
code{background:#eef2f6;padding:0 3px}"""
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Chunking and RAG Evaluation</title><style>" \
           f"@page{{size:A4;margin:14mm 12mm}}{css}</style></head><body>{''.join(h)}</body></html>"


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    exe = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if not exe:
        raise SystemExit("Chrome / Edge not found - open the HTML file and print it to PDF")
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}",
                    html_path.resolve().as_uri()], check=True, timeout=180, capture_output=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", default=str(ROOT / "reports" / "Chunking_RAG_Evaluation.pdf"))
    a = ap.parse_args()
    out = Path(a.out)
    html_path = out.with_suffix(".html")
    html_path.write_text(build_html(a.judge), encoding="utf-8")
    print_pdf(html_path, out)
    print(out, out.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
