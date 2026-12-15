"""Diagram 19 - present architecture: only the pipeline that runs in the code today (same style as diagram 16).

Reuses the icon <defs> of docs/diagrams/16_*.svg. Writes 19_Chatbot_Present_Pipeline_Architecture.svg and .html.
Run: python scripts/diagrams/make_19_present_architecture.py
"""
from __future__ import annotations

import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "docs" / "diagrams"
SRC = (D / "16_Chatbot_Automated_Target_Architecture.svg").read_text(encoding="utf-8")
W, H = 1600, 1175

style = re.search(r"<style>.*?</style>", SRC, re.S).group(0).replace("1600px 1290px", f"{W}px {H}px")
defs = re.search(r"<defs>.*?</defs>", SRC, re.S).group(0)
out: list[str] = []
add = out.append
e = lambda s: escape(s, quote=False)


def badge(cx, cy, n, fill="#13294b"):
    fs = 11.5 if len(str(n)) < 3 else 9.5
    add(f'<circle cx="{cx}" cy="{cy}" r="11" fill="{fill}"/><text x="{cx}" y="{cy + 3.5}" text-anchor="middle" '
        f'font-size="{fs}" font-weight="700" fill="#ffffff">{n}</text>')


def card(x, y, w, h, n, icon, title, lines, tsize=12.5, ssize=10.4, isize=48, gap=15, box=True):
    if box:
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#d5dde8" '
            f'stroke-width="1.4" filter="url(#sh)"/>')
    cx = x + w / 2
    add(f'<use href="#{icon}" x="{cx - isize / 2}" y="{y + 12}" width="{isize}" height="{isize}"/>')
    ty = y + 12 + isize + 18
    add(f'<text x="{cx}" y="{ty}" text-anchor="middle" class="t" font-size="{tsize}">{e(title)}</text>')
    for i, ln in enumerate(lines):
        add(f'<text x="{cx}" y="{ty + 17 + i * gap}" text-anchor="middle" class="s" font-size="{ssize}">{e(ln)}</text>')
    if n is not None:
        badge(x + 16, y + 16, n)


def group(x, y, w, h, label, lx=None):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" class="red" stroke-dasharray="8 6"/>')
    add(f'<text x="{lx if lx else x + w / 2}" y="{y - 9}" text-anchor="middle" class="h">{e(label)}</text>')


def arrow(d, cls="flow", dash=False, red=False, width=None):
    extra = ' stroke-dasharray="5 4"' if dash else ""
    sw = f' stroke-width="{width}"' if width else ""
    add(f'<path d="{d}" class="{"red" if red else cls}"{extra}{sw} marker-end="url(#{"ar" if red else "a"})"/>')


def label(x, y, t, anchor="middle", color="#4a5872", size=11.5, italic=False):
    it = ' font-style="italic"' if italic else ""
    add(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}"{it}>{e(t)}</text>')


# ---------------- header ----------------
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
add('<text x="30" y="44" font-size="27" font-weight="800" fill="#13294b">Sapphirus Chatbot – Present Architecture '
    '(as implemented) &amp; Technology</text>')
add('<text x="32" y="68" class="s" font-size="13.5">Only what runs in the code today · technology under each '
    'component · numbers follow the order of a request</text>')

# ---------------- row 1: data in, triggers, config, developers ----------------
group(30, 104, 1050, 160, "DATA IN · THREE SOURCES")
data = [
    ("folder", "Source Files", ["knowledge_bases/<kb>/", "datasets/ (FAQ, Q&A CSV)", "CSV · XLSX · PDF · DOCX · MD"]),
    ("shield", "Admin Upload", ["admin.html · FastAPI", "roles per file · validated", "queued as a job"]),
    ("globe", "Website Pages", ["product sitemaps (YAML)", "trafilatura · Firecrawl", "signed HMAC webhook"]),
]
for i, (ic, t, ls) in enumerate(data):
    card(42 + i * 345, 116, 330, 136, i + 1, ic, t, ls, ssize=11)

group(1120, 104, 450, 160, "SAFETY LIMITS IN THE CODE")
for i, t in enumerate(["• Answers only from the documents; every fact cited",
                       "• Out-of-scope questions get a fixed, polite reply",
                       "• Token budget: 200K per user · 1M per product per 24 h",
                       "• Rate limit 30 requests / min · uploads validated",
                       "• Every agent can be switched off with a flag"]):
    label(1140, 136 + i * 25, t, anchor="start", color="#13294b", size=12)

# ---------------- row 2: ingestion pipeline + stores ----------------
group(30, 330, 1050, 220, "INGESTION PIPELINE · BACKGROUND WORKER (ingestion/)", lx=480)
add('<path d="M120 264 V334" stroke="#1f4e8c" stroke-width="10" fill="none"/><path d="M106 332 L134 332 L120 352 z" fill="#1f4e8c"/>')
label(134, 300, "new / changed files", anchor="start")
steps = [
    ("worker", "Load & Extract", ["PyMuPDF · pandas", "openpyxl · python-docx", "tables kept · OCR off"], 4),
    ("layers", "Clean & Chunk", ["text cleaner · dedupe", "structure-aware chunks", "injection scan"], 5),
    ("brain", "Embed", ["bge-small-en-v1.5", "sentence-transformers", "local CPU · $0"], 6),
    ("db", "Store & Register", ["pgvector collection per KB", "registry: hash · version", "ACL roles · KB revision"], 7),
]
for i, (ic, t, ls, n) in enumerate(steps):
    x = 60 + i * 255
    card(x, 360, 210, 165, n, ic, t, ls, tsize=13.5, ssize=11.2, box=False)
    if i < 3:
        arrow(f"M{x + 210} 400 H{x + 251}")
label(555, 540, "runs on upload, CLI sync or the 6-hourly web monitor · changed files only (hash check) · old chunks replaced",
      size=11.5, italic=True)

card(1120, 330, 210, 220, 8, "db", "Knowledge Stores",
     ["PostgreSQL + pgvector:", "company + products vectors", "BM25 keyword index (rank-bm25)",
      "app tables: documents · Q&A", "chat history · feedback · audit"], tsize=13.5, ssize=11, gap=16)
card(1360, 330, 210, 220, 9, "switch", "LLM Providers",
     ["Groq · OpenAI Python SDK", "gpt-oss-120b → gpt-oss-20b", "all down → extractive answer",
      "Claude configured first", "(skipped: no credit)"], tsize=13.5, ssize=11, gap=16)
arrow("M1080 440 H1116")

# ---------------- row 3: users, channel, RAG pipeline ----------------
add('<use href="#person" x="40" y="680" width="56" height="56"/>')
badge(46, 668, 10)
add('<text x="68" y="756" text-anchor="middle" class="t" font-size="14">Users</text>')
label(68, 773, "clients · team", size=11.5)
add('<rect x="122" y="620" width="170" height="210" rx="14" fill="#ffffff" stroke="#13294b" stroke-width="2.2" '
    'filter="url(#sh)"/>')
card(122, 628, 170, 200, 11, "chat", "Chat Channels",
     ["chat.html · widget.js", "Streamlit app", "Open WebUI (OpenAI API)", "FastAPI + Uvicorn", "token auth · rate limit"],
     tsize=13.5, ssize=10.6, box=False)
arrow("M98 700 H118")
arrow("M120 724 H100")

group(312, 610, 1270, 230, "RAG PIPELINE · PER QUESTION (chat_service.py)", lx=560)
rag = [
    ("shield", "Guard", ["prompt-injection", "block · PII masked", "token budget"]),
    ("workflow", "Understand", ["greeting · typo", "follow-up rewrite", "router: KB + ACL"]),
    ("gate", "Scope Check", ["general question →", "'only LearningChain", "+ Sapphirus' reply"]),
    ("layers", "Approved Q&A", ["match ≥ 0.78 →", "verbatim reply", "no LLM call"]),
    ("robot", "Planner Agent", ["search rewrites", "multi-part split", "1 LLM call"]),
    ("search", "Hybrid Search", ["pgvector cosine +", "BM25 · 40 + 40", "fused per KB"]),
    ("sliders", "Rerank · Clarify", ["MiniLM top 5", "weak / split →", "1 follow-up"]),
    ("brain", "Generate", ["gpt-oss-120b", "cites [S1] [S2]", "temperature 0"]),
    ("gate", "Verify", ["grounding · counts", "Verifier Agent", "bad lines removed"]),
]
for i, (ic, t, ls) in enumerate(rag):
    x = 322 + i * 139
    card(x, 624, 129, 165, 12 + i, ic, t, ls, tsize=12, ssize=10, isize=40, gap=13.5)
    if i < len(rag) - 1:
        arrow(f"M{x + 129} 690 H{x + 137}", width=1.5)
arrow("M292 690 H318")
# approved answer short-cut and decline path
add('<path d="M800 789 V808 H230 V834" class="flow" stroke-dasharray="5 4" marker-end="url(#a)"/>')
label(520, 822, "approved answer or fixed reply → straight back to the user", size=11)
add('<rect x="1248" y="798" width="320" height="34" rx="8" fill="#fff5f5" stroke="#e03131" stroke-width="1.3"/>')
badge(1262, 815, 21, fill="#c92a2a")
label(1414, 813, "still a decline? → LearningChain / Company agent", color="#13294b", size=11.2)
label(1414, 827, "search again and answer · else a follow-up question", size=10.4)
arrow("M1530 789 V796", red=True)
# stores and LLM feed the pipeline
add('<path d="M1225 550 V585 H1060 V620" class="flow" marker-end="url(#a)"/>')
label(1135, 578, "search")
add('<path d="M1465 550 V600 H1430 V620" class="flow" stroke-dasharray="5 4" marker-end="url(#a)"/>')
label(1510, 590, "LLM calls")
add('<path d="M1225 585 H795 V620" class="flow" marker-end="url(#a)"/>')

# ---------------- row 4: observe ----------------
group(30, 900, 1540, 150, "OBSERVE · EVERY ANSWER IS RECORDED")
obs = [
    ("code", "Request Traces", ["logs/traces/*.jsonl", "each step · timings · tokens"], 22),
    ("chart", "Metrics Dashboard", ["admin.html · /admin/metrics", "answers · latency · cost"], 23),
    ("person", "History & Feedback", ["PostgreSQL: sessions · ratings", "audit log · 90-day retention"], 24),
    ("gate", "Evaluation", ["run_evaluation · final_eval", "Gemini judge · on demand"], 25),
]
for i, (ic, t, ls, n) in enumerate(obs):
    card(60 + i * 385, 912, 330, 128, n, ic, t, ls, tsize=13.5, ssize=11.2, isize=44, box=False)
add('<path d="M207 830 V896" class="flow" stroke-dasharray="5 4" marker-end="url(#a)"/>')
label(255, 870, "logs · ratings", anchor="start")

# ---------------- legend + footer ----------------
add('<rect x="30" y="1086" width="1540" height="34" rx="6" fill="#f8f9fb" stroke="#e1e6ee"/>')
add('<path d="M44 1103 H90" stroke="#1f4e8c" stroke-width="8"/>')
label(100, 1107, "knowledge data", anchor="start", color="#13294b", size=12)
add('<path d="M215 1103 H260" class="flow" marker-end="url(#a)"/>')
label(270, 1107, "request flow", anchor="start", color="#13294b", size=12)
add('<path d="M375 1103 H420" class="flow" stroke-dasharray="5 4" marker-end="url(#a)"/>')
label(430, 1107, "side path · shortcut", anchor="start", color="#13294b", size=12)
add('<path d="M570 1103 H615" class="red" marker-end="url(#ar)"/>')
label(625, 1107, "decline recovery", anchor="start", color="#13294b", size=12)
add('<rect x="755" y="1095" width="50" height="17" rx="3" class="red" stroke-dasharray="6 4"/>')
label(815, 1107, "component group", anchor="start", color="#13294b", size=12)
add('<text x="32" y="1142" font-size="12" fill="#13294b"><tspan font-weight="700">In the code but switched off '
    '(not drawn): </tspan>review queue · alerts · nightly evaluation · response cache · index versions &amp; hot-swap'
    '<tspan font-weight="700" dx="18">Not built: </tspan>drop folder · database connector · CI pipeline · '
    'Prometheus/Grafana</text>')
add('<text x="32" y="1160" font-size="11" fill="#6b7a90">Embeddings and reranker run locally on the application server; vectors are in PostgreSQL + pgvector (open source, '
    'no licence cost); only the LLM is a hosted API (Groq free tier today).</text>')

aria = ("Present chatbot architecture as implemented: four data sources and manual or automatic triggers feed a "
        "background ingestion worker (load, clean and chunk, embed with bge-small, store in PostgreSQL + pgvector); each "
        "question passes guard, understanding, scope check, approved-answer match, planner, hybrid search, rerank and "
        "clarifier, generation with Groq gpt-oss and verification, with domain agents recovering declines; traces, "
        "metrics, history and evaluation observe every answer.")
svg = (f'<svg font-family="Segoe UI, Calibri, Arial, sans-serif" viewBox="0 0 {W} {H}" '
       f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(aria)}">\n{style}{defs}\n'
       + "\n".join(out) + "\n</svg>\n")
(D / "19_Chatbot_Present_Pipeline_Architecture.svg").write_text(svg, encoding="utf-8")
html = ("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Sapphirus Chatbot - Present Architecture"
        "</title></head><body style=\"margin:0;background:#fff\">" + svg + "</body></html>\n")
(D / "19_Chatbot_Present_Pipeline_Architecture.html").write_text(html, encoding="utf-8")
print("written diagram 19")
