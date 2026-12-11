"""Chunking-strategy evaluation: which chunking gives the best retrieval (and, with `generate`, the best answers).

Every strategy re-chunks the SAME corpus (knowledge_bases/**: Markdown + PDF, loaded and cleaned exactly as the
ingestion pipeline does) into its own index (data/chunking_eval/indexes/<strategy>.npz + .json). Everything else is
identical across strategies and mirrors production:
  embeddings  bge-small-en-v1.5 (ingestion.embedding, same query instruction)
  keyword     BM25Okapi over backend.common.text_utils.tokenize
  fusion      production "relative" fusion: min-max normalised dense + BM25 scores, weight 0.5 / 0.5, top 40 + 40
  reranker    cross-encoder/ms-marco-MiniLM-L-6-v2 (backend.retrieval.reranker), on the searched text
  context     top 5 after re-ranking, min score 0.15, relative cut-off 0.4 x best (production settings)
  queries     production deterministic normalisation (typos, phrase fixes) + query expansions; no LLM
Only the chunking changes.

Relevance: a retrieved unit is relevant to a gold span when it comes from the span's source file and shares a
contiguous piece of at least max(min(40, len), 30% of the span) characters with it (whitespace / ** / # ignored).
For small-to-big strategies the unit is what the LLM reads (the parent / sentence window), deduplicated.

Usage
  python scripts/chunking_eval.py retrieval                     # all strategies
  python scripts/chunking_eval.py retrieval --only fixed_512_15,structure
  python scripts/chunking_eval.py retrieval --with-golden       # approved Q&A rows also in every index
  python scripts/chunking_eval.py retrieval --rebuild           # ignore cached indexes (after a corpus change)
Results: reports/chunking_eval/retrieval_<label>.md / .csv / per_question_<label>.jsonl
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASET = ROOT / "datasets" / "evaluation_dataset" / "chunking_golden.csv"
CORPUS_DIRS = [ROOT / "knowledge_bases" / "company", ROOT / "knowledge_bases" / "products"]
GOLDEN_FILES = ["datasets/company_golden_dataset.csv", "datasets/products_golden_dataset.csv",
                "datasets/learningchain_faq_master.csv", "datasets/learningchain_additional_qa.csv"]
INDEX_DIR = ROOT / "data" / "chunking_eval" / "indexes"
REPORT_DIR = ROOT / "reports" / "chunking_eval"
TOP_VECTOR, TOP_BM25, VECTOR_WEIGHT = 40, 40, 0.5
CONTEXT_K, MIN_RERANK, RELATIVE_CUTOFF = 5, 0.15, 0.4
KS = (1, 3, 5, 10)


# ----------------------------------------------------------------------------------------------------- corpus
@dataclass
class Doc:
    source: str          # path relative to the repo, forward slashes (as in the dataset)
    title: str
    text: str
    loaded: object = None


@dataclass
class Unit:
    """One indexed item. search_text is embedded / BM25-indexed / re-ranked; context_text is what the LLM reads."""
    id: str
    source: str
    search_text: str
    context_text: str
    context_key: str = ""          # units with the same key give the LLM the same context (small-to-big)
    kind: str = "chunk"            # chunk | golden


def load_corpus() -> list[Doc]:
    from ingestion.document_loader import load_document
    from ingestion.pipeline import IngestionPipeline
    from ingestion.text_cleaner import clean_document

    docs = []
    for base in CORPUS_DIRS:
        for path in sorted(base.rglob("*")):
            if path.suffix.lower() not in (".md", ".pdf") or path.name.startswith("_"):
                continue
            loaded = clean_document(load_document(path))
            text = "\n\n".join(s.text for s in loaded.sections if s.text.strip())
            title = IngestionPipeline._title_for(loaded, path)
            docs.append(Doc(path.relative_to(ROOT).as_posix(), title, text, loaded))
    return docs


def load_golden_units() -> list[Unit]:
    from ingestion.pipeline import INACTIVE_GOLDEN_STATUSES

    units = []
    for rel in GOLDEN_FILES:
        for i, r in enumerate(csv.DictReader(open(ROOT / rel, encoding="utf-8"))):
            if (r.get("Status") or "").strip().lower() in INACTIVE_GOLDEN_STATUSES:   # same rule as ingestion
                continue
            text = f"Q: {r.get('Question', '')}\nA: {r.get('Approved Answer', '')}"
            units.append(Unit(f"golden:{rel}:{i}", rel, text, text, f"golden:{rel}:{i}", "golden"))
    return units


# ------------------------------------------------------------------------------------------------- tokenizer
_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    return _TOK


def n_tokens(text: str) -> int:
    return len(tokenizer()(text, add_special_tokens=False)["input_ids"])


# ------------------------------------------------------------------------------------------------- strategies
def _fixed(docs, size, overlap_pct):
    step = max(1, size - int(size * overlap_pct / 100))
    units = []
    for d in docs:
        enc = tokenizer()(d.text, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        for n, start in enumerate(range(0, max(1, len(offs)), step)):
            piece = offs[start:start + size]
            if not piece:
                break
            text = d.text[piece[0][0]:piece[-1][1]]
            units.append(Unit(f"{d.source}#{n}", d.source, text, text))
            if start + size >= len(offs):
                break
    return units


def _recursive_split(text, size, seps=("\n\n", "\n", ". ", " ")):
    """Split on the first separator that occurs, recursing into pieces still longer than `size` tokens."""
    if n_tokens(text) <= size:
        return [text]
    for sep in seps:
        if sep in text:
            parts = [p + (sep if i < len(text.split(sep)) - 1 else "") for i, p in enumerate(text.split(sep))]
            out = []
            for p in parts:
                out.extend(_recursive_split(p, size, seps[seps.index(sep) + 1:]) if n_tokens(p) > size else [p])
            return out
    ids = tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return [text[ids[i][0]:ids[min(i + size, len(ids)) - 1][1]] for i in range(0, len(ids), size)]


def _recursive(docs, size, overlap_pct):
    overlap = int(size * overlap_pct / 100)
    units = []
    for d in docs:
        pieces = [p for p in _recursive_split(d.text, size) if p.strip()]
        lens = [n_tokens(p) for p in pieces]
        chunks, cur, cur_len = [], [], 0
        for p, ln in zip(pieces, lens):
            if cur and cur_len + ln > size:
                chunks.append("".join(cur))
                keep, kept = [], 0             # carry whole trailing pieces up to `overlap` tokens
                for q, ql in zip(reversed(cur), reversed(cur_lens)):
                    if kept + ql > overlap:
                        break
                    keep.insert(0, q); kept += ql
                cur, cur_len = keep, kept
                cur_lens = [n_tokens(q) for q in cur]
            if not cur:
                cur_lens = []
            cur.append(p); cur_lens.append(ln); cur_len += ln
        if cur:
            chunks.append("".join(cur))
        units += [Unit(f"{d.source}#{i}", d.source, c.strip(), c.strip()) for i, c in enumerate(chunks) if c.strip()]
    return units


def doc_sentences(d: Doc) -> list[tuple[int, int]]:
    """(start, end) offsets of sentences in d.text: lines / list items are units too (Markdown lists, PDF lines)."""
    from backend.common.text_utils import split_sentences

    spans = []
    for block in re.finditer(r"[^\n]+(?:\n(?![\n\-*•❖✓#]|\d+\.)[^\n]+)*", d.text):
        btext, bstart = block.group(0), block.start()
        pos = 0
        for sent in split_sentences(btext):
            i = btext.find(sent, pos)
            if i < 0:
                continue
            spans.append((bstart + i, bstart + i + len(sent)))
            pos = i + len(sent)
    return spans


def _sentence_windows(docs, n=5, step=4):
    units = []
    for d in docs:
        sents = doc_sentences(d)
        for k, i in enumerate(range(0, max(1, len(sents)), step)):
            group = sents[i:i + n]
            if not group:
                break
            text = d.text[group[0][0]:group[-1][1]]
            units.append(Unit(f"{d.source}#{k}", d.source, text, text))
            if i + n >= len(sents):
                break
    return units


def _sentence_window_retrieval(docs, radius=2):
    units = []
    for d in docs:
        sents = doc_sentences(d)
        for i, (a, b) in enumerate(sents):
            lo, hi = sents[max(0, i - radius)][0], sents[min(len(sents) - 1, i + radius)][1]
            units.append(Unit(f"{d.source}#s{i}", d.source, d.text[a:b], d.text[lo:hi], f"{d.source}#w{i}"))
    return units


def _semantic(docs, embedder, pct=90, max_tokens=512):
    units = []
    for d in docs:
        sents = doc_sentences(d)
        if not sents:
            continue
        texts = [d.text[a:b] for a, b in sents]
        vecs = embedder.embed_documents(texts)
        dist = [1.0 - float(np.dot(vecs[i], vecs[i + 1])) for i in range(len(vecs) - 1)]
        cut = np.percentile(dist, pct) if dist else 1.0
        groups, cur, cur_tok = [], [0], n_tokens(texts[0])
        for i in range(1, len(sents)):
            t = n_tokens(texts[i])
            if dist[i - 1] > cut or cur_tok + t > max_tokens:
                groups.append(cur); cur, cur_tok = [], 0
            cur.append(i); cur_tok += t
        groups.append(cur)
        for k, g in enumerate(groups):
            text = d.text[sents[g[0]][0]:sents[g[-1]][1]]
            units.append(Unit(f"{d.source}#{k}", d.source, text, text))
    return units


def _production_chunks(d: Doc, strategy, size, overlap, child=400, child_overlap=80):
    from ingestion.chunking import chunk_document

    digest = hashlib.sha1(d.source.encode()).hexdigest()[:8]
    return chunk_document(d.loaded, digest, size, overlap, title=d.title, strategy=strategy,
                          child_size=child, child_overlap=child_overlap)


def _structure(docs, strategy="structure", size=900, overlap=150):
    units = []
    for d in docs:
        for c in _production_chunks(d, strategy, size, overlap):
            units.append(Unit(f"{d.source}#{c.chunk_index}", d.source, c.text, c.text))
    return units


def _structure_header(docs, strategy="structure", size=900, overlap=150):
    """Structure-aware chunks with the production contextual header (document + heading path) in the searched text."""
    return [Unit(f"{d.source}#{c.chunk_index}", d.source, c.embed_text, c.text)
            for d in docs for c in _production_chunks(d, strategy, size, overlap)]


def _parent_child(docs, size=1800, overlap=0, child=400, child_overlap=80, header=False):
    units = []
    for d in docs:
        for c in _production_chunks(d, "parent_child", size, overlap, child, child_overlap):
            parent = c.metadata.get("parent_text") or c.text
            key = f"{d.source}#p{c.metadata.get('parent_id') or c.chunk_index}"
            units.append(Unit(f"{d.source}#{c.chunk_index}", d.source, c.embed_text if header else c.text, parent, key))
    return units


def _doc_lead(d: Doc, n=2) -> str:
    body = [ln.strip() for ln in d.text.splitlines()
            if ln.strip() and not ln.lstrip().startswith(("#", "Source:", "Article:", "http")) and len(ln.strip()) > 40]
    from backend.common.text_utils import split_sentences
    return " ".join(split_sentences(" ".join(body[:6]))[:n])[:400]


def _contextual(docs):
    """Structure chunks with the document title, heading path and the document's first two sentences prepended to
    the searched text (no LLM summary - see the report for why)."""
    units = []
    for d in docs:
        lead = _doc_lead(d)
        for c in _production_chunks(d, "structure", 900, 150):
            ctx = f"{d.title}" + (f" > {c.section}" if c.section else "") + (f"\n{lead}" if lead else "")
            units.append(Unit(f"{d.source}#{c.chunk_index}", d.source, f"{ctx}\n{c.text}", c.text))
    return units


def _production(docs):
    """What the live index uses: company = structure 900/150, products = parent_child 1800/0 + 400/80, both with the
    contextual header (document + section) in the searched text."""
    units = []
    for d in docs:
        if d.source.startswith("knowledge_bases/products/"):
            units += _parent_child([d], header=True)
        else:
            units += [Unit(f"{d.source}#{c.chunk_index}", d.source, c.embed_text, c.text)
                      for c in _production_chunks(d, "structure", 900, 150)]
    return units


STRATEGIES = {
    **{f"fixed_{n}_{o}": (lambda docs, emb, n=n, o=o: _fixed(docs, n, o)) for n in (256, 512, 1024) for o in (0, 15)},
    "recursive_256_15": lambda docs, emb: _recursive(docs, 256, 15),
    "sentence_windows_5": lambda docs, emb: _sentence_windows(docs, 5, 4),
    "structure": lambda docs, emb: _structure(docs, "structure"),
    "structure_recursive": lambda docs, emb: _structure(docs, "structure_recursive"),
    "semantic_p90": lambda docs, emb: _semantic(docs, emb, 90),
    "parent_child": lambda docs, emb: _parent_child(docs),
    "sentence_window_retrieval": lambda docs, emb: _sentence_window_retrieval(docs, 2),
    "contextual_header": lambda docs, emb: _contextual(docs),
    "structure_header": lambda docs, emb: _structure_header(docs, "structure"),
    "structure_recursive_header": lambda docs, emb: _structure_header(docs, "structure_recursive"),
    "production_current": lambda docs, emb: _production(docs),
}
NOT_RUN = {
    "contextual_llm_summary": "needs one LLM summary per document (81 documents, ~150k tokens) - the free Groq "
                              "quota is kept for the generation and judge runs; contextual_header is the no-LLM version",
    "proposition": "needs an LLM pass over the whole corpus (~105k input + more output tokens), beyond the free "
                   "Groq daily quota (200k tokens per model) together with the generation runs",
}


# --------------------------------------------------------------------------------------------------- indexing
@dataclass
class Index:
    name: str
    units: list[Unit]
    vectors: np.ndarray
    bm25: object = None
    seconds: float = 0.0


def build_index(name, docs, embedder, golden_units, rebuild=False) -> Index:
    from rank_bm25 import BM25Okapi
    from backend.common.text_utils import tokenize

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    corpus_sig = hashlib.sha1("".join(d.source + str(len(d.text)) for d in docs).encode()).hexdigest()[:10]
    stem = INDEX_DIR / f"{name}-{corpus_sig}"
    t0 = time.perf_counter()
    if not rebuild and stem.with_suffix(".json").exists():
        units = [Unit(**u) for u in json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))]
        vectors = np.load(stem.with_suffix(".npy"))
        seconds = json.loads(stem.with_suffix(".meta").read_text())["seconds"]
    else:
        units = [u for u in STRATEGIES[name](docs, embedder) if u.search_text.strip()]
        vectors = embedder.embed_documents([u.search_text for u in units])
        seconds = time.perf_counter() - t0
        stem.with_suffix(".json").write_text(json.dumps([asdict(u) for u in units], ensure_ascii=False), encoding="utf-8")
        np.save(stem.with_suffix(".npy"), vectors)
        stem.with_suffix(".meta").write_text(json.dumps({"seconds": seconds}))
    if golden_units:
        gvec = embedder.embed_documents([u.search_text for u in golden_units])
        units, vectors = units + golden_units, np.vstack([vectors, gvec])
    bm25 = BM25Okapi([tokenize(u.search_text) or ["_"] for u in units])
    return Index(name, units, vectors, bm25, seconds)


# -------------------------------------------------------------------------------------------------- relevance
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\*\*|^#+\s*", "", text or "", flags=re.M)).strip().lower()


def overlap_chars(span: str, text: str) -> int:
    a, b = _norm(span), _norm(text)
    if not a or not b:
        return 0
    if a in b:
        return len(a)
    m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size


def is_relevant(unit: Unit, ev: dict) -> bool:
    """ev["alt_sources"]: other files holding the same text word for word (duplicates; see `duplicates`)."""
    if unit.source != ev["source"] and unit.source not in ev.get("alt_sources", ()):
        return False
    need = max(min(40, len(_norm(ev["span"]))), int(0.3 * len(_norm(ev["span"]))))
    return overlap_chars(ev["span"], unit.context_text) >= need


# ---------------------------------------------------------------------------------------------------- queries
def normalise_query(q: str) -> str:
    import yaml
    from backend.products.context import use_product
    from backend.routing.normalize import fuzzy_normalize

    with use_product("sapphirus"):
        out = fuzzy_normalize(q)[0]
    cfg = yaml.safe_load(open(ROOT / "config" / "knowledge_bases.yaml", encoding="utf-8")) or {}
    for abbr, full in (cfg.get("query_expansions") or {}).items():
        out = re.sub(rf"\b{re.escape(abbr)}\b", f"{abbr} ({full})", out, flags=re.IGNORECASE)
    return out


def add_duplicate_sources(cases, docs):
    normed = {d.source: _norm(d.text) for d in docs}
    for c in cases:
        for ev in c["evidence"]:
            span = _norm(ev["span"])
            ev["alt_sources"] = [s for s, t in normed.items() if s != ev["source"] and span in t]


def load_cases() -> list[dict]:
    rows = list(csv.DictReader(open(DATASET, encoding="utf-8")))
    for r in rows:
        r["evidence"] = json.loads(r["evidence"] or "[]")
    return rows


# --------------------------------------------------------------------------------------------------- retrieval
def search(index: Index, query: str, qvec, reranker):
    """Returns the rankings of every mode (lists of unit positions, best first) and the re-rank scores."""
    from backend.common.text_utils import tokenize

    dense_scores = index.vectors @ qvec
    dense = list(np.argsort(-dense_scores)[:TOP_VECTOR])
    bm = index.bm25.get_scores(tokenize(query) or ["_"])
    bm25 = [int(i) for i in np.argsort(-bm)[:TOP_BM25] if bm[i] > 0]
    pool = list(dict.fromkeys([int(i) for i in dense] + bm25))
    v = [float(dense_scores[i]) for i in dense]
    b = [float(bm[i]) for i in bm25]
    v_lo, v_hi = (min(v), max(v)) if v else (0, 1)
    b_lo, b_hi = (min(b), max(b)) if b else (0, 1)
    dset, bset = set(int(i) for i in dense), set(bm25)
    fused = {}
    for i in pool:
        f = 0.0
        if i in dset:
            f += VECTOR_WEIGHT * ((dense_scores[i] - v_lo) / (v_hi - v_lo) if v_hi > v_lo else 1.0)
        if i in bset:
            f += (1 - VECTOR_WEIGHT) * ((bm[i] - b_lo) / (b_hi - b_lo) if b_hi > b_lo else 1.0)
        fused[i] = float(f)
    hybrid = sorted(pool, key=lambda i: -fused[i])
    texts = [index.units[i].search_text[:2000] for i in hybrid]
    raw = reranker.model.predict([(query, t) for t in texts], show_progress_bar=False) if texts else []
    scores = {i: (float(s) if 0 <= s <= 1 else 1 / (1 + math.exp(-float(s)))) for i, s in zip(hybrid, raw)}
    reranked = sorted(hybrid, key=lambda i: -scores[i])
    return {"dense": [int(i) for i in dense], "bm25": bm25, "hybrid": hybrid, "hybrid_rerank": reranked}, scores


def dedupe(index: Index, order: list[int]) -> list[int]:
    """One entry per LLM context (small-to-big: several children of one parent count once)."""
    seen, out = set(), []
    for i in order:
        u = index.units[i]
        key = u.context_key or u.id
        if key in seen:
            continue
        seen.add(key)
        out.append(i)
    return out


def context_of(index: Index, reranked: list[int], scores: dict) -> list[int]:
    ordered = dedupe(index, reranked)
    if not ordered:
        return []
    best = scores[ordered[0]]
    ctx = [i for i in ordered if scores[i] >= MIN_RERANK and scores[i] >= RELATIVE_CUTOFF * best][:CONTEXT_K]
    return ctx


def score_question(index: Index, case: dict, rankings: dict, scores: dict, rel_cache: dict) -> dict:
    spans = case["evidence"]

    def rel(i):
        key = i
        if key not in rel_cache:
            rel_cache[key] = [j for j, ev in enumerate(spans) if is_relevant(index.units[i], ev)]
        return rel_cache[key]

    out = {}
    for mode, order in rankings.items():
        ranked = dedupe(index, order)[:10]
        rels = [rel(i) for i in ranked]
        first = next((r + 1 for r, x in enumerate(rels) if x), None)
        m = {"mrr": 1.0 / first if first else 0.0, "first_rank": first}
        for k in KS:
            covered = set(j for x in rels[:k] for j in x)
            m[f"hit@{k}"] = 1.0 if covered else 0.0
            m[f"recall@{k}"] = len(covered) / len(spans)
        out[mode] = m
    # nDCG@10 (binary) for the main mode, ideal = every relevant unit in the index ranked first
    order = dedupe(index, rankings["hybrid_rerank"])[:10]
    gains = [1.0 if rel(i) else 0.0 for i in order]
    n_rel = case["_n_relevant"]
    dcg = sum(g / math.log2(r + 2) for r, g in enumerate(gains))
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(10, n_rel)))
    out["hybrid_rerank"]["ndcg@10"] = dcg / idcg if idcg else 0.0
    ctx = context_of(index, rankings["hybrid_rerank"], scores)
    ctx_rel = [rel(i) for i in ctx]
    out["context"] = {"ids": [index.units[i].id for i in ctx],
                      "precision": (sum(1 for x in ctx_rel if x) / len(ctx)) if ctx else 0.0,
                      "recall": len(set(j for x in ctx_rel for j in x)) / len(spans),
                      "tokens": sum(n_tokens(index.units[i].context_text) for i in ctx)}
    pool_rel = any(rel(i) for i in rankings["hybrid"])
    dense_rel = any(rel(i) for i in rankings["dense"])
    if out["hybrid_rerank"]["hit@5"]:
        verdict = "ok"
    elif pool_rel:
        verdict = "ranking"          # gold in the candidate pool (dense 40 + BM25 40) but not in the top 5
    else:
        verdict = "retrieval"        # gold not retrieved at all
    out["verdict"] = verdict
    out["dense_pool_hit"], out["hybrid_pool_hit"] = dense_rel, pool_rel
    out["top"] = [{"rank": r + 1, "id": index.units[i].id, "score": round(scores[i], 4),
                   "relevant": bool(rel(i)), "text": index.units[i].context_text[:200]}
                  for r, i in enumerate(dedupe(index, rankings["hybrid_rerank"])[:10])]
    return out


def count_relevant(index: Index, case: dict) -> int:
    """Distinct LLM contexts (context_key) in the index that are relevant: the ideal ranking for nDCG."""
    srcs = {s for ev in case["evidence"] for s in [ev["source"], *ev.get("alt_sources", [])]}
    return len({u.context_key or u.id for u in index.units
                if u.source in srcs and any(is_relevant(u, ev) for ev in case["evidence"])})


# ---------------------------------------------------------------------------------------------------- reports
def summarise(name, index, results, n_cases) -> dict:
    row = {"strategy": name, "units": sum(1 for u in index.units if u.kind == "chunk"),
           "avg_unit_tokens": round(statistics.mean(n_tokens(u.search_text) for u in index.units[:4000]
                                                    if u.kind == "chunk"), 1),
           "index_seconds": round(index.seconds, 1), "questions": n_cases}
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        prefix = "" if mode == "hybrid_rerank" else f"{mode}:"
        for k in KS:
            row[f"{prefix}hit@{k}"] = round(statistics.mean(r[mode][f"hit@{k}"] for r in results), 3)
            row[f"{prefix}recall@{k}"] = round(statistics.mean(r[mode][f"recall@{k}"] for r in results), 3)
        row[f"{prefix}mrr"] = round(statistics.mean(r[mode]["mrr"] for r in results), 3)
    row["ndcg@10"] = round(statistics.mean(r["hybrid_rerank"]["ndcg@10"] for r in results), 3)
    row["context_precision"] = round(statistics.mean(r["context"]["precision"] for r in results), 3)
    row["context_recall"] = round(statistics.mean(r["context"]["recall"] for r in results), 3)
    row["context_tokens"] = round(statistics.mean(r["context"]["tokens"] for r in results), 0)
    for v in ("ok", "retrieval", "ranking"):
        row[f"n_{v}"] = sum(1 for r in results if r["verdict"] == v)
    row["dense_pool_hits"] = sum(1 for r in results if r["dense_pool_hit"])
    row["hybrid_pool_hits"] = sum(1 for r in results if r["hybrid_pool_hit"])
    row["search_ms"] = round(statistics.mean(r["_ms"] for r in results), 1)
    return row


def write_reports(label, rows, per_question, noise=None):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_DIR / f"retrieval_{label}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(REPORT_DIR / f"per_question_{label}.jsonl", "w", encoding="utf-8") as f:
        for rec in per_question:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    cols = ["strategy", "units", "avg_unit_tokens", "hit@1", "hit@3", "hit@5", "hit@10", "recall@1", "recall@3",
            "recall@5", "recall@10", "mrr", "ndcg@10", "context_precision", "context_recall", "context_tokens",
            "n_retrieval", "n_ranking"]
    md = [f"# Chunking retrieval evaluation ({label})", "",
          f"{rows[0]['questions']} questions with evidence; hybrid search + cross-encoder re-ranking (production "
          "settings); only the chunking differs.", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in sorted(rows, key=lambda r: -r["recall@5"]):
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    md += ["", "## Search modes (Recall@5)", "", "| strategy | dense | BM25 | hybrid | hybrid + rerank |", "|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["recall@5"]):
        md.append(f"| {r['strategy']} | {r['dense:recall@5']} | {r['bm25:recall@5']} | {r['hybrid:recall@5']} | {r['recall@5']} |")
    if noise:
        md += ["", f"## Is the difference bigger than noise? (paired bootstrap, Recall@5, vs {noise[0]['best']})", "",
               "| strategy | difference | 95% interval | within noise |", "|---|---|---|---|"]
        md += [f"| {n['other']} | {n['diff']:+.3f} | {n['ci_low']:+.3f} .. {n['ci_high']:+.3f} | "
               f"{'yes' if n['within_noise'] else 'no'} |" for n in noise]
    md += ["", "## Strategies not run", ""] + [f"- **{k}**: {v}" for k, v in NOT_RUN.items()]
    (REPORT_DIR / f"retrieval_{label}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def run_retrieval(only: list[str], with_golden: bool, rebuild: bool, label: str):
    from backend.retrieval.reranker import CrossEncoderReranker
    from ingestion.embedding import SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    docs = load_corpus()
    cases = [c for c in load_cases() if c["evidence"]]
    add_duplicate_sources(cases, docs)
    for c in cases:
        c["_query"] = normalise_query(c["question"])
    qvecs = {c["id"]: embedder.embed_query(c["_query"]) for c in cases}
    golden = load_golden_units() if with_golden else []
    print(f"corpus: {len(docs)} documents; {len(cases)} questions with evidence; golden rows: {len(golden)}", flush=True)
    rows, per_q = [], []
    for name in only or list(STRATEGIES):
        index = build_index(name, docs, embedder, golden, rebuild)
        results = []
        for c in cases:
            c["_n_relevant"] = count_relevant(index, c)
            t0 = time.perf_counter()
            rankings, scores = search(index, c["_query"], qvecs[c["id"]], reranker)
            ms = (time.perf_counter() - t0) * 1000
            res = score_question(index, c, rankings, scores, {})
            res["_ms"] = ms
            results.append(res)
            per_q.append({"strategy": name, "id": c["id"], "recall@5": res["hybrid_rerank"]["recall@5"], "category": c["category"], "question": c["question"],
                          "query": c["_query"], "verdict": res["verdict"], "n_relevant_in_index": c["_n_relevant"],
                          "metrics": res["hybrid_rerank"], "context": res["context"], "top": res["top"]})
        row = summarise(name, index, results, len(cases))
        rows.append(row)
        print(f"{name:28s} units={row['units']:5d} R@5={row['recall@5']:.3f} H@5={row['hit@5']:.3f} "
              f"MRR={row['mrr']:.3f} nDCG={row['ndcg@10']:.3f} ctxP={row['context_precision']:.3f} "
              f"tok={row['context_tokens']:.0f} fail(ret/rank)={row['n_retrieval']}/{row['n_ranking']}", flush=True)
    write_reports(label, rows, per_q, noise_table(rows, per_q))
    return rows


def noise_table(rows, per_q, n_boot=5000, seed=7):
    """Paired bootstrap over questions: 95% interval of Recall@5(best) - Recall@5(other). An interval that includes 0
    means the two strategies are within run-to-run / sampling noise."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in per_q:
        by.setdefault(r["strategy"], {})[r["id"]] = r["recall@5"]
    best = max(rows, key=lambda r: r["recall@5"])["strategy"]
    ids = sorted(by[best])
    out = []
    for r in sorted(rows, key=lambda r: -r["recall@5"]):
        if r["strategy"] == best:
            continue
        diff = np.array([by[best][i] - by[r["strategy"]][i] for i in ids])
        boots = diff[rng.integers(0, len(ids), (n_boot, len(ids)))].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append({"best": best, "other": r["strategy"], "diff": round(float(diff.mean()), 3),
                    "ci_low": round(float(lo), 3), "ci_high": round(float(hi), 3), "within_noise": bool(lo <= 0 <= hi)})
    return out


# --------------------------------------------------------------------------------------------------- duplicates
def run_duplicates():
    """Duplicate / stale content: gold spans found word for word in other files, and near-duplicate document pairs
    (word 8-gram Jaccard >= 0.3). Writes reports/chunking_eval/duplicates.md."""
    docs = load_corpus()
    normed = {d.source: _norm(d.text) for d in docs}
    lines = ["# Duplicate content check", "", "## Gold evidence that also appears in other files", ""]
    n_dup = 0
    for c in load_cases():
        for ev in c["evidence"]:
            span = _norm(ev["span"])
            others = [s for s, t in normed.items() if s != ev["source"] and span in t]
            if others:
                n_dup += 1
                lines.append(f"- {c['id']}: `{ev['source'].rsplit('/', 1)[-1]}` text also in "
                             + ", ".join(f"`{o.rsplit('/', 1)[-1]}`" for o in others))
    lines.insert(3, f"{n_dup} gold spans appear verbatim in more than one file.\n")

    def grams(t):
        w = t.split()
        return {" ".join(w[i:i + 8]) for i in range(max(0, len(w) - 7))}
    g = {s: grams(t) for s, t in normed.items()}
    pairs = []
    srcs = sorted(g)
    for i, a in enumerate(srcs):
        for b in srcs[i + 1:]:
            if g[a] and g[b]:
                inter = len(g[a] & g[b])
                if inter:
                    j = inter / len(g[a] | g[b])
                    cover = inter / min(len(g[a]), len(g[b]))
                    if j >= 0.3 or cover >= 0.6:
                        pairs.append((round(j, 2), round(cover, 2), a, b))
    lines += ["", "## Near-duplicate documents (Jaccard of word 8-grams; 'cover' = share of the smaller file)", "",
              "| Jaccard | cover | file A | file B |", "|---|---|---|---|"]
    lines += [f"| {j} | {cv} | {a.rsplit('/', 1)[-1]} | {b.rsplit('/', 1)[-1]} |" for j, cv, a, b in sorted(pairs, reverse=True)]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "duplicates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# --------------------------------------------------------------------------------------------------- generation
GEN_CACHE = ROOT / "data" / "chunking_eval" / "generation_cache.jsonl"
JUDGE_SYSTEM = "You are a strict evaluator of answers from a retrieval-augmented assistant. Reply with JSON only."
JUDGE_PROMPT = """Grade the ASSISTANT ANSWER using this fixed rubric. Use only the material below.

QUESTION: {question}
QUESTION IS ANSWERABLE FROM THE DOCUMENTS: {answerable}
REFERENCE ANSWER: {reference}
CONTEXT GIVEN TO THE ASSISTANT (sources [S1], [S2], ...):
{context}
ASSISTANT ANSWER:
{answer}

Rubric (each 0.0, 0.5 or 1.0):
- correctness: agrees with the REFERENCE ANSWER on the facts asked (1 = all key facts right, 0.5 = partly, 0 = wrong
  or missing). For an unanswerable question: 1 if it says the information is not available, 0 if it invents facts.
- faithfulness: every factual claim in the answer is supported by the CONTEXT (1 = all, 0.5 = minor unsupported
  detail, 0 = a material unsupported claim). An abstention with no claims scores 1.
- citation_accuracy: the [S#] citations point to sources that support the cited claims (1 = all correct, 0.5 = some
  wrong or missing, 0 = mostly wrong). Use null when the answer has no factual claims.
- completeness: covers every part of the question that the reference covers (1 = all, 0.5 = some, 0 = none).
- abstained: true if the answer says it cannot answer / does not have the information (even partly as its main reply).

Return exactly: {{"correctness": x, "faithfulness": x, "citation_accuracy": x or null, "completeness": x,
"abstained": true|false, "reason": "<one sentence>"}}"""


def make_client(spec: str):
    """'groq:<model>' (OpenAI-compatible Groq endpoint, no fallback model) or 'anthropic:<model>'."""
    from dataclasses import replace

    from backend.generation.llm_client import AnthropicClient, OpenAIClient
    from config.settings import get_settings

    provider, model = spec.split(":", 1)
    s = get_settings()
    if provider == "anthropic":
        return AnthropicClient(replace(s, anthropic_model=model, llm_max_retries=2))
    client = OpenAIClient(replace(s, openai_model=model, openai_fallback_models=[], llm_max_retries=2))
    return client


def _call(fn, *args, tries=6, **kwargs):
    from backend.generation.llm_client import rate_limit_wait_seconds

    for attempt in range(tries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            text = str(exc)
            if "per day" in text or "TPD" in text or "credit balance" in text:
                raise                                   # daily quota / no credit: stop, resume later
            wait = rate_limit_wait_seconds(exc) if "429" in text or "rate" in text.lower() else 5
            if attempt == tries - 1 or wait > 120:
                raise
            time.sleep(wait)


def _refs(units: list[Unit]):
    from backend.generation.prompt_builder import SourceRef
    from backend.retrieval.hybrid import Candidate
    from ingestion.vector_store import StoredChunk

    refs = []
    for n, u in enumerate(units, start=1):
        meta = {"source_file": u.source.rsplit("/", 1)[-1], "doc_name": u.source.rsplit("/", 1)[-1]}
        refs.append(SourceRef(f"S{n}", Candidate(chunk=StoredChunk(u.id, u.context_text, meta), kb="eval"),
                              metadata=meta, context_text=u.context_text))
    return refs


def _cache_load() -> dict:
    out = {}
    if GEN_CACHE.exists():
        for line in GEN_CACHE.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            out[rec["key"]] = rec
    return out


def _cache_add(rec: dict) -> None:
    GEN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with GEN_CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_generation(only, modes, generator, judge, label, limit, prompt_file):
    """Generate an answer per question for each strategy (mode 'retrieved') and once with the gold evidence (mode
    'oracle'), then grade each with the judge model. Answers and grades are cached (resumable across days)."""
    from backend.generation.prompt_builder import build_answer_prompt, format_sources
    from backend.products.context import use_product
    from backend.retrieval.reranker import CrossEncoderReranker
    from ingestion.embedding import SentenceTransformerEmbedder

    if generator.split(":", 1)[1] == judge.split(":", 1)[1]:
        raise SystemExit("the judge must be a different model from the generator")
    gen, jud = make_client(generator), make_client(judge)
    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    docs = load_corpus()
    by_source = {d.source: d for d in docs}
    cases = load_cases()[: limit or None]
    add_duplicate_sources(cases, docs)
    for c in cases:
        c["_query"] = normalise_query(c["question"])
    cache = _cache_load()
    prompt_tag = hashlib.sha1((ROOT / "prompts" / prompt_file).read_bytes()).hexdigest()[:8]
    runs = []
    if "oracle" in modes:
        runs.append(("oracle", None))
    if "retrieved" in modes:
        runs += [("retrieved", s) for s in only]
    records = []
    for mode, strat in runs:
        index = build_index(strat, docs, embedder, []) if strat else None
        for c in cases:
            key = f"{mode}|{strat}|{c['id']}|{generator}|{judge}|{prompt_tag}"
            if key in cache:
                records.append(cache[key]); continue
            if mode == "oracle":
                units = [Unit(f"gold:{c['id']}:{i}", ev["source"], ev["span"], ev["span"]) for i, ev in enumerate(c["evidence"])]
                first_rank = 1 if units else None
            else:
                qvec = embedder.embed_query(c["_query"])
                rankings, scores = search(index, c["_query"], qvec, reranker)
                units = [index.units[i] for i in context_of(index, rankings["hybrid_rerank"], scores)]
                ranked = dedupe(index, rankings["hybrid_rerank"])[:10]
                first_rank = next((r + 1 for r, i in enumerate(ranked)
                                   if any(is_relevant(index.units[i], ev) for ev in c["evidence"])), None)
            refs = _refs(units)
            with use_product("sapphirus"):
                system, user = build_answer_prompt(c["_query"], refs, [], original=c["question"])
                if prompt_file != "system_prompt.txt":
                    from backend.generation.prompt_builder import load_prompt
                    from config.settings import get_settings
                    system = load_prompt(prompt_file).replace("{insufficient_text}", get_settings().insufficient_info_text)
            try:
                t0 = time.perf_counter()
                from backend.generation.structured import parse_reply
                from config.settings import get_settings
                structured_reply = get_settings().structured_reply
                result = _call(gen.complete, system, user, temperature=0.0, json_mode=structured_reply)
                parsed = parse_reply(result.text) if structured_reply else None
                if parsed is not None:                       # production unpacks the JSON reply the same way
                    result.text = parsed.reply
                gen_ms = (time.perf_counter() - t0) * 1000
                verdict, _ = _call(jud.complete_json, JUDGE_SYSTEM, JUDGE_PROMPT.format(
                    question=c["question"], answerable="no" if c["category"] == "unanswerable" else
                    ("unclear - a clarifying question is the right reply" if c.get("expected_behavior") == "clarify" else "yes"),
                    reference=c["reference_answer"], context=format_sources(refs) or "(no sources)",
                    answer=result.text), max_tokens=600)
            except Exception as exc:
                print(f"stopped at {mode}/{strat}/{c['id']}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                write_generation_report(label, records)
                return records
            rec = {"key": key, "mode": mode, "strategy": strat or "oracle", "id": c["id"], "category": c["category"],
                   "expected": c.get("expected_behavior") or "answer", "question": c["question"],
                   "reference": c["reference_answer"], "context_ids": [u.id for u in units],
                   "context_tokens": sum(n_tokens(u.context_text) for u in units), "first_rank": first_rank,
                   "system_prompt": prompt_file, "answer": result.text, "generator": generator, "judge": judge,
                   "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                   "gen_ms": round(gen_ms), "verdict": verdict}
            _cache_add(rec); records.append(rec)
        print(f"generated {mode}/{strat or 'oracle'}: {sum(1 for r in records if r['mode'] == mode and r['strategy'] == (strat or 'oracle'))}", flush=True)
    write_generation_report(label, records)
    return records


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def write_generation_report(label, records):
    if not records:
        return
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple, list] = {}
    for r in records:
        groups.setdefault((r["mode"], r["strategy"]), []).append(r)
    rows = []
    for (mode, strat), rs in groups.items():
        ans = [r for r in rs if r["expected"] == "answer"]
        abst = [r for r in rs if r["expected"] == "abstain"]
        mean = lambda key, xs: round(statistics.mean(v for v in (_num(x["verdict"].get(key)) for x in xs) if v is not None), 3) \
            if any(_num(x["verdict"].get(key)) is not None for x in xs) else None
        gen_fail = sum(1 for r in ans if r["first_rank"] == 1 and (_num(r["verdict"].get("correctness")) or 0) < 0.5)
        rows.append({"mode": mode, "strategy": strat, "n": len(rs),
                     "correctness": mean("correctness", ans), "faithfulness": mean("faithfulness", rs),
                     "citation_accuracy": mean("citation_accuracy", rs), "completeness": mean("completeness", ans),
                     "correct_abstention": round(statistics.mean(1.0 if r["verdict"].get("abstained") else 0.0
                                                                 for r in abst), 3) if abst else None,
                     "false_abstention": round(statistics.mean(1.0 if r["verdict"].get("abstained") else 0.0
                                                               for r in ans), 3) if ans else None,
                     "generation_failures": gen_fail,
                     "context_tokens": round(statistics.mean(r["context_tokens"] for r in rs)),
                     "gen_ms": round(statistics.mean(r["gen_ms"] for r in rs))})
    with open(REPORT_DIR / f"generation_{label}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(REPORT_DIR / f"generation_{label}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = [f"# Generation evaluation ({label})", "", f"Generator {records[0]['generator']}, judge {records[0]['judge']}.", "",
          "| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    md += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in rows]
    (REPORT_DIR / f"generation_{label}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["retrieval", "generate", "duplicates"])
    ap.add_argument("--only", default="")
    ap.add_argument("--with-golden", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--modes", default="oracle,retrieved")
    ap.add_argument("--generator", default="groq:openai/gpt-oss-120b")
    ap.add_argument("--judge", default="groq:openai/gpt-oss-20b")
    ap.add_argument("--system-prompt", default="system_prompt.txt", help="prompts/<file> used as the system prompt")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    a = ap.parse_args()
    only = [s for s in a.only.split(",") if s]
    unknown = [s for s in only if s not in STRATEGIES]
    if unknown:
        ap.error(f"unknown strategies: {unknown}; choose from {sorted(STRATEGIES)}")
    if a.command == "duplicates":
        run_duplicates()
        return 0
    if a.command == "generate":
        run_generation(only, a.modes.split(","), a.generator, a.judge, a.label or "generation", a.limit, a.system_prompt)
        return 0
    label = a.label or ("with_golden" if a.with_golden else "documents")
    run_retrieval(only, a.with_golden, a.rebuild, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
