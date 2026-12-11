"""Domain agents: one agent per knowledge base (from config/knowledge_bases.yaml) plus a general agent.

They act only where the pipeline would otherwise decline, after the recovery search:
- detect_domain:    reads EVERY word of the message (and its rewrite) against each knowledge base's routing keywords,
                    its display name and the product aliases; one related word is enough to pick that knowledge base.
                    No word matched -> one small LLM call (classify_domain) decides: a knowledge base, "general",
                    or "unclear" (-> a follow-up question, then decide on the next turn).
- knowledge-base agent: answers from that knowledge base's documents what they DO say about the question
                    ("related information"), or - for a "how many" question without a stated total - lists the names
                    the documents give, never a made-up total.
- general agent:    general questions and normal conversation that belong to no knowledge base (labelled as general,
                    never facts about the company or its products).
Knowledge-base names and descriptions come from config only.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field

from backend.common.text_utils import STOPWORDS, stem

logger = logging.getLogger(__name__)

GENERAL, UNCLEAR = "general", "unclear"
NAME_WEIGHT = 3          # a knowledge base's own name or a product alias counts more than a topic word


@dataclass
class DomainDecision:
    domain: str = UNCLEAR                       # a knowledge-base id, "general" or "unclear"
    kbs: list[str] = field(default_factory=list)    # matched knowledge bases, best first
    matched: dict = field(default_factory=dict)     # kb -> the words / phrases that matched
    method: str = "none"                        # words | route | llm | none
    follow_up: str = ""                         # LLM's follow-up question for "unclear"

    def to_dict(self) -> dict:
        return asdict(self)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", (text or "").lower().replace("-", " ").replace("_", " "))


def kb_vocabulary(kb_cfgs: dict, product=None) -> dict[str, list[tuple[str, int]]]:
    """kb -> [(term, weight)]: routing keywords (1), the knowledge base's display-name words and the product's
    aliases / name (NAME_WEIGHT)."""
    vocab: dict[str, list[tuple[str, int]]] = {}
    for kb, cfg in kb_cfgs.items():
        terms: dict[str, int] = {}
        for kw in (cfg.get("routing", {}) or {}).get("keywords", []) or []:
            t = _norm(str(kw)).strip()
            if t and t not in STOPWORDS:
                terms[t] = max(terms.get(t, 0), 1)
        for word in _norm(str(cfg.get("display_name", ""))).split():
            if len(word) > 3 and word not in STOPWORDS and word not in ("information", "help", "product", "company"):
                terms[word] = NAME_WEIGHT
        vocab[kb] = list(terms.items())
    if product is not None and getattr(product, "kb", None) in vocab:
        names = [getattr(product, "display_name", "")] + list(getattr(product, "aliases", []) or [])
        extra = {_norm(n).strip(): NAME_WEIGHT for n in names if n and _norm(n).strip()}
        vocab[product.kb] = list(dict(vocab[product.kb] + list(extra.items())).items())
    return vocab


def _matches(text: str, term: str) -> bool:
    if " " in term:
        return re.search(rf"\b{re.escape(term)}\b", text) is not None
    words = text.split()
    return term in words or (len(term) > 3 and stem(term) in {stem(w) for w in words if len(w) > 3})


def detect_domain(texts: list[str], vocab: dict[str, list[tuple[str, int]]]) -> DomainDecision:
    """Every word of every text is checked; the knowledge base with the most (weighted) related words wins."""
    text = " ".join(_norm(t) for t in texts if t)
    scores: dict[str, int] = {}
    matched: dict[str, list[str]] = {}
    for kb, terms in vocab.items():
        for term, weight in terms:
            if _matches(text, term):
                scores[kb] = scores.get(kb, 0) + weight
                matched.setdefault(kb, []).append(term)
    if not scores:
        return DomainDecision(domain=UNCLEAR, method="none")
    ranked = sorted(scores, key=lambda k: -scores[k])
    return DomainDecision(domain=ranked[0], kbs=ranked, matched=matched, method="words")


def classify_domain(llm, question: str, kb_cfgs: dict, history: str = "(none)") -> DomainDecision:
    """One LLM call for a message with no related word. Never raises (-> unclear)."""
    from backend.generation.prompt_builder import load_prompt

    listing = "\n".join(f'- "{kb}": {cfg.get("display_name", kb)} - {cfg.get("description", "")}'
                        for kb, cfg in kb_cfgs.items())
    try:
        data, _ = llm.complete_json("You route chatbot messages. Output JSON only.",
                                    load_prompt("domain_prompt.txt").format(knowledge_bases=listing,
                                                                            question=question, history=history),
                                    max_tokens=200)
    except Exception as exc:
        logger.warning("domain classification failed (%s)", exc)
        return DomainDecision(domain=UNCLEAR, method="llm")
    domain = str((data or {}).get("domain") or "").strip().strip('"').lower()
    follow = " ".join(str((data or {}).get("follow_up") or "").split())[:300]
    if domain in kb_cfgs:
        return DomainDecision(domain=domain, kbs=[domain], method="llm")
    if domain == GENERAL:
        return DomainDecision(domain=GENERAL, method="llm")
    return DomainDecision(domain=UNCLEAR, method="llm", follow_up=follow)


def domain_follow_up(kb_cfgs: dict, suggestion: str = "") -> str:
    """Ask which area the question is about (knowledge-base names from config)."""
    options = "\n".join(f"- {cfg.get('display_name', kb)}" for kb, cfg in kb_cfgs.items())
    lead = suggestion or "I want to make sure I answer the right thing. Is your question about:"
    if not lead.rstrip().endswith((":", "?")):
        lead = lead.rstrip(". ") + "?"
    return f"{lead}\n\n{options}\n- something general\n\nTell me a little more and I'll take it from there."
