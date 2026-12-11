"""Answer verifier agent: one LLM call after generation.

Checks every specific fact of the draft answer (numbers, limits, names, links, rules) against the sources - also
a fact that IS in the sources but belongs to a different thing (a size limit of another document). Unsupported
sentences are removed; when the main answer is unsupported, or too little is left, the caller falls back.
"""
from __future__ import annotations

import difflib
import logging
import re
from dataclasses import asdict, dataclass, field

from backend.common.text_utils import content_terms, split_sentences

logger = logging.getLogger(__name__)

VERDICTS = ("supported", "partial", "unsupported")
# answers worth a check in "facts" scope: a number, link, email, currency or a rule word
_FACT_RE = re.compile(r"\d|https?://|www\.|@|₹|\$|\b(rs\.?|inr|usd|only|must|cannot|can't|maximum|minimum|limit|"
                      r"required|mandatory|not allowed|within|deadline)\b", re.IGNORECASE)
_CITE_RE = re.compile(r"\s*\[S\d+\]")


@dataclass
class Verification:
    verdict: str = "supported"
    unsupported: list[dict] = field(default_factory=list)
    ok: bool = False                    # False: the check did not run or failed

    def to_dict(self) -> dict:
        return asdict(self)


def needs_verification(answer: str, scope: str = "facts") -> bool:
    if not (answer or "").strip():
        return False
    return scope == "all" or bool(_FACT_RE.search(_CITE_RE.sub("", answer)))


def verify_answer(llm, question: str, answer: str, refs) -> Verification:
    """The verifier's verdict, or Verification(ok=False) when the check could not run. Never raises."""
    if llm is None or not refs:
        return Verification()
    from backend.generation.prompt_builder import format_sources, load_prompt

    try:
        prompt = load_prompt("verifier_prompt.txt").format(question=question, sources=format_sources(refs),
                                                           answer=answer)
        data, _ = llm.complete_json("You are a meticulous fact-checker. Output JSON only.", prompt, max_tokens=500)
    except Exception as exc:
        logger.warning("Answer verifier unavailable (%s); answer kept as generated", exc)
        return Verification()
    if not isinstance(data, dict) or str(data.get("verdict", "")).strip().lower() not in VERDICTS:
        return Verification()
    items = data.get("unsupported") or []
    claims = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and str(item.get("sentence") or item.get("claim") or "").strip():
            claims.append({"sentence": str(item.get("sentence") or "").strip()[:500],
                           "claim": str(item.get("claim") or "").strip()[:200],
                           "reason": str(item.get("reason") or "").strip()[:60]})
    verdict = str(data["verdict"]).strip().lower()
    if verdict == "supported" and claims:
        verdict = "partial"
    if verdict == "partial" and not claims:
        verdict = "supported"            # "partial" with nothing named: nothing to act on
    return Verification(verdict=verdict, unsupported=claims, ok=True)


def _norm(text: str) -> str:
    return re.sub(r"[\s*_`]+", " ", _CITE_RE.sub("", text)).strip(" .:-").lower()


def _flagged(part: str, flagged: list[str], claims: list[str]) -> bool:
    p = _norm(part)
    if not p:
        return False
    for f in flagged:
        if f and (f in p or p in f or difflib.SequenceMatcher(None, p, f).ratio() >= 0.85):
            return True
    # no usable sentence copy: a sentence containing the exact claimed fact
    return any(len(c) >= 4 and c in p for c in claims)


def apply_verification(answer: str, result: Verification) -> str:
    """The answer without the unsupported sentences (table rows / list items are removed whole).
    Returns "" when the main answer is unsupported or too little is left to be useful."""
    if not result.ok or result.verdict == "supported":
        return answer
    if result.verdict == "unsupported":
        return ""
    flagged = [_norm(c["sentence"]) for c in result.unsupported if c.get("sentence")]
    claims = [_norm(c["claim"]) for c in result.unsupported if c.get("claim")]
    kept_lines: list[str] = []
    removed = 0
    for line in answer.split("\n"):
        stripped = line.strip()
        if not stripped:
            kept_lines.append(line)
            continue
        if stripped.startswith("|") or re.match(r"^([-*•]|\d+[.)])\s", stripped):
            if _flagged(stripped, flagged, claims):
                removed += 1
                continue
            kept_lines.append(line)
            continue
        parts = split_sentences(line)
        kept = [p for p in parts if not _flagged(p, flagged, claims)]
        removed += len(parts) - len(kept)
        if kept:
            indent = line[: len(line) - len(line.lstrip())]
            kept_lines.append(indent + " ".join(kept))
    if not removed:
        return answer                    # the flagged text was not found: keep the answer, the caller logs it
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    return out if len(content_terms(_CITE_RE.sub("", out))) >= 4 else ""
