"""When to show a "read the full guide" link under an answer, and which page it opens.

Answers are shown without a sources panel. A link to the original page is added only where it helps the user:
* the answer gives steps to follow (a how-to question, or numbered steps in the answer), or
* the user asks for more information / the full guide / where to read more.
The link opens the most specific page the answer used (a help-centre article before a whole site or help centre).
Greetings, declines and other fixed replies never get a link.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

from backend.routing.intent import asks_how_to

ANSWER_TYPES = {"generated", "golden_direct", "golden_semantic", "extractive", "extractive_fallback"}
_STEP_LINE = re.compile(r"^\s*(?:\*\*)?(?:\d+[.)]|step\s+\d+\b)", re.IGNORECASE | re.MULTILINE)
_MORE_INFO = re.compile(
    r"\b(more\s+(?:info|information|details?)|in\s+(?:more\s+)?detail|full\s+(?:guide|steps|details|article)|"
    r"step[\s-]+by[\s-]+step|learn\s+more|read\s+more|tell\s+me\s+more|explain\s+(?:more|further)|"
    r"where\s+can\s+i\s+(?:find|read|learn|see|check)|documentation|user\s+guide|help\s+(?:article|page)|"
    r"(?:a|the)\s+link)\b", re.IGNORECASE)
_HOME_PATH = re.compile(r"^/?(?:hc/[a-z-]+/?)?$", re.IGNORECASE)    # a site or help-centre home page


def gives_steps(answer: str) -> bool:
    """Two or more numbered steps in the answer."""
    return len(_STEP_LINE.findall(answer or "")) >= 2


def wants_more_info(question: str) -> bool:
    return bool(_MORE_INFO.search(question or ""))


def _get(c: Any, name: str, default: Any = "") -> Any:
    return c.get(name, default) if isinstance(c, dict) else getattr(c, name, default)


def _title(c: Any) -> str:
    title = (_get(c, "question") if _get(c, "is_golden", False) else "") or _get(c, "section") or _get(c, "doc_name")
    title = re.sub(r"\s+", " ", str(title or "")).strip()
    return title[:90] or "the full guide"


def _specificity(c: Any) -> int:
    """2 = a help-centre article, 1 = another page, 0 = a site / help-centre home page."""
    from urllib.parse import urlparse

    path = urlparse(str(_get(c, "url"))).path
    return 2 if "/articles/" in path else 0 if _HOME_PATH.match(path) else 1


def guide_link(question: str, answer: str, answer_type: str, citations: Iterable[Any]) -> dict[str, str] | None:
    """{"label", "title", "url"} for the one page worth opening, or None when the answer needs no link."""
    if answer_type not in ANSWER_TYPES:
        return None
    more = wants_more_info(question)
    steps = gives_steps(answer) or (asks_how_to(question) and not more)   # "where can I read more" = more details
    if not (steps or more):
        return None
    pages = [c for c in citations or [] if str(_get(c, "url") or "").startswith(("https://", "http://"))]
    if not pages:
        return None
    best = max(pages, key=_specificity)          # first of the most specific pages (max keeps the first on ties)
    return {"label": "Full steps" if steps else "More details", "title": _title(best), "url": str(_get(best, "url"))}
