"""Chat orchestration - the complete RAG execution path for one user question.

  validate & screen query -> conversational intent layer (greeting / small talk / typo / clarification /
  gibberish answered directly; follow-ups resolved from history) -> follow-up rewrite + abbreviation expansion
  -> route (intent + KBs + ACL) -> golden fast path (approved answer verbatim) -> hybrid retrieval per KB
  (dense + BM25, multi-query fusion, per entity for comparisons) -> rerank -> context selection
  -> LLM generation (or extractive fallback)
  -> grounding / hallucination check -> citations -> persist history, metrics and audit
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from backend import agents
from backend.common.timing import Timings, request_timings, stage
from backend.db import repository
from backend.generation.extractive import extractive_answer
from backend.generation.grounding import (REFUSAL_TEXT, GroundingReport, cited_ids, is_refusal, lexical_grounding,
                                          tidy_table_answer, trim_unsupported,
                                          llm_grounding, normalize_citations, remove_invalid_citations,
                                          remove_unknown_urls, uncounted_numbers, states_count_of, COUNT_QUESTION_RE,
                                          COUNT_CLAIM_RE, strip_citations)
from backend.generation.failover import AllProvidersDown, reset_dense_flag
from backend.generation.structured import parse_reply
from backend.observability import tracing
from backend.services import response_cache, token_budget
from backend.generation.llm_client import LLMClient, LLMRefusal, LLMResult, get_llm, reasoning_effort
from backend.generation.prompt_builder import SourceRef, build_answer_prompt, format_sources, select_context
from backend.retrieval.golden_matcher import GoldenMatch, GoldenMatcher
from backend.retrieval.hybrid import Candidate, HybridRetriever
from backend.retrieval.kb_index import get_index_manager
from backend.retrieval.reranker import Reranker, get_reranker, weighted_coverage
from backend.common.english_vocab import is_common_word
from backend.common.text_utils import STOPWORDS, content_terms, stem
from backend.routing import intent as convo
from backend.routing.decompose import decompose, is_multi_part
from backend.routing.normalize import Understanding, llm_understand, reply_language, understand
from backend.routing.router import QueryRouter, RouteDecision
from backend.security.auth import AuthenticatedUser
from backend.products import current_product, use_product
from backend.security.prompt_guard import (SENSITIVE_DATA_MESSAGE, blocked_message, check_query, redact_sensitive,
                                           restricted_topic, restricted_topic_reply, sensitive_data)
from config.settings import Settings, get_settings
from ingestion.embedding import Embedder, get_embedder

logger = logging.getLogger(__name__)

# Product texts (greetings, fixed replies, contacts) come from config/products/<id>.yaml via current_product().
def _replies():
    return current_product().replies



is_closing = convo.is_closing          # closing phrases live with the intent classifier (backend/routing/intent.py)


def small_talk_reply(text: str, roles: set[str], first: bool = True, intent: str | None = None) -> str:
    """Short reply for greetings / small talk (one sentence). The assistant introduces itself only on the first
    message of a conversation. The WHOLE message decides the reply: "okay hello chatbot, Ramesh here" is a greeting
    (not an "ok"), so greetings are recognised before the acknowledgement / thanks replies."""
    r = _replies()
    t = text.strip().lower()
    if is_closing(t):
        return r.closing
    social = convo.social_message(t)       # greeting / name / how-are-you in any combination: answer every part
    if social is not None:
        if not (social.greeting or social.name):
            if social.courtesy and not social.wellbeing:
                if re.search(r"\b(there|available|online)\b", t):          # "are you there?"
                    return "Yes, I'm here! How can I help you today?"
                return "Nice to meet you too! How can I help you today?"
            return r.how_are_you           # just "how are you doing?"
        return _greeting(t, r, first, wellbeing=social.wellbeing, courtesy=social.courtesy)
    if intent == convo.GREETING or convo.is_greeting_with_intro(t) or convo.greeting_only_re().match(t):
        return _greeting(t, r, first)
    if re.match(r"^(yes|yeah|yep|yup|sure|ya|of course|go ahead)\b", t):
        return r.yes
    if re.search(r"\b(thanks|thank\s*(you|u)|thx|ty)\b", t):     # "thanks", "great, thanks", "ok thank you"
        return r.thanks
    if re.match(r"^(bye|goodbye|good\s*bye|see you|see ya|take care)\b", t):
        return r.bye
    if convo.is_acknowledgement(t):    # the whole message is "ok" / "great, thanks" / a thumbs-up
        return r.acknowledged
    if re.match(r"^how are you", t):
        return r.how_are_you
    if re.match(r"^(who are you|what are you|what is your name|are you)", t):
        return r.who_are_you
    if re.match(r"^(what can you do|how can you help|help)", t):
        return r.what_can_you_do
    return _greeting(t, r, first)


def _greeting(t: str, r, first: bool, wellbeing: bool = False, courtesy: bool = False) -> str:
    """Hello (time-of-day aware, with the user's name when they introduced themselves, answering "how are you" when
    asked); the assistant introduces itself only on the first message."""
    m = re.search(r"\b(good|gud|gd)\s*(morning|afternoon|evening|day)\b", t)
    name = convo.introduced_name(t)
    hello = (f"Good {m.group(2)}" if m else ("Hello" if first else "Hi")) + (f" {name}!" if name else "!")
    if wellbeing:
        hello += " I'm doing well, thanks for asking."
    elif courtesy:
        hello += " Nice to meet you too."
    if first:
        return r.greeting_first.format(hello=hello)
    if m or name or wellbeing or courtesy:
        return r.greeting_again_timed.format(hello=hello)
    return r.greeting_again
AMBIGUOUS_MIN_SCORE = 0.35
# domain agents: passages below this re-rank score are not given to the knowledge-base agent
DOMAIN_MIN_SCORE = 0.05
LLM_CONFIDENT_RERANK = 0.5        # with an LLM, skip the lexical pre-refusal when the top passage scores this high
# extractive fallback after an LLM failure: a question asking for a year needs a year in the quoted passage
YEAR_QUESTION_RE = re.compile(r"\b(which|what) year\b|\bwhen (was|were|did)\b.*\b(founded|established|started|"
                              r"incorporated|launched)\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
# context de-duplication: a chunk whose content words lie this much inside one already taken adds nothing new
NEAR_DUPLICATE_CONTAINMENT = 0.8
NEAR_DUPLICATE_MIN_TERMS = 8
CORRECTION_RETRY_MAX_WAIT = 12.0   # seconds: retry a fallback-model correction on the primary only after a short cool-down
# words that say what to do with the answer ("list the modes and tell me how many involve ..."), not its topic -
# never counted as "missing from the sources"
INSTRUCTION_WORDS = {"list", "tell", "give", "show", "explain", "describe", "name", "named", "names", "mention",
                     "mentioned", "involve", "involves", "involved", "include", "includes", "many", "much", "count",
                     "number", "total", "each", "both", "also", "them", "they", "those", "these", "please", "briefly",
                     "summarise", "summarize", "compare", "difference", "between", "which", "ones"}
# words of a "what does X mean?" question that are not its subject
UNCLEAR_FILLER_WORDS = {"mean", "means", "meant", "meaning", "define", "definition", "exactly", "actually", "please",
                        "pls", "kindly", "tell", "about", "know", "want", "need", "understand", "explain", "term"}
BROAD_TOPIC_CONFIDENT = 0.8      # "tell me about <topic>": answer directly only when the best passage scores this high
# platform / service names users often type in lower case; always treated as specific terms by the undocumented guard
PLATFORM_TERMS = frozenset({"ios", "android", "iphone", "ipad", "macos", "windows", "linux", "whatsapp", "telegram",
                            "aadhaar", "upi", "paytm", "gpay", "sla", "uptime"})
GOLDEN_MAX_MISSING_INTENT = 0.35   # max IDF share of query terms absent from the approved question side
# one recovery step before declining (ChatService._answer): the question rewritten for a second search
RECOVERY_SKIP_RE = re.compile(r"^\s*((does|do|is|are|can|could|will|would|has|have|did|was|were|should)\b|"
                              r"how\s+(many|much)\b|what\s+(is|are)\s+the\s+(number|count|total)\b)", re.IGNORECASE)
RECOVERY_SYSTEM ="You rewrite chatbot questions into search queries for a help-centre search. Output JSON only."
RECOVERY_PROMPT = (
    "The help-centre search found nothing that answers the QUESTION below. Rewrite it as ONE short search query that "
    "uses different, more common words a help article about {covers} would use (synonyms, the feature name, the "
    "action). Use the chat history only to resolve what \"it\" or \"that\" refers to. Do not add facts or assume an "
    "answer. If the QUESTION is not something help documentation could answer (personal account data, opinions, "
    "unrelated topics), return an empty search_query.\n\nCHAT HISTORY:\n{history}\n\nQUESTION: {question}\n\n"
    "Return ONLY this JSON: {{\"search_query\": \"...\"}}")
# a question built on a wrong assumption that the full answer prompt declined: a short, focused call that only
# corrects the assumption from the SOURCES (the long answer prompt tends to repeat its decline when simply re-asked)
CORRECTION_SYSTEM = ("You correct wrong assumptions in questions, using only the numbered SOURCES you are given. "
                     "Reply in plain text, in the language of the QUESTION.")
CORRECTION_PROMPT = (
    "The QUESTION assumes that something exists or is true{assumed}, but the SOURCES do not mention it.\n"
    "Step 1 - find what the SOURCES say actually exists for that same kind of thing: the office locations they list, "
    "the file formats they support, the provider they name, who controls the data, and so on.\n"
    "Step 2 - if Step 1 found it, write one or two sentences that politely correct the assumption with it and its "
    "source tag, in one of these forms:\n"
    "  \"<what the SOURCES state>, not <the assumption> [S1].\"\n"
    "  \"<the list the SOURCES give> [S1] - <the assumption> is not among them.\"\n"
    # worked example (8 Dec): without it "What does the <company> office in <city> do?" got NONE 3 times out of 3
    "Example: QUESTION \"What does the Acme office in Paris do?\" with a SOURCE listing Acme's offices in London and "
    "Berlin -> \"Acme's offices are in London and Berlin [S1] - Paris is not among them.\"\n"
    "For a yes / no question start with \"No - \": QUESTION \"Do you have an office in Paris?\" -> \"No - Acme's "
    "offices are in London and Berlin [S1].\"\n"
    "A list of what exists IS the answer even though it does not name the assumption. You do not have to answer the "
    "whole QUESTION: correcting the false part (e.g. that an office exists in that city) is the whole reply, even when "
    "the SOURCES cannot answer the rest. Do not add steps, advice or anything else the SOURCES do not state.\n"
    "Only if no SOURCE says anything about that kind of thing, reply with exactly: NONE\n\n"
    "SOURCES:\n{sources}\n\nQUESTION: {question}")
REFUSED_ANSWER_TYPES = ("refusal", "out_of_scope", "blocked", "access_denied", "error", "restricted", "budget_exceeded")
GOLDEN_MULTI_PART_EXACT = 0.95  # an approved match this close is answered directly even for a two-part question
GOLDEN_COMPARISON_MIN = 0.92   # golden match score needed to answer a comparison question with an approved answer
GOLDEN_EXTRA_ASSISTS = 2       # approved answers (>= assist threshold) added as candidates besides the best match
SUB_QUESTION_TOP_N = 12        # candidates retrieved per sub-question of a multi-part question
# Paraphrase handling (see _semantic_golden_ok): dense similarity of question vs approved question
SEMANTIC_GOLDEN_STRONG = 0.85  # this similar on its own -> use the approved answer
SEMANTIC_GOLDEN_MIN = 0.68     # this similar AND the re-ranker's top source is that same approved Q&A
SEMANTIC_GOLDEN_RERANK = 0.80  # ... with at least this re-rank score
UNVERIFIED_NOTE = ("\n\n_Note: the generated answer could not be fully verified against the sources, so the most "
                   "relevant source text is shown instead._")


@dataclass
class Citation:
    id: str
    doc_name: str
    kb: str
    source_file: str
    page: int | None
    section: str
    doc_id: str
    version: int | None
    qid: str = ""
    snippet: str = ""
    score: float = 0.0
    is_sample: bool = False
    is_golden: bool = False
    url: str = ""          # link to the original page / article (from ingestion metadata)
    question: str = ""     # approved question text, for golden Q&A sources


@dataclass
class ChatResponse:
    answer: str
    session_id: str
    message_id: int | None
    answer_type: str                      # golden_direct | generated | extractive | refusal | clarification | ...
    knowledge_bases: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    route: dict[str, Any] = field(default_factory=dict)
    golden_match: dict[str, Any] | None = None
    grounding: dict[str, Any] | None = None
    confidence: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""
    contains_sample_data: bool = False
    retrieved: list[dict[str, Any]] = field(default_factory=list)   # debug/eval info (chunk ids + scores)
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)     # per-stage latency (ms), see backend/common/timing
    tokens_per_second: float = 0.0
    ui_action: str = "none"                  # none | show_rating | show_escalation | show_login (front end)
    conversation_state: str = "active"       # active | closing | closed (stored per session)
    versions: dict[str, str] = field(default_factory=dict)      # index_version / prompt_version (sent with ratings)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def route_allows(kb: str, roles: set[str]) -> bool:
    cfg = get_settings().kb_config()["knowledge_bases"].get(kb, {})
    return "admin" in roles or bool(roles & set(cfg.get("allowed_roles", [])))


class ChatService:
    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None,
                 retriever: HybridRetriever | None = None, reranker: Reranker | None = None,
                 golden: GoldenMatcher | None = None, router: QueryRouter | None = None,
                 llm: LLMClient | None | bool = True) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder()
        if self.settings.llm_failover_enabled:      # embedding outage -> BM25-only search instead of an error
            from backend.generation.failover import ResilientEmbedder
            self.embedder = ResilientEmbedder(self.embedder, self.settings)
        self.llm: LLMClient | None = get_llm() if llm is True else (llm or None)
        self.retriever = retriever or HybridRetriever(self.settings, embedder=self.embedder)
        self.reranker = reranker or get_reranker()
        self.golden = golden or GoldenMatcher(self.embedder)
        self.router = router or QueryRouter(self.settings, self.embedder, llm=self.llm)
        if self.settings.golden_warmup:
            # embed the approved questions in the background now, so the first user question does not wait for it
            import threading
            threading.Thread(target=self.golden.warm, name="golden-warmup", daemon=True).start()

    @property
    def llm(self) -> LLMClient | None:
        """The AI model client - None for a request that is over its token budget (token_budget.suspend_llm)."""
        return None if token_budget.llm_suspended() else self._llm

    @llm.setter
    def llm(self, value: LLMClient | None) -> None:
        self._llm = value

    # ================================================================== public API
    def answer(self, question: str, user: AuthenticatedUser, session_id: str | None = None,
               persist: bool = True, ip_address: str = "", history: list[dict] | None = None,
               allowed_kbs: list[str] | None = None, channel: str = "api", assistant: str = "all",
               record_metrics: bool | None = None, product=None) -> ChatResponse:
        """Answer one question.

        history      : prior turns [{"role", "content"}] supplied by the client (Open WebUI sends the whole
                       conversation); when omitted, history is loaded from the stored session.
        allowed_kbs  : restrict this assistant to these knowledge bases (e.g. the product-only chatbot); questions
                       routed elsewhere get the out-of-scope reply, so one assistant can never read another's KB.
        channel/assistant : labels for the performance metrics (dashboard filters).
        product            : the product (config/products/<id>.yaml) this request belongs to; its replies, glossary and
                             prompts are used for the whole request. Default: the default product.
        Every call writes one trace line (backend/observability/tracing.py, TRACE_ENABLED).
        """
        with use_product(product):
            token = tracing.begin(redact_sensitive(question), product=current_product().product_id,
                                  session_id=session_id or "", channel=channel)
            response = None
            try:
                response = self._answer_request(question, user, session_id, persist, ip_address, history,
                                                allowed_kbs, channel, assistant, record_metrics, product)
                return response
            finally:
                tracing.finish(token, response, self.settings)

    def _answer_request(self, question: str, user: AuthenticatedUser, session_id: str | None, persist: bool,
                        ip_address: str, history: list[dict] | None, allowed_kbs: list[str] | None, channel: str,
                        assistant: str, record_metrics: bool | None, product) -> ChatResponse:
        """answer() without the trace (see there)."""
        with use_product(product):
            reset_dense_flag()
            response_cache.clear_pending()
            started = time.perf_counter()
            session_id = repository.ensure_session(session_id, user.username) if persist else (session_id or "eval")
            if history is None:
                history = repository.get_history(session_id, user.username, limit=self.settings.chat_history_messages) if persist else []
            history = [h | {"content": redact_sensitive(str(h.get("content", "")))} for h in history]
            state = self._conversation_state(session_id, history, persist)
            if state in ("closing", "closed") and convo.is_acknowledgement(question):
                # "ok" / "thanks" / a thumbs-up after the goodbye: no LLM call, no new message, rating stays visible
                if persist:
                    repository.set_conversation_state(session_id, "closed")
                response = ChatResponse(answer="", session_id=session_id, message_id=None, answer_type="closed",
                                        confidence=1.0, route={"intent": "closed", "conversation_intent": convo.CLOSING},
                                        ui_action="show_rating", conversation_state="closed",
                                        latency_ms=round((time.perf_counter() - started) * 1000, 1))
                response.versions = self._versions(response)
                return response
            error = ""
            budget = token_budget.check(user.username, current_product().product_id)
            with request_timings() as timings, token_budget.suspend_llm(not budget.allowed):
                try:
                    response = self._answer(question, user, session_id, history, allowed_kbs, timings)
                except Exception as exc:   # never leak internals; record the failure for the dashboard
                    logger.exception("Chat request failed")
                    error = f"{type(exc).__name__}: {str(exc)[:300]}"
                    response = ChatResponse(answer=self.settings.insufficient_info_text, session_id=session_id,
                                            message_id=None, answer_type="error", warnings=["internal_error"])
            if not budget.allowed:
                response.route["token_budget"] = budget.to_dict()
                # a decline here is caused by the missing AI model (the agents and the model are off for this
                # request), not by the documents: say the limit is reached instead of "no confirmed information"
                if response.answer_type in ("extractive", "extractive_fallback", "refusal") \
                        and not response.route.get("refusal_kind"):
                    # this question needed the AI model: say the limit is reached instead of quoting raw passages
                    response.answer = token_budget.budget_reply(budget, current_product().support_contact)
                    response.answer_type, response.citations = token_budget.BUDGET_ANSWER_TYPE, []
                    response.warnings.append(f"token budget exceeded ({budget.scope}: {budget.used}/{budget.limit})")
                if self.settings.metrics_enabled:
                    try:
                        from backend.observability.metrics import record_budget_block

                        record_budget_block(current_product().product_id, budget.scope)
                    except Exception:
                        logger.exception("Could not update Prometheus metrics")
            if response.answer_type in ("refusal", "error") and not response.route.get("refusal_kind"):
                # in scope, but no verified evidence: the fixed "insufficient information" reply, no sources
                response.answer, response.citations = self.settings.insufficient_info_text, []
            elif response.answer_type == "out_of_scope" and not response.route.get("refusal_kind"):
                response.answer, response.citations = self.settings.out_of_scope_text, []
            # never send exactly the same reply twice in a row
            previous = next((h for h in reversed(history) if h.get("role") == "assistant"), None)
            if previous and str(previous.get("content", "")).strip() == response.answer.strip():
                alternative = _replies().repeat_alternatives.get(response.answer_type)
                if alternative and alternative.strip() != response.answer.strip():
                    response.answer = alternative
            # "Hi, Ramesh here, how do I verify my certificate?" -> greet first, then answer
            stripped = convo.strip_social(question.strip())
            if stripped != question.strip() and response.answer_type not in ("greeting", "closing", "closed"):
                hello = convo.greeting_line(question.strip()[: len(question.strip()) - len(stripped)])
                if hello:
                    response.answer = f"{hello}" + chr(10) + chr(10) + response.answer
                    response.route["greeting_prefix"] = hello
            response.latency_ms = round((time.perf_counter() - started) * 1000, 1)
            response.timings = timings.as_dict() | {"end_to_end_ms": response.latency_ms}
            self._apply_ui_action(response)
            response.versions = self._versions(response)
            if persist:      # a real question after a goodbye re-opens the conversation
                repository.set_conversation_state(session_id, response.conversation_state)
            if persist:
                repository.add_message(session_id, "user", redact_sensitive(question)[: self.settings.max_query_chars])
                response.message_id = repository.add_message(
                    session_id, "assistant", response.answer, knowledge_bases=response.knowledge_bases,
                    citations=[asdict(c) for c in response.citations], route_info=response.route,
                    answer_type=response.answer_type, latency_ms=response.latency_ms,
                    prompt_tokens=response.prompt_tokens, completion_tokens=response.completion_tokens,
                    cost_usd=response.cost_usd)
                if response.answer_type in ("blocked", "access_denied"):
                    repository.write_audit(user.username, f"chat_{response.answer_type}", ",".join(response.route.get("denied_kbs", [])),
                                           outcome="denied", details={"question": redact_sensitive(question)[:300]},
                                           ip_address=ip_address)
            if self.settings.review_queue_enabled and persist:
                try:
                    from backend.services.review import auto_review

                    auto_review(response, redact_sensitive(question))
                except Exception:
                    logger.exception("Could not queue the answer for review")
            if self.settings.response_cache_enabled:
                try:
                    response_cache.store(response)
                except Exception:      # the cache must never break a user request
                    logger.exception("Could not store the response in the cache")
            if record_metrics if record_metrics is not None else persist:   # after persisting: logs the message id
                self._record_metrics(response, user, session_id, channel, assistant, error)
            return response

    # ================================================================== pipeline
    def _answer(self, question: str, user: AuthenticatedUser, session_id: str, history: list[dict],
                allowed_kbs: list[str] | None = None, timings: Timings | None = None) -> ChatResponse:
        """One answer, plus one recovery step when it would be a plain decline: the question is rewritten for search
        (RECOVERY_PROMPT) and answered once more; the decline stands when that finds nothing either. Normal answers,
        opinion replies and deliberate declines (undocumented terms, counted totals) never take the extra step."""
        resp = self._answer_with_recovery(question, user, session_id, history, allowed_kbs, timings)
        # domain agents (backend/agents/domain.py): a decline that is left after the recovery search is replaced by
        # what the documents do say, the names for a "how many" question, a general answer or a follow-up question
        if self.settings.domain_agents and self._domain_agent_applies(resp):
            if self.llm is not None:
                with stage("domain_agent_ms"):
                    resp = self._domain_agent_answer(resp, question, user, history, allowed_kbs)
            elif not token_budget.llm_suspended():
                # no AI model configured: a related question gets a follow-up question, not a decline (over the
                # token budget the caller gives the "limit reached" reply instead)
                resp = self._domain_follow_up_without_llm(resp, question, user, allowed_kbs)
        return resp

    def _domain_follow_up_without_llm(self, resp: ChatResponse, question: str, user: AuthenticatedUser,
                                      allowed_kbs: list[str] | None) -> ChatResponse:
        kb_cfgs = {kb: cfg for kb, cfg in self.router.kb_cfgs().items()
                   if route_allows(kb, user.roles) and (allowed_kbs is None or kb in allowed_kbs)}
        decision = agents.detect_domain([question, str(resp.route.get("rewritten_query") or "")],
                                        agents.kb_vocabulary(kb_cfgs, current_product()))
        if decision.domain not in kb_cfgs or resp.answer_type != "refusal":
            return resp
        display = kb_cfgs[decision.domain].get("display_name", decision.domain)
        text = (f"I couldn't find a confirmed answer to that in the {display} documents. Could you tell me a bit "
                f"more about what you're looking for, so I can search for the right thing? You can also "
                f"{current_product().support_contact}.")
        out = replace(resp, answer=text, answer_type="clarification", citations=[], confidence=0.3)
        out.route = dict(resp.route) | {"domain_agent": decision.to_dict() | {"action": "follow_up (no model)"}}
        return out

    def _answer_with_recovery(self, question: str, user: AuthenticatedUser, session_id: str, history: list[dict],
                              allowed_kbs: list[str] | None = None, timings: Timings | None = None) -> ChatResponse:
        first = self._answer_once(question, user, session_id, history, allowed_kbs, timings)
        if not self._should_recover(first, question):
            return first
        rewritten, tokens = self._recovery_query(question, history)
        first.prompt_tokens += tokens[0]
        first.completion_tokens += tokens[1]
        if not rewritten:
            first.route["recovery"] = "no better search"
            return first
        second = self._answer_once(rewritten, user, session_id, history, allowed_kbs, timings, recovery_of=question)
        second.prompt_tokens += first.prompt_tokens
        second.completion_tokens += first.completion_tokens
        if (second.answer_type == "generated" or second.answer_type.startswith("golden")) \
                and not is_refusal(second.answer):
            second.warnings.append(f"recovered by a second search: {rewritten}")
            second.route["recovery"] = rewritten
            return second
        first.prompt_tokens, first.completion_tokens = second.prompt_tokens, second.completion_tokens
        first.route["recovery"] = f"second search found nothing: {rewritten}"
        return first

    # ================================================================== domain agents
    # reasons a decline must stay a decline: a deliberate exclusion or another assistant's knowledge base
    _DOMAIN_KEEP_REASONS = ("excluded topic", "not in this assistant's knowledge bases",
                            "general question outside the documentation")

    def _domain_agent_applies(self, resp: ChatResponse) -> bool:
        if resp.answer_type not in ("refusal", "out_of_scope") or resp.route.get("refusal_kind"):
            return False
        if str(resp.route.get("reason") or "").startswith(self._DOMAIN_KEEP_REASONS):
            return False
        return "llm_unavailable" not in resp.warnings

    def _domain_agent_answer(self, resp: ChatResponse, question: str, user: AuthenticatedUser, history: list[dict],
                             allowed_kbs: list[str] | None) -> ChatResponse:
        """The decline `resp` replaced by a domain agent's answer; `resp` itself when no agent can do better."""
        from backend.generation.prompt_builder import format_history

        kb_cfgs = {kb: cfg for kb, cfg in self.router.kb_cfgs().items()
                   if route_allows(kb, user.roles) and (allowed_kbs is None or kb in allowed_kbs)}
        if not kb_cfgs:
            return resp
        standalone = str(resp.route.get("rewritten_query") or question)
        normalized = str(resp.route.get("normalized_query") or "")
        # every word of the user's line (and its rewrite) is checked against each knowledge base's vocabulary
        decision = agents.detect_domain([question, standalone, normalized],
                                        agents.kb_vocabulary(kb_cfgs, current_product()))
        if decision.domain == agents.UNCLEAR and resp.route.get("intent") in ("kb_query", "comparison") \
                and resp.route.get("knowledge_bases"):
            kbs = [k for k in resp.route["knowledge_bases"] if k in kb_cfgs]
            if kbs:
                decision = agents.DomainDecision(domain=kbs[0], kbs=kbs, method="route")
        if decision.domain == agents.UNCLEAR:
            decision = agents.classify_domain(self.llm, standalone, kb_cfgs,
                                              format_history(history, 2) if history else "(none)")
        info = decision.to_dict()
        tracing.note(domain_agent=info)
        if decision.domain in kb_cfgs:
            out = self._kb_agent_answer(resp, question, standalone, decision, user)
            if out is None and resp.answer_type == "out_of_scope":
                # one shared word ("weather in <office city>") but nothing in the documents, and the router found
                # the question unrelated: the "I can only answer questions about ..." reply stays
                info["action"] = "kept out-of-scope reply"
                resp.route = dict(resp.route) | {"domain_agent": info}
                return resp
        elif decision.domain == agents.GENERAL:
            # about neither knowledge base ("What is the capital of France?"): never answered from general knowledge
            info["action"] = "outside the knowledge bases"
            out = replace(resp, answer=self.settings.out_of_scope_text, answer_type="out_of_scope", citations=[])
            out.route = dict(resp.route) | {"domain_agent": info}
            return out
        else:
            out = None
        if out is None:
            # nothing usable: ask, then decide on the next turn
            names = {kb: kb_cfgs[kb] for kb in (decision.kbs or list(kb_cfgs))}
            if decision.domain in kb_cfgs:
                display = kb_cfgs[decision.domain].get("display_name", decision.domain)
                text = (f"I couldn't find that exact point in the {display} documents. Could you tell me a bit more "
                        f"about what you're looking for, so I can search for the right thing? You can also "
                        f"{current_product().support_contact}.")
            else:
                text = agents.domain_follow_up(names if decision.domain == agents.UNCLEAR else kb_cfgs,
                                               decision.follow_up)
            out = replace(resp, answer=text, answer_type="clarification", citations=[], confidence=0.3)
            info["action"] = "follow_up"
        out.route = dict(out.route) | {"domain_agent": info | {"action": info.get("action") or out.route.get(
            "domain_action", "")}}
        out.warnings = list(dict.fromkeys(list(resp.warnings) + list(out.warnings)
                                          + [f"domain agent ({decision.domain}): {info.get('action') or 'answered'}"]))
        return out

    def _domain_passages(self, query: str, kbs: list[str], user: AuthenticatedUser, k: int = 6,
                         extra_queries: list[str] | None = None) -> list[SourceRef]:
        """The best passages for `query` and its rewrites (the planner's queries in the documents' words: "boss" ->
        "CEO / leadership") in the given knowledge bases; each passage keeps its best score over the phrasings."""
        best: dict[str, Candidate] = {}
        for phrasing in dict.fromkeys([query] + [q for q in (extra_queries or []) if q]):
            expanded = self.router.expand(phrasing)
            qvec = self.embedder.embed_query(expanded)
            candidates: list[Candidate] = []
            for kb in kbs:
                candidates += self.retriever.retrieve(expanded, kb, user.roles, top_n=30, query_vector=qvec)
            for c in (self.reranker.rerank(phrasing, candidates) if candidates else []):
                if c.id not in best or c.rerank_score > best[c.id].rerank_score:
                    best[c.id] = c
        ranked = sorted(best.values(), key=lambda c: c.rerank_score, reverse=True)
        top = self._distinct_top([c for c in ranked if c.rerank_score >= DOMAIN_MIN_SCORE], k)
        return select_context(top, self.settings.max_context_chars) if top else []

    def _kb_agent_answer(self, resp: ChatResponse, question: str, standalone: str, decision,
                         user: AuthenticatedUser) -> "ChatResponse | None":
        """Knowledge-base agent: the names for a "how many" question without a stated total, otherwise what the
        documents do say about the question. Checked by the verifier; None when the documents have nothing."""
        from backend.generation.prompt_builder import load_prompt

        kbs = [kb for kb in decision.kbs if kb] or [decision.domain]
        plan = resp.route.get("plan") or {}
        rewrites = list(plan.get("search_queries") or []) + list(resp.route.get("search_queries") or [])
        if question.strip().lower() != standalone.strip().lower():
            rewrites.append(question)
        refs = self._domain_passages(standalone, kbs, user, extra_queries=rewrites[:3])
        if not refs:
            return None
        # the passages this agent reads (the trace's ranking holds the first search only)
        tracing.note(domain_context=[{"sid": r.sid, "source": str(r.metadata.get("source_file") or ""),
                                      "doc": str(r.metadata.get("doc_name") or ""), "text": r.text[:3000]}
                                     for r in refs])
        allowed_urls = {str(r.metadata.get("source_url") or "") for r in refs}
        # the names-only reply is for a plain "how many X?"; a two-part question gets the related-information reply,
        # which answers the other part too (and still lists names instead of a total)
        counting = bool(COUNT_QUESTION_RE.search(f"{question} {standalone}")) and not is_multi_part(question)
        attempts = (["count_prompt.txt"] if counting else []) + ["related_prompt.txt"]
        for prompt_name in attempts:
            try:
                result = self.llm.complete("You answer support questions only from the SOURCES.",
                                           load_prompt(prompt_name).format(question=standalone,
                                                                           sources=format_sources(refs)),
                                           max_tokens=600, temperature=0.0)
            except Exception as exc:
                logger.warning("domain agent call failed (%s)", exc)
                return None
            text = (result.text or "").strip()
            if not text or text.upper().startswith("NONE"):
                continue
            # bare source ids ("- Pune - S2", "S1, S3") -> [S2] / [S1][S3]
            text = normalize_citations(text)
            sids = {r.sid for r in refs}
            text = re.sub(r"(?<![\w\[])(S\d+)(?![\w\]])(?!\s+(?:bucket|class|series|model)\b)",
                          lambda m: f"[{m.group(1)}]" if m.group(1) in sids else m.group(1), text)
            text = re.sub(r"(\[S\d+\])\s*,\s*(?=\[S\d+\])", r"\1", text)
            text = re.sub(r"\s+[–—-]\s+((?:\[S\d+\])+)", r" \1", text)
            text = remove_unknown_urls(remove_invalid_citations(normalize_citations(text), {r.sid for r in refs}),
                                       allowed_urls)
            if counting and uncounted_numbers(f"{question} {standalone}", text, refs):
                logger.info("domain agent answer still states a made-up total; trying the next prompt")
                continue
            if self.settings.verifier_agent and agents.needs_verification(text, self.settings.verifier_scope):
                verdict = agents.verify_answer(self.llm, standalone, text, refs)
                text = agents.apply_verification(text, verdict) if verdict.ok else text
                if not text:
                    continue
            action = "count_names" if prompt_name == "count_prompt.txt" else "related_info"
            used = cited_ids(text) or [refs[0].sid]
            out = replace(resp, answer=text, answer_type="generated", citations=self._citations(refs, used),
                          knowledge_bases=sorted({r.candidate.kb for r in refs}), confidence=0.6,
                          model=result.model, warnings=[f"domain agent: {action}"])
            out.route = dict(resp.route) | {"domain_action": action}
            out.prompt_tokens = resp.prompt_tokens + result.prompt_tokens
            out.completion_tokens = resp.completion_tokens + result.completion_tokens
            return out
        return None

    def _should_recover(self, resp: ChatResponse, question: str = "") -> bool:
        if not (self.settings.recovery_on_decline and self.llm is not None) or resp.answer_type != "refusal":
            return False
        if resp.route.get("refusal_kind") or resp.route.get("intent") in ("out_of_scope", "greeting", "clarify"):
            return False
        deliberate = ("undocumented term", "count the sources do not", "llm_refusal", "llm_unavailable", "verifier:")
        if any(d in w for w in resp.warnings for d in deliberate):
            return False
        # a declined yes/no question about a capability ("Does it support Aadhaar-based verification?") or a count
        # ("How many universities use it?") is a deliberate decline: a wider search only finds loosely related text
        # that reads like an answer. Recovery is for how-to / what questions worded differently from the documents.
        if RECOVERY_SKIP_RE.match(convo.strip_social(question or "")):
            return False
        # the question names something no indexed document mentions ("Does it have an iOS app?"): other search words
        # cannot find it either - the decline stands without the extra calls
        return not (question and getattr(self, "embedder", None) is not None
                    and self._undocumented_terms(question, question))

    def _recovery_query(self, question: str, history: list[dict]) -> tuple[str, tuple[int, int]]:
        """A better search query for a question the first search could not answer ("" when the question is not
        something the documentation could answer, or the rewrite adds nothing). Returns (query, (prompt, completion
        tokens))."""
        from backend.generation.prompt_builder import format_history
        from ingestion.text_cleaner import detect_injection

        prompt = RECOVERY_PROMPT.format(covers=current_product().covers_text("and"),
                                        history=format_history(history, 2) if history else "(none)",
                                        question=question)
        try:
            data, result = self.llm.complete_json(RECOVERY_SYSTEM, prompt, max_tokens=200)
        except Exception as exc:          # the decline stands
            logger.warning("recovery search rewrite failed: %s", exc)
            return "", (0, 0)
        tokens = (result.prompt_tokens or 0, result.completion_tokens or 0)
        query = re.sub(r"\s+", " ", str(data.get("search_query") or "")).strip()
        norm = lambda x: re.sub(r"[^a-z0-9 ]", "", x.lower()).strip()
        if not query or len(query) > 200 or detect_injection(query) or norm(query) == norm(question):
            return "", tokens
        return query, tokens

    def _answer_once(self, question: str, user: AuthenticatedUser, session_id: str, history: list[dict],
                     allowed_kbs: list[str] | None = None, timings: Timings | None = None,
                     recovery_of: str | None = None) -> ChatResponse:
        """The answer pipeline. `recovery_of`: the user's own question when `question` is the recovery rewrite -
        the model and the wording checks still see what the user asked."""
        s = self.settings
        timings = timings or Timings()
        check = check_query(question)
        if not check.allowed:
            text = blocked_message() if check.reason == "prompt_injection" else (
                "Please enter a question." if check.reason == "empty" else
                f"Your question is too long. Please keep it under {s.max_query_chars} characters.")
            return ChatResponse(answer=text, session_id=session_id, message_id=None,
                                answer_type="blocked" if check.reason == "prompt_injection" else "invalid",
                                route={"intent": "blocked", "flags": check.flags}, warnings=check.flags)
        query = original = check.cleaned
        if recovery_of:
            original = recovery_of
        # "Hi Ramesh here, how do I revoke a certificate?" -> the greeting is dropped so the question is searched on
        # its own (a purely social message is left unchanged and answered by the conversation layer)
        query = convo.strip_social(query)
        # "<Company> is what?" / "certificate means what?" -> the usual word order, so it is understood (and matched
        # to approved answers) exactly like "What is <Company>?"
        reordered = convo.reorder_question(query)
        if reordered != query and original == query:
            original = reordered
        query = reordered
        # card numbers, CVV, OTP, UPI PIN or passwords: warn, never process them further (no LLM, no retrieval)
        kind = sensitive_data(query)
        if kind:
            return ChatResponse(answer=SENSITIVE_DATA_MESSAGE, session_id=session_id, message_id=None,
                                answer_type="sensitive", confidence=1.0,
                                route={"intent": "sensitive", "kind": kind, "conversation_intent": "SENSITIVE_DATA"})
        # query normalization (backend/routing/normalize.py): typos, short forms and product-name variants are fixed
        # ("wt is <compny>?" -> "what is <Company>?"); the normalized text is used from here on, the original only
        # for logging. Greetings / small talk skip it (fixed replies, no LLM call).
        understanding: Understanding | None = None
        if s.query_normalization and not convo.is_small_talk(query):
            # a short message the conversation rules cannot place ("that is great", "you are not helping"): the
            # clean-up call also says what kind of message it is (reaction, opinion, follow-up, complaint ...).
            # Real questions and keyword searches never trigger it, so they cost no extra call.
            classify = bool(s.conversation_layer and s.message_type_llm and self.llm is not None
                            and convo.needs_message_type(query)
                            and convo.classify_message(query, history, known_word=self._known_word).reason
                            in convo.REFINABLE_REASONS)
            with stage("normalize_ms"):
                # the recovery rewrite is already clean English from the model: no second clean-up call
                understanding = understand(query, known=self._known_word,
                                           llm=self.llm if s.normalization_llm and not recovery_of else None,
                                           history=history, classify=classify and not recovery_of)
            query = understanding.normalized
        llm_opinion = understanding.opinion_kind if understanding and understanding.message_type == "opinion" else ""
        # guardrail: restricted topics (healthcare, banking, sexual, self-harm, violence, illegal) are refused before
        # any retrieval or LLM call - safety rules take precedence over the request (checked on both spellings)
        topic = restricted_topic(query) or restricted_topic(original)
        if topic:
            return ChatResponse(answer=restricted_topic_reply(topic), session_id=session_id, message_id=None,
                                answer_type="restricted", confidence=1.0,
                                route={"intent": "restricted", "topic": topic,
                                       "conversation_intent": convo.OUT_OF_SCOPE})
        # conversational intelligence layer (backend/routing/intent.py): runs AFTER the safety checks above, so it
        # can never bypass them; greetings, typos, incomplete input and gibberish are answered without retrieval
        message = convo.MessageIntent(convo.KNOWLEDGE, reason="conversation layer disabled")
        if s.conversation_layer:
            with stage("intent_ms"):
                message = convo.classify_message(query, history, known_word=self._known_word,
                                                 llm=self.llm if s.conversation_llm_intent and not recovery_of
                                                 else None)
                if understanding and understanding.message_type:
                    message = convo.apply_message_type(message, understanding.message_type, query, history)
            direct = self._conversational_response(message, query, user, session_id, history)
            if direct is not None:
                if understanding:
                    direct.route.update(understanding.to_dict())
                return direct
        with stage("query_rewrite_ms"):
            standalone, extra_queries, tool_only = self.router.resolve_follow_up(
                query, history, force=message.intent == convo.FOLLOW_UP)
            expanded = self.router.expand(standalone)
            # "is it worth using?" / "why should I use it?": SEARCH for the documented features and benefits, so the
            # answer can present them (prompt rule 2b) instead of finding nothing for the word "worth"; the model
            # still gets the user's own question
            value_query = ""
            if "value" in (convo.opinion_kind(original), convo.opinion_kind(standalone), llm_opinion):
                value_query = convo.value_search_query(original, standalone)
                expanded = self.router.expand(value_query)
        # the question needs this user's own account data (payment, receipt, status), not the help documentation:
        # there are no account tools, so explain where to find it instead of searching the documents
        # (only when the user talks about their OWN data - "my payment", "our verification status"; a general
        # troubleshooting question such as "the verification result shows Invalid" is answered from the documents)
        if (tool_only or (understanding and understanding.needs_account_tool and s.conversation_layer)) \
                and convo.mentions_own_account(query):
            account = convo.MessageIntent(convo.ACCOUNT, reply=convo.account_reply(),
                                          reason="needs account data (LLM)", method="llm")
            direct = self._conversational_response(account, query, user, session_id)
            direct.route.update(understanding.to_dict() if understanding else {})
            return direct
        with stage("query_embedding_ms"):
            qvec = self.embedder.embed_query(expanded)
        if s.response_cache_enabled:
            cached = self._cached_response(expanded, user, allowed_kbs, qvec, session_id)
            if cached is not None:
                return cached
        with stage("routing_ms"):
            route = self.router.route(expanded, user.roles, qvec)
        # lenient scope check: a keyword-based "out of scope" is only final when the LLM/semantic check agrees
        with stage("scope_check_ms"):
            scope_action = self._lenient_scope(route, understanding, expanded, user.roles, allowed_kbs, qvec)
        if allowed_kbs is not None and route.intent not in ("greeting", "out_of_scope", "clarify", "access_denied"):
            # assistant scoped to specific KBs: drop the others; nothing left -> out of scope for this assistant
            route.knowledge_bases = [k for k in route.knowledge_bases if k in allowed_kbs]
            if not route.knowledge_bases:
                route.intent, route.reason = "out_of_scope", f"not in this assistant's knowledge bases ({allowed_kbs})"
        info = message.to_dict() | (understanding.to_dict() if understanding else {}) | {"scope_action": scope_action}
        if route.intent == "out_of_scope":
            info["conversation_intent"] = convo.OUT_OF_SCOPE
        elif route.intent == "greeting":
            info["conversation_intent"] = convo.SMALL_TALK
        base = dict(session_id=session_id, message_id=None,
                    route=route.to_dict() | {"rewritten_query": standalone} | info
                    | ({"search_query": value_query} if value_query else {}))

        if route.intent == "greeting":
            first = not any(h.get("role") == "assistant" for h in history)
            return ChatResponse(answer=small_talk_reply(query, user.roles, first=first),
                                answer_type="closing" if is_closing(query) else "greeting", confidence=1.0,
                                **base)
        # "What is a smart contract?": a general concept of the product's field - when the documentation has no answer
        # it gets a short, labelled general explanation instead of a decline (see _general_response)
        concept = self._general_concept(original, standalone)
        # "What is machine learning?" - a general definition question that names neither the company nor a product,
        # about a concept that is not one of the product's own terms (certificate, credential, blockchain ...): with
        # GENERAL_ANSWERS off it gets the "I can only answer questions about ..." reply, not a general explanation
        outside = "" if s.general_answers else self._out_of_box_concept(original, standalone)
        if outside:
            base["route"].update({"intent": "out_of_scope", "reason": f"general question outside the documentation: "
                                                                      f"{outside}"})
            return ChatResponse(answer=s.out_of_scope_text, answer_type="out_of_scope", **base)
        if route.intent == "out_of_scope":
            # "any alternative?" / "who are your competitors?": answer that point rather than the generic decline
            # a concept question ('benefits of cloud computing') gets the general explanation, not the opinion reply
            kind = "" if concept else (convo.opinion_kind(original) or convo.opinion_kind(standalone) or llm_opinion)
            if kind and not route.reason.startswith("not in this assistant's knowledge bases"):
                base["route"]["refusal_kind"] = kind
                return ChatResponse(answer=convo.opinion_reply(kind), answer_type="out_of_scope", **base)
            if concept and not route.reason.startswith(("excluded topic", "not in this assistant's")):
                general = self._general_response(original, concept, base, reason="out of scope for the documentation")
                if general is not None:
                    return general
            return ChatResponse(answer=s.out_of_scope_text, answer_type="out_of_scope", **base)
        if route.intent == "clarify":
            if concept:
                general = self._general_response(original, concept, base, reason="unclear scope")
                if general is not None:
                    return general
            return ChatResponse(answer=route.clarification, answer_type="clarification", **base)
        if route.intent == "access_denied":
            names = ", ".join(s.kb_config()["knowledge_bases"][k].get("display_name", k) for k in route.denied_kbs)
            if not user.authenticated:
                text = _replies().access_denied_guest.format(names=names)
            else:
                text = _replies().access_denied_user.format(names=names)
            base["route"]["guest"] = not user.authenticated      # guests are offered the sign-in (ui_action)
            return ChatResponse(answer=text, answer_type="access_denied", **base)

        # ---------------- "Do you have an office in <place>?" for a place with no office: a direct, confident "No" with
        # the real office list (product config), whichever LLM is available - the correction call depended on the model
        office_reply = self._office_answer(original) or self._office_answer(standalone)
        if office_reply:
            base["route"]["office_fact"] = True
            return ChatResponse(answer=office_reply, answer_type="generated", confidence=1.0, **base)
        # "give me the <company> website link": the official address from the product config (retrieval matched
        # "links to third-party websites" in the terms of use)
        website_reply = self._website_answer(original)
        if website_reply:
            base["route"]["website_fact"] = True
            return ChatResponse(answer=website_reply, answer_type="generated", confidence=1.0, **base)

        # ---------------- golden fast path
        with stage("golden_match_ms"):
            golden_best = self._best_golden(expanded, route, user.roles, qvec)
            golden_query = expanded
            # synonym expansion ("CEO (chief executive officer)", "HR (human resources)") can hide a word-for-word
            # match with an approved question: also try the wording without it, and the user's own wording
            as_typed = convo.strip_social(original)
            for plain_text in dict.fromkeys(t for t in (standalone, as_typed) if t and t != expanded):
                plain = self._best_golden(plain_text, route, user.roles, self.embedder.embed_query(plain_text))
                if plain and (golden_best is None or plain.score > golden_best.score):
                    golden_best, golden_query = plain, plain_text
        if golden_best and allowed_kbs is not None and golden_best.kb not in allowed_kbs:
            golden_best = None   # an approved answer from another assistant's KB must never be used here
        golden_info = None
        if golden_best:
            golden_info = {"qid": golden_best.qid, "score": round(golden_best.score, 3), "kb": golden_best.kb,
                           "matched_question": golden_best.matched_question, "components": golden_best.components}
        # an approved answer wins - also for "difference between X and Y" questions when the approved question is a
        # near-exact match (e.g. an official FAQ "What is the difference between <Product> and <Competitor>?")
        # ... but not for a two-part question that the approved question covers only half of: "What is <product> and
        # who can use it?" matched the one-part "who can use it" answer and lost the first part (4 Dec live test). The
        # approved answer still competes as context and the LLM answers both parts.
        # (only with an LLM: when it is down the approved answer is still the best reply available)
        partial_golden = self.llm is not None and bool(golden_best) and golden_best.score < GOLDEN_MULTI_PART_EXACT \
            and is_multi_part(original) and not is_multi_part(golden_best.matched_question or "")
        if golden_best and GoldenMatcher.is_direct(golden_best) and not partial_golden \
                and (route.intent != "comparison" or golden_best.score >= GOLDEN_COMPARISON_MIN) \
                and self._golden_covers(golden_query, golden_best):
            return self._golden_response(golden_best, golden_info, base)
        if partial_golden and GoldenMatcher.is_direct(golden_best):
            base["route"]["partial_golden"] = golden_best.qid      # approved answer covers one part only

        # ---------------- query planner agent (backend/agents/planner.py): search queries in the documentation's
        # words + "is the question vague?" (one LLM call; not on the recovery pass, whose query is already a rewrite)
        plan: agents.QueryPlan | None = None
        if s.planner_agent and self.llm is not None and not recovery_of:
            with stage("planner_ms"):
                plan = agents.plan_query(self.llm, standalone, history)
            if plan.ok:
                base["route"]["plan"] = plan.to_dict()
                tracing.note(plan=plan.to_dict())

        # ---------------- multi-part questions: each part is also retrieved on its own (backend/routing/decompose.py)
        sub_questions: list[str] = []
        planned = list(dict.fromkeys(extra_queries + (understanding.search_queries if understanding else [])))
        if route.intent != "comparison":
            if len(planned) > 1 or extra_queries:
                # several questions in one message: the normalizer / follow-up rewrite already split them (max 3),
                # so no separate decomposition call is needed
                sub_questions = [q for q in planned if q.strip().lower() != standalone.strip().lower()][:3]
                if extra_queries and standalone not in sub_questions:
                    sub_questions = [standalone] + sub_questions
            else:
                with stage("decompose_ms"):
                    sub_questions = decompose(standalone, self.llm)

        # ---------------- retrieval + rerank
        # phrasings for multi-query hybrid search: the plain question (synonym expansion can dilute it) and the LLM
        # clean-up's search queries when it ran (typos, Hindi / Hinglish, vague wording)
        variants = [standalone] if standalone != expanded else []
        if understanding and len(understanding.search_queries) <= 1:
            variants += [self.router.expand(q) for q in understanding.search_queries]
        if plan and plan.search_queries:
            variants += [self.router.expand(q) for q in plan.search_queries]
        variants = [v for v in dict.fromkeys(variants) if v != expanded]
        with stage("retrieval_ms"):
            candidates = self._retrieve(expanded, route, user.roles, qvec, variants=variants)
            sub_pools = self._retrieve_sub_questions(sub_questions, route, user.roles, candidates)
        if golden_best and GoldenMatcher.is_assist(golden_best) and golden_best.chunk.id not in {c.id for c in candidates}:
            candidates.append(Candidate(chunk=golden_best.chunk, kb=golden_best.kb, fused_score=0.0))
        # further approved answers that clear the assist threshold compete in re-ranking too: their Q&A text is
        # usually the most precise source for paraphrased and broad questions
        with stage("golden_match_ms"):
            present = {c.id for c in candidates}
            for m in self._golden_assists(expanded, route, user.roles, qvec, exclude=golden_best):
                if m.chunk.id not in present:
                    candidates.append(Candidate(chunk=m.chunk, kb=m.kb, fused_score=0.0))
                    present.add(m.chunk.id)
        with stage("rerank_ms"):
            reranked = self.reranker.rerank(expanded, candidates) if candidates else []
            implied = self._with_implied_subject(expanded, route, reranked)
            if implied:
                # "who is the HR?" names nobody: in this assistant it means the company's HR, and the re-ranker
                # scores the leadership list near 0 until the company is named
                again = self.reranker.rerank(implied, candidates)
                if again and again[0].rerank_score >= s.min_rerank_score:
                    reranked = again
                    base["route"]["implied_subject"] = implied
                    tracing.note(implied_subject=implied)
        if route.entities and route.intent != "comparison":
            self._apply_entity_focus(reranked, route.entities)
        # paraphrased question: the approved answer means the same and the re-ranker independently ranks it first
        semantic_golden = self._semantic_golden_ok(golden_best, reranked[0] if reranked else None)
        if semantic_golden and self.llm is None:
            return self._golden_response(golden_best, golden_info, base, answer_type="golden_semantic")
        if semantic_golden and golden_best.chunk.id not in {c.id for c in reranked}:
            # LLM mode: the approved answer becomes top-priority context instead of a verbatim reply, so the model
            # answers the question actually asked (a paraphrase match can be about a neighbouring question)
            reranked.insert(0, Candidate(chunk=golden_best.chunk, kb=golden_best.kb, rerank_score=golden_best.score))
        if golden_best and GoldenMatcher.is_assist(golden_best) \
                and not (golden_best.components or {}).get("question_kind_penalty"):
            for c in reranked:
                if c.id == golden_best.chunk.id:
                    c.rerank_score = max(c.rerank_score, golden_best.score)
            reranked.sort(key=lambda c: c.rerank_score, reverse=True)
        k = s.top_k_rerank + (2 if route.intent == "comparison" else 0)
        top = self._distinct_top([c for c in reranked if c.rerank_score >= s.min_rerank_score], k)
        # before the coverage steps below, which add back what a comparison side or a sub-question needs
        top = self._relative_cutoff(top, s.rerank_relative_cutoff)
        if route.intent == "comparison":
            top = self._ensure_entity_coverage(top, reranked, route.entities)
        if sub_pools:
            with stage("rerank_ms"):
                top = self._ensure_sub_question_coverage(top, reranked, sub_pools)
        top_ids = {t.id for t in top}
        tracing.note(standalone=standalone, expanded=expanded, variants=variants)
        tracing.set_ranking(reranked, [t.id for t in top])
        retrieved_dbg = [{"id": c.id, "kb": c.kb, "score": round(c.rerank_score, 3), "doc_name": c.meta.get("doc_name"),
                          "source_file": c.meta.get("source_file"), "section": c.meta.get("section"),
                          "qid": c.meta.get("qid", ""), "product_name": c.meta.get("product_name", ""),
                          "entity_name": c.meta.get("entity_name", ""), "in_context": c.id in top_ids}
                         # reported in context order (what the model reads first), then the rest of the re-ranking
                         for c in (top + [r for r in reranked if r.id not in top_ids])[:10]]
        kbs_used = sorted({c.kb for c in top}) or route.knowledge_bases
        clarify = self._broad_topic_clarification(convo.strip_social(original), history, top, reranked) \
            or self._broad_topic_clarification(query, history, top, reranked)
        if clarify:
            base["route"]["broad_topic"] = True
            if concept and (convo.definition_topic(convo.strip_social(original)) or convo.definition_topic(query)):
                # "What does certificate mean?": the general meaning, then the documented topics to choose from
                general = self._general_response(original, concept, base, related=self._bullets(clarify),
                                                 knowledge_bases=kbs_used, retrieved=retrieved_dbg,
                                                 reason="no source defines the term")
                if general is not None:
                    return general
            return ChatResponse(answer=clarify, answer_type="clarification", knowledge_bases=kbs_used,
                                retrieved=retrieved_dbg, **base)
        # clarifier agent (backend/agents/clarifier.py): a vague question with weak or split evidence gets one
        # follow-up question instead of an answer about whichever subject happened to rank first
        ask = agents.clarification_for(plan, top=top, stage="pre", min_score=s.clarify_max_score) \
            if s.clarifier_agent else ""
        if ask:
            base["route"]["clarifier"] = "pre"
            tracing.note(clarifier="pre")
            return ChatResponse(answer=ask, answer_type="clarification", knowledge_bases=kbs_used,
                                retrieved=retrieved_dbg, **base)
        if route.ambiguous and (not top or top[0].rerank_score < AMBIGUOUS_MIN_SCORE or self._insufficient(expanded, top)):
            return ChatResponse(answer=route.clarification, answer_type="clarification", knowledge_bases=kbs_used,
                                retrieved=retrieved_dbg, **base)
        if route.ambiguous and top:
            kbs_used = sorted({c.kb for c in top[:3]})
        # a question built on a wrong assumption ("Is your Chennai office open on Saturday?") is short of evidence by
        # nature - the city is in no source; it goes on to the LLM and the correction step instead of a bare decline
        premise_question = self.llm is not None and bool(top) and (convo.has_premise(original)
                                                                  or convo.asks_existence(original))
        if not top or (self._insufficient(expanded, top) and not premise_question):
            # an opinion / comparison / worry ("any negatives?", "any alternative", "I assume lots of problems"):
            # answer the point the user raised instead of the bare "no confirmed information" sentence
            # a concept question ('benefits of cloud computing') gets the general explanation, not the opinion reply
            kind = "" if concept else (convo.opinion_kind(original) or convo.opinion_kind(standalone) or llm_opinion)
            if kind:
                base["route"]["refusal_kind"] = kind
                return ChatResponse(answer=convo.opinion_reply(kind), answer_type="refusal", knowledge_bases=kbs_used,
                                    golden_match=golden_info, retrieved=retrieved_dbg, **base)
            # a short question about a documented term that we could not pin down ("What does mean by
            # certificate?"): ask what the user means, with the documented topics, rather than decline
            unclear = ""
            if not (convo.has_premise(original) or convo.asks_existence(original)):
                unclear = self._unclear_term_clarification(query, reranked) \
                    or self._unclear_term_clarification(convo.strip_social(original), reranked)
            if concept:
                general = self._general_response(original, concept, base, related=self._bullets(unclear),
                                                 knowledge_bases=kbs_used, retrieved=retrieved_dbg,
                                                 reason="not enough evidence in the documentation")
                if general is not None:
                    return general
            if unclear:
                base["route"]["unclear_term"] = True
                return ChatResponse(answer=unclear, answer_type="clarification", knowledge_bases=kbs_used,
                                    retrieved=retrieved_dbg, **base)
            ask = agents.clarification_for(plan, stage="decline") if s.clarifier_agent else ""
            if ask:
                base["route"]["clarifier"] = "decline"
                tracing.note(clarifier="decline")
                return ChatResponse(answer=ask, answer_type="clarification", knowledge_bases=kbs_used,
                                    retrieved=retrieved_dbg, **base)
            return ChatResponse(answer=REFUSAL_TEXT, answer_type="refusal", knowledge_bases=kbs_used,
                                golden_match=golden_info, retrieved=retrieved_dbg, **base)

        comparison = route.intent == "comparison"
        with stage("context_ms"):
            # a part of a split article is widened to the whole article (later steps and notes are kept); not for a
            # comparison or multi-part question, where each part needs its own slot
            whole = s.article_context_chars > 0 and not comparison and len(sub_questions) < 2
            refs = select_context(top, s.max_context_chars,
                                  article_parts=self._article_parts if whole else None,
                                  article_chars=s.article_context_chars)
        if any(r.context_text and r.context_text != str(r.metadata.get("parent_text") or "") for r in refs):
            base["route"]["whole_article"] = True
        steps_question = convo.asks_how_to(original) or convo.asks_how_to(standalone)
        llm_result: LLMResult | None = None
        llm_ui_action = "none"
        report: GroundingReport | None = None
        warnings: list[str] = []
        answer_type = "extractive"
        answer = ""
        if self.llm is not None:
            try:
                with stage("context_ms"):
                    system, user_prompt = build_answer_prompt(
                        standalone, refs, history, comparison, route.entities, original=original,
                        language=reply_language(original, understanding.language if understanding else None))
                tracing.add_prompt(system, user_prompt)
                llm_result = self.llm.complete(system, user_prompt, json_mode=s.structured_reply,
                                               max_tokens=max(s.llm_max_tokens_steps, s.llm_max_tokens)
                                               if steps_question else None)
                structured = parse_reply(llm_result.text) if s.structured_reply else None
                if structured is not None:
                    llm_result.text, llm_ui_action = structured.reply, structured.ui_action
                    base["route"]["structured_reply"] = structured.parsed
                timings.set("llm_ttft_ms", llm_result.ttft_ms)
                timings.set("llm_generation_ms", llm_result.generation_ms)
                timings.set("llm_total_ms", llm_result.latency_ms)
                base["route"]["provider"] = getattr(llm_result, "provider_name", "") or llm_result.provider
                answer = remove_invalid_citations(normalize_citations(llm_result.text), {r.sid for r in refs})
                answer = remove_unknown_urls(answer, {str(r.metadata.get("source_url") or "") for r in refs})
                answer_type = "generated"
                if is_refusal(answer):
                    # the question presupposes something no source mentions ("which of your offices in <city>",
                    # "since you store data on <provider>", "how do I upload <file type>"): one focused call corrects
                    # it from the facts the sources do state (rule 2a) instead of declining; it still declines when
                    # the sources say nothing on that point. Plain yes/no questions never trigger it.
                    assumed = self._terms_missing_from(original, refs)
                    if convo.has_premise(original) or (assumed and (convo.asks_how_to(original)
                                                                    or convo.asks_existence(original))):
                        fixed = self._correct_assumption(original, refs, assumed, llm_result)
                        if fixed:
                            warnings.append("wrong assumption corrected on retry"
                                            + (": " + ", ".join(assumed) if assumed else ""))
                            answer = remove_unknown_urls(fixed, {str(r.metadata.get("source_url") or "")
                                                                 for r in refs})
                if comparison or "|" in answer:
                    tidied = tidy_table_answer(answer)
                    if tidied != answer:
                        warnings.append("removed an empty table row or closing summary line")
                        answer = tidied
                # the user's own words too: on the recovery pass `query` is the rewrite ("... usage count"), and the
                # guards must still see "how many" / the named platform of what the user actually asked
                asked = f"{query} {standalone}" + (f" {original}" if original != query else "")
                undocumented = self._undocumented_terms(asked, answer)
                if undocumented:
                    # the question asks about something no indexed document mentions (e.g. "iOS", "Aadhaar") and the
                    # answer repeats it: that claim cannot come from the sources -> "no confirmed information"
                    warnings.append("answer asserts undocumented term(s): " + ", ".join(undocumented))
                    answer, answer_type = REFUSAL_TEXT, "refusal"
                elif self._yes_to_undocumented(query, asked, answer):
                    # "Does it have an iOS app?" -> "Yes, it offers a mobile app [S1]": the "yes" confirms the
                    # undocumented part without naming it (gpt-oss-20b on 8 Dec), so the check above misses it
                    warnings.append("answer says yes about undocumented term(s)")
                    answer, answer_type = REFUSAL_TEXT, "refusal"
                uncounted = uncounted_numbers(asked, answer, refs)
                if uncounted:
                    # "How many universities use it?": the model counted a list itself - no stated total exists
                    warnings.append("answer states a count the sources do not: " + ", ".join(uncounted))
                    answer, answer_type = REFUSAL_TEXT, "refusal"
                with stage("grounding_ms"):
                    report = lexical_grounding(answer, refs, standalone, s.grounding_min_support)
                    if s.grounding_mode == "llm" and not report.is_refusal and report.supported:
                        report = llm_grounding(self.llm, answer, refs)
                if s.grounding_mode != "off" and not report.supported and report.unsupported_sentences \
                        and not report.unsupported_numbers:
                    # drop only the sentences the sources do not back; keep the answer if the rest passes the check
                    trimmed = trim_unsupported(answer, report)
                    trimmed_report = lexical_grounding(trimmed, refs, standalone, s.grounding_min_support) \
                        if trimmed else None
                    if trimmed_report is not None and trimmed_report.supported and not trimmed_report.is_refusal:
                        warnings.append(f"removed {len(report.unsupported_sentences)} unsupported sentence(s)")
                        answer, report = trimmed, trimmed_report
                if s.grounding_mode != "off" and not report.supported:
                    warnings.append("Generated answer failed grounding check; extractive fallback used")
                    answer = extractive_answer(expanded, refs, comparison, route.entities) + UNVERIFIED_NOTE
                    answer_type = "extractive_fallback"
                # answer verifier agent (backend/agents/verifier.py): every number, limit, name, link and rule of
                # the draft is checked against the sources - also a fact that belongs to a different document
                if s.verifier_agent and answer_type == "generated" and not is_refusal(answer) \
                        and agents.needs_verification(answer, s.verifier_scope):
                    with stage("verifier_ms"):
                        verdict = agents.verify_answer(self.llm, original, answer, refs)
                    if verdict.ok:
                        base["route"]["verifier"] = {"verdict": verdict.verdict,
                                                     "unsupported": verdict.unsupported[:5]}
                        tracing.note(verifier=verdict.to_dict())
                        checked = agents.apply_verification(answer, verdict)
                        if checked and checked != answer:
                            warnings.append(f"verifier removed {len(verdict.unsupported)} unsupported claim(s)")
                            answer = checked
                            report = lexical_grounding(answer, refs, standalone, s.grounding_min_support)
                        elif not checked:
                            warnings.append("verifier: answer not supported by the sources; declined")
                            answer, answer_type = REFUSAL_TEXT, "refusal"
                        elif verdict.verdict != "supported":
                            warnings.append("verifier flagged claim(s) it could not locate in the answer")
            except LLMRefusal as exc:
                logger.warning("LLM declined to answer (%s)", exc)
                warnings.append("llm_refusal")
                answer, answer_type = REFUSAL_TEXT, "refusal"
            except AllProvidersDown as exc:     # failover chain exhausted: static reply + the best sources
                logger.error("All LLM providers down (%s) - static fallback reply", exc)
                warnings.append("llm_unavailable")
                product = current_product()
                answer = product.replies.service_unavailable.format(support=product.support_contact,
                                                                    faqs=product.examples_markdown)
                answer_type, report = "service_unavailable", None
            except Exception as exc:
                logger.exception("LLM generation failed; using extractive answer")
                warnings.append(f"LLM unavailable: {type(exc).__name__}")
                answer = ""
        undocumented_ask = re.match(r"^\s*(does|do|is|are|can|could|will|would|has|have)\b", query or "", re.IGNORECASE) \
            and self._undocumented_terms(query, query)
        if not answer and undocumented_ask:
            # yes / no question about something no document mentions ("Does it have an iOS app?"): quoting a loosely
            # related passage would read like a "yes" - say there is no confirmed information instead
            warnings.append("question asks about undocumented term(s): " + ", ".join(undocumented_ask))
            answer, answer_type = REFUSAL_TEXT, "refusal"
        if not answer and answer_type == "extractive" and partial_golden and GoldenMatcher.is_direct(golden_best):
            # two-part question whose first part has an approved answer, but the LLM failed: the approved answer
            # (it names the items, so the count can be read from it) is better than declining both parts
            warnings.append("LLM failed: approved answer for the main part")
            resp = self._golden_response(golden_best, golden_info, base)
            resp.warnings = list(dict.fromkeys((resp.warnings or []) + warnings))
            return resp
        if not answer and self.llm is not None and answer_type == "extractive":
            # the LLM is configured but failed (rate limit, outage): the checks that leave declining to the model
            # were skipped, so the extractive answer must pass them itself or decline (2 Dec eval: MS2-MS5, O11)
            unsafe = self._fallback_unsafe(f"{query} {standalone}", top)
            if unsafe:
                warnings.append("extractive fallback declined: " + unsafe)
                answer, answer_type = REFUSAL_TEXT, "refusal"
        if not answer:
            answer = extractive_answer(expanded, refs, comparison, route.entities)
            answer_type = "extractive"
            asked = f"{query} {standalone}"
            plain = strip_citations(answer)
            if self.llm is not None and ((COUNT_QUESTION_RE.search(asked) and not states_count_of(asked, plain))
                                         or (YEAR_QUESTION_RE.search(asked) and not YEAR_RE.search(plain))):
                # "How many universities use it?" / "In which year was it founded?": a quoted passage without the
                # count or year asked for reads like an answer
                warnings.append("extractive fallback declined: the count or year asked for is not stated")
                answer, answer_type = REFUSAL_TEXT, "refusal"
        if report is None or answer_type != "generated":
            report = lexical_grounding(answer, refs, standalone, s.grounding_min_support)
        if is_refusal(answer):
            answer_type = "refusal"
            # the model (or the undocumented-term guard) declined an opinion / comparison / worry question:
            # reply to its point, as when nothing was retrieved
            # a concept question ('benefits of cloud computing') gets the general explanation, not the opinion reply
            kind = "" if concept else (convo.opinion_kind(original) or convo.opinion_kind(standalone) or llm_opinion)
            ask = agents.clarification_for(plan, stage="decline", warnings=warnings) \
                if s.clarifier_agent and not kind else ""
            if kind:
                answer = convo.opinion_reply(kind)
                base["route"]["refusal_kind"] = kind
            elif ask:
                base["route"]["clarifier"] = "decline"
                tracing.note(clarifier="decline")
                return ChatResponse(answer=ask, answer_type="clarification", knowledge_bases=kbs_used,
                                    retrieved=retrieved_dbg, warnings=warnings,
                                    model=llm_result.model if llm_result else "extractive", **base)
            elif concept and llm_result is not None:
                # the documentation was searched and the model found no answer in it: a general explanation
                general = self._general_response(original, concept, base, knowledge_bases=kbs_used,
                                                 retrieved=retrieved_dbg, reason="the sources do not answer it")
                if general is not None:
                    return general
        used = cited_ids(answer) or ([refs[0].sid] if answer_type != "refusal" else [])
        citations = self._citations(refs, used)
        confidence = round(min(1.0, top[0].rerank_score * (0.5 + 0.5 * report.faithfulness)), 3)
        resp = ChatResponse(answer=answer, answer_type=answer_type, knowledge_bases=kbs_used, citations=citations,
                            ui_action=llm_ui_action if answer_type == "generated" else "none",
                            golden_match=golden_info, grounding=report.to_dict(), confidence=confidence,
                            contains_sample_data=any(c.is_sample for c in citations), retrieved=retrieved_dbg,
                            warnings=warnings, model=llm_result.model if llm_result else "extractive", **base)
        if llm_result:
            resp.prompt_tokens, resp.completion_tokens = llm_result.prompt_tokens, llm_result.completion_tokens
            resp.cost_usd = round(llm_result.cost_usd(s), 6)
            resp.tokens_per_second = llm_result.tokens_per_second
        return resp

    # ================================================================== helpers
    def _record_metrics(self, resp: "ChatResponse", user: AuthenticatedUser, session_id: str, channel: str,
                        assistant: str, error: str) -> None:
        s, t = self.settings, resp.timings
        embed_tokens = 0
        if s.embedding_price_per_1m:   # only API embedders cost money; local models are free per request
            embed_tokens = max(1, len(str(resp.route.get("rewritten_query", "")).split()) * 2)
        embedding_cost = embed_tokens * s.embedding_price_per_1m / 1_000_000
        rerank_cost = (len(resp.retrieved) / 1000) * s.rerank_price_per_1k if s.rerank_price_per_1k else 0.0
        retrieval = t.get("retrieval_ms", 0.0)
        try:
            repository.write_request_metric(
                channel=channel, assistant=assistant, username=user.username, session_id=session_id or "",
                answer_type=resp.answer_type, knowledge_bases=",".join(resp.knowledge_bases),
                success=not error, error=error, model=resp.model or ("extractive" if not resp.prompt_tokens else ""),
                end_to_end_ms=resp.latency_ms, ttft_ms=t.get("response_ttft_ms", resp.latency_ms),
                llm_ttft_ms=t.get("llm_ttft_ms", 0.0), llm_generation_ms=t.get("llm_generation_ms", 0.0),
                llm_total_ms=t.get("llm_total_ms", 0.0), retrieval_ms=retrieval,
                vector_search_ms=t.get("vector_search_ms", 0.0), bm25_search_ms=t.get("bm25_search_ms", 0.0),
                rerank_ms=t.get("rerank_ms", 0.0), context_ms=t.get("context_ms", 0.0),
                tokens_per_second=resp.tokens_per_second, input_tokens=resp.prompt_tokens,
                output_tokens=resp.completion_tokens, llm_cost_usd=resp.cost_usd,
                embedding_cost_usd=round(embedding_cost, 8), rerank_cost_usd=round(rerank_cost, 8),
                total_cost_usd=round(resp.cost_usd + embedding_cost + rerank_cost, 8), timings=t,
                **self._request_log_fields(resp))
        except Exception:   # metrics must never break a user request
            logger.exception("Could not record request metrics")
        if s.metrics_enabled:
            try:
                from backend.observability.metrics import record_request

                record_request(resp, channel, current_product().product_id, error)
            except Exception:
                logger.exception("Could not update Prometheus metrics")

    @staticmethod
    def _conversation_state(session_id: str, history: list[dict], persist: bool) -> str:
        """Stored state of a persisted session; for client-supplied history (Open WebUI, evaluation): "closing" when
        the last assistant turn was the goodbye."""
        if persist:
            return repository.get_conversation_state(session_id)
        last = next((h for h in reversed(history) if h.get("role") == "assistant"), None)
        return "closing" if last and last.get("answer_type") in ("closing", "closed") else "active"

    @staticmethod
    def _apply_ui_action(resp: "ChatResponse") -> None:
        """Front-end action + conversation state from the answer type; an LLM-chosen action is kept for answers."""
        if resp.answer_type == "closing":
            resp.ui_action, resp.conversation_state = "show_rating", "closing"
            return
        resp.conversation_state = "active"
        if resp.answer_type == "escalation":
            resp.ui_action = "show_escalation"
        elif resp.answer_type == "access_denied" and resp.route.get("guest"):
            resp.ui_action = "show_login"
        elif resp.answer_type not in ("generated", "extractive_fallback"):
            resp.ui_action = "none"
        if resp.ui_action == "show_rating":          # only the goodbye shows the rating
            resp.ui_action = "none"

    @staticmethod
    def _versions(resp: "ChatResponse") -> dict[str, str]:
        try:
            from backend.indexing.versions import index_version_label, prompt_version_label

            return {"index_version": index_version_label(list(resp.knowledge_bases)),
                    "prompt_version": prompt_version_label()}
        except Exception:
            return {}

    def _cached_response(self, query: str, user: AuthenticatedUser, allowed_kbs: list[str] | None, qvec,
                         session_id: str) -> "ChatResponse | None":
        """Exact / semantic cache hit for the standalone question (RESPONSE_CACHE_ENABLED), else None."""
        try:
            with stage("cache_lookup_ms"):
                kbs = list(allowed_kbs) if allowed_kbs is not None else get_index_manager().kb_names()
                hit = response_cache.lookup(response_cache.begin(query, kbs, user.roles, qvec))
        except Exception:
            logger.exception("Response cache lookup failed - answering normally")
            response_cache.clear_pending()
            return None
        if hit is None:
            return None
        return ChatResponse(answer=hit["answer"], session_id=session_id, message_id=None,
                            answer_type=hit["answer_type"], knowledge_bases=hit["knowledge_bases"],
                            citations=[Citation(**c) for c in hit["citations"]], confidence=hit["confidence"],
                            golden_match=hit.get("golden_match"), grounding=hit.get("grounding"),
                            model=hit.get("model", ""), contains_sample_data=hit.get("contains_sample_data", False),
                            route=hit.get("route", {}) | {"cache_hit": True, "cache": hit["_cache"]})

    def _request_log_fields(self, resp: "ChatResponse") -> dict:
        """Full request logging: which index / prompt / provider produced the answer and what was retrieved."""
        from backend.indexing.versions import index_version_label, prompt_version_label

        route = resp.route or {}
        return {
            "index_version": index_version_label(list(resp.knowledge_bases)),
            "prompt_version": prompt_version_label(),
            "provider": str(route.get("provider") or (self.settings.effective_llm_provider if resp.prompt_tokens else ""))[:64],
            "intent": str(route.get("intent", ""))[:32],
            "cache_hit": bool(route.get("cache_hit")),
            "golden_hit": resp.answer_type.startswith("golden"),
            "refused": resp.answer_type in REFUSED_ANSWER_TYPES,
            "retrieved": [{"id": r.get("id"), "kb": r.get("kb"), "score": r.get("score")} for r in resp.retrieved[:10]],
            "message_id": resp.message_id,
        }

    # ------------------------------------------------------------------ conversational layer + scope
    def _undocumented_terms(self, question: str, answer: str) -> list[str]:
        """Specific terms of the question (a product, platform, acronym) that occur in NO indexed document but do
        appear in the generated answer.

        A word counts as specific when the user wrote it like a name or acronym ("iOS", "SLA", "Android" mid-sentence)
        or it is not an everyday English word ("uptime", "aadhaar"). Everyday words missing from the documents
        ("ordinary", "forgot") are paraphrases, not new facts - the grounding check handles those."""
        low = (answer or "").lower()
        terms: dict[str, None] = {}
        for m in re.finditer(r"[A-Za-z][A-Za-z0-9]{2,}", question or ""):
            raw, w = m.group(0), m.group(0).lower()
            if w in terms or self._known_word(w):
                continue
            sentence_start = not (question or "")[: m.start()].strip() or \
                (question or "")[: m.start()].rstrip()[-1:] in ".?!:"
            name_like = any(c.isupper() for c in raw[1:]) or (raw[0].isupper() and not sentence_start) \
                or w in PLATFORM_TERMS
            if name_like or not is_common_word(w):
                terms[w] = None
        return [w for w in terms if re.search(rf"\b{re.escape(w)}\b", low) and not self._only_corrected(w, low)]

    def _terms_missing_from(self, question: str, refs) -> list[str]:
        """Name-like words of the question ("Bangalore", "AWS") that the retrieved SOURCES do not contain - what a
        presupposing question takes for granted that the model cannot find in front of it."""
        corpus = " ".join(str(getattr(r, "text", "") or "") for r in refs).lower()
        out: list[str] = []
        for m in re.finditer(r"[A-Za-z][A-Za-z0-9]{2,}", question or ""):
            raw, w = m.group(0), m.group(0).lower()
            before = (question or "")[: m.start()].rstrip()
            name_like = (raw[0].isupper() and before and before[-1:] not in ".?!:") or any(c.isupper() for c in raw[1:])
            if name_like and w not in out and not re.search(rf"\b{re.escape(w)}", corpus):
                out.append(w)
        return out

    def _correct_assumption(self, question: str, refs, assumed: list[str], llm_result: LLMResult) -> str:
        """Ask the model only to correct the question's wrong assumption from the SOURCES (CORRECTION_PROMPT).
        Returns the correction - tagged with a valid source, not a decline - or "" (then the decline stands).
        The tokens are added to `llm_result`."""
        user = CORRECTION_PROMPT.format(assumed=f" ({', '.join(assumed)})" if assumed else "",
                                        sources=format_sources(refs), question=question)
        try:
            # at "low" reasoning effort gpt-oss-120b answers NONE even when the SOURCES list the offices (ML5, 3 Dec)
            with reasoning_effort("medium"):
                out = self.llm.complete(CORRECTION_SYSTEM, user, max_tokens=800)
        except Exception as exc:          # the decline stands
            logger.warning("assumption correction failed: %s", exc)
            return ""
        llm_result.prompt_tokens += out.prompt_tokens or 0
        llm_result.completion_tokens += out.completion_tokens or 0
        text = self._accepted_correction(out, refs)
        primary = getattr(self.llm, "model", "")
        if not text and primary and getattr(out, "model", primary) != primary:
            # answered by the fallback model (primary rate-limited): gpt-oss-20b answered NONE 8 times out of 9 where
            # gpt-oss-120b corrected 4 of 4 (8 Dec) - wait out a short cool-down and ask the primary once more
            wait = self.llm.primary_wait_seconds() if hasattr(self.llm, "primary_wait_seconds") else 0.0
            if wait <= CORRECTION_RETRY_MAX_WAIT:
                time.sleep(wait)
                try:
                    with reasoning_effort("medium"):
                        out = self.llm.complete(CORRECTION_SYSTEM, user, max_tokens=800)
                except Exception as exc:
                    logger.warning("assumption correction retry failed: %s", exc)
                    return ""
                llm_result.prompt_tokens += out.prompt_tokens or 0
                llm_result.completion_tokens += out.completion_tokens or 0
                text = self._accepted_correction(out, refs)
        return text

    @staticmethod
    def _office_answer(question: str) -> str:
        """"No - we don't have an office in Bangalore. Our offices are in Hyderabad (head office), ..." for an existence
        question about a place that is neither an office nor one of the product's office place names; "" otherwise
        (a known place, or the product lists no offices - then the normal pipeline answers)."""
        product = current_product()
        offices = list(getattr(product, "office_locations", []) or [])
        place = convo.existence_place(question or "")
        if not offices or not place:
            return ""
        known = [re.sub(r"\s*\(.*?\)", "", n).split(",")[0].strip().lower()
                 for n in offices + list(getattr(product, "office_place_names", []) or [])]
        low = place.lower()
        if any(k and re.search(rf"\b{re.escape(k)}\b", low) for k in known):
            return ""
        shown = place if place[:1].isupper() else place.title()
        listed = ", ".join(offices[:-1]) + " and " + offices[-1] if len(offices) > 1 else offices[0]
        return _replies().no_office.format(place=shown, offices=listed)

    @staticmethod
    def _website_answer(question: str) -> str:
        """"The <Company> website is https://<company-site>/" for a request for a website address; the websites of
        the names asked about, else all of the product's websites. "" when the message does not ask for one."""
        websites = dict(current_product().websites or {})
        names = convo.website_names(convo.strip_social(question or ""))
        if names is None or not websites:
            return ""
        template = _replies().website
        return "\n".join(template.format(name=n, url=websites[n]) for n in (names or list(websites)))

    def _yes_to_undocumented(self, query: str, asked: str, answer: str) -> bool:
        """A yes / no question about something no indexed document mentions, answered with "Yes"."""
        if not re.match(r"^\s*(does|do|is|are|can|could|will|would|has|have)\b", query or "", re.IGNORECASE):
            return False
        if not re.match(r"^\W*yes\b", strip_citations(answer or ""), re.IGNORECASE):
            return False
        return bool(self._undocumented_terms(asked, asked))

    @staticmethod
    def _accepted_correction(out: LLMResult, refs) -> str:
        """The correction text when it is usable - tagged with a valid source, not NONE / a decline - else ""."""
        text = (out.text or "").strip()
        if text.startswith("{"):          # a model that still answers in the JSON reply format
            parsed = parse_reply(text)
            text = parsed.reply.strip() if parsed is not None else ""
        text = remove_invalid_citations(normalize_citations(text), {r.sid for r in refs})
        if not text or text.strip(" .\"'").upper() == "NONE" or is_refusal(text) or len(text) > 600 \
                or not re.search(r"\[S\d+\]", text):
            return ""
        return text

    @staticmethod
    def _only_corrected(term: str, answer_low: str) -> bool:
        """True when every mention of `term` in the answer corrects a wrong assumption of the question rather than
        asserting something about it: "the data is stored on Microsoft Azure, not AWS [S1]", "only PDF files,
        not Word documents", "offices in Hyderabad ..., not in Bangalore". The documented fact must be in the same
        sentence (a source tag) - "it does not have an iOS app" still counts as an undocumented claim."""
        hits = 0
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer_low):
            if not re.search(rf"\b{re.escape(term)}\b", sentence):
                continue
            hits += 1
            t = re.escape(term)
            corrected = re.search(rf"(,|;|\(|—|-)\s*(and\s+)?not\s+(in\s+|on\s+|at\s+|an?\s+|the\s+)?{t}\b"
                                  rf"|\b(instead of|rather than)\s+(an?\s+|the\s+)?{t}\b"
                                  # "Bangalore is not among them / not listed": points to a list the sources give.
                                  # ("there is no X" / "X is not supported" stay unaccepted - they would let a made-up
                                  # negative answer a plain yes/no question that must be declined)
                                  rf"|\b{t}\b\s+(is|are)\s+not\s+(among|listed|one of|in the list|part of)", sentence)
            if not (corrected and re.search(r"\[s\d+\]", sentence)):
                return False
        return hits > 0

    @staticmethod
    def _broad_topic_clarification(query: str, history: list[dict], top: list[Candidate],
                                   ranked: list[Candidate] | None = None) -> str:
        """For a bare topic request ("Tell me about the review.") with no confident match, ask which of the
        matching documented topics the user means instead of answering one of them. "" = answer normally.
        Options: the best passage, then other re-ranked passages whose title mentions the topic."""
        topic = convo.broad_topic(query, history)
        if not topic or not top:
            return ""
        if convo.definition_topic(query):
            # "what does certificate mean?": a high score is not enough - the re-ranker also rates "What does the
            # verification result mean?" highly. Answer only when a source is about that term itself (it is moved
            # first, so the answer starts from the definition).
            defining = next((c for c in top if ChatService._defines(topic, c)), None)
            if defining is not None:
                top.remove(defining)
                top.insert(0, defining)
                return ""
        elif top[0].rerank_score >= BROAD_TOPIC_CONFIDENT:
            return ""
        pool = list(top) + [c for c in (ranked or [])[:15] if c.id not in {t.id for t in top}]
        options = ChatService._topic_options(topic, pool, first_any=not convo.definition_topic(query))
        if len(options) < 2:
            return ""
        bullets = "\n".join(f"- {o[0].upper()}{o[1:]}" for o in options)
        return f"Could you tell me which part of **{topic}** you mean? For example:\n{bullets}"

    @staticmethod
    def _out_of_box_concept(*questions: str) -> str:
        """The general concept a definition question asks about when it is outside the product's own terms
        ("machine learning", "cloud computing", "smart contract"), else "". Product terms come from the product
        config's `domain_terms` (certificate, credential, blockchain ...)."""
        terms = {stem(t.lower()) for t in current_product().domain_terms for t in t.split()}
        for q in questions:
            concept = convo.general_concept(convo.strip_social(q or ""))
            if concept and not ({stem(w) for w in re.findall(r"[a-z0-9]+", concept.lower())} & terms):
                return concept
        return ""

    def _general_concept(self, *questions: str) -> str:
        """The field concept a general question asks about ("smart contract"), or "" (see intent.general_concept).
        Only with an LLM and GENERAL_ANSWERS on - there is no general explanation without a model."""
        if self.llm is None or not self.settings.general_answers:
            return ""
        return next((c for c in (convo.general_concept(convo.strip_social(q)) for q in questions if q) if c), "")

    def _general_response(self, question: str, concept: str, base: dict, related: list[str] | None = None,
                          knowledge_bases: list[str] | None = None, retrieved: list[dict] | None = None,
                          reason: str = "") -> "ChatResponse | None":
        """A short, labelled general explanation of a field concept the documentation does not cover ("What is a
        smart contract?"), with the documented topics that mention it. None when the model fails, says NONE, or
        writes anything about a company / product (names, "we" / "our", links, contacts) - the caller then keeps
        its own reply. Never used for facts about the company or its products."""
        from backend.generation.prompt_builder import load_prompt
        from backend.routing.router import names_alternation

        product = current_product()
        field = product.description or product.covers_text("and")     # the meaning that fits ("certificate")
        try:
            result = self.llm.complete("You explain general technology concepts briefly and neutrally.",
                                       load_prompt("general_prompt.txt").format(
                                           concept=concept, question=question, field=field),
                                       max_tokens=500, temperature=0.2)
        except Exception as exc:
            logger.warning("general answer failed (%s)", exc)
            return None
        text = strip_citations(result.text or "").strip()
        names = "|".join(n for n in names_alternation().split("|") if n)
        if (not text or text.upper().startswith("NONE") or len(text) > 1800
                or (names and re.search(rf"\b(?:{names})\b", text, re.IGNORECASE))
                or re.search(r"\b(?:we|our|ours|us)\b", text, re.IGNORECASE)
                or re.search(r"https?://|www\.|@[a-z0-9-]+\.|\+?\d[\d\s-]{8,}\d", text, re.IGNORECASE)):
            logger.info("general answer rejected for %r", question)
            return None
        replies = product.replies
        answer = f"{text}\n\n{replies.general_note.format(company=product.company_short or product.company)}"
        if related:
            bullets = "\n".join(f"- {r}" for r in related[:3])
            answer += f"\n\n{replies.general_related.format(product=product.display_name)}\n{bullets}"
        base["route"]["general_concept"] = concept
        base["route"]["general_reason"] = reason
        resp = ChatResponse(answer=answer, answer_type="general", knowledge_bases=knowledge_bases or [],
                            confidence=0.5, retrieved=retrieved or [], model=result.model,
                            warnings=["general explanation (not from the documentation)"], **base)
        resp.prompt_tokens, resp.completion_tokens = result.prompt_tokens, result.completion_tokens
        resp.cost_usd = round(result.cost_usd(self.settings), 6)
        return resp

    @staticmethod
    def _bullets(text: str) -> list[str]:
        """The "- item" lines of a clarifying question (the documented topics it offers)."""
        return [ln[2:].strip() for ln in (text or "").splitlines() if ln.startswith("- ")]

    @staticmethod
    def _defines(term: str, cand: Candidate) -> bool:
        """The passage's title is about `term` itself ("What is a certificate?", "About <Product>"), not about
        one detail of it ("What does the verification result mean?")."""
        title = str(cand.meta.get("question") or cand.meta.get("section") or "").lower()
        term_stems = {stem(w) for w in re.findall(r"[a-z]{2,}", term.lower())}
        title_stems = {stem(w) for w in re.findall(r"[a-z]{2,}", title)
                       if w not in STOPWORDS and w not in convo.QUESTION_WORDS and w not in UNCLEAR_FILLER_WORDS}
        if not term_stems or not term_stems <= title_stems:
            return False
        extra = title_stems - term_stems
        # "How do I know if the certificate is valid?" mentions the term but asks something else
        return not extra or (len(extra) <= 1 and bool(re.match(r"\s*(?:what\s+(?:is|are|does)|about|define)\b", title)))

    @staticmethod
    def _topic_options(topic: str, pool: list[Candidate], first_any: bool = False, limit: int = 3) -> list[str]:
        """Titles of documented topics (FAQ questions / sections) that mention a word of `topic` - the choices
        offered in a clarifying question. first_any: the best passage is offered even without the word."""
        stems = {stem(w) for w in re.findall(r"[a-z]{2,}", topic.lower())}
        options: list[str] = []
        for i, c in enumerate(pool):
            title = str(c.meta.get("question") or c.meta.get("section") or "")
            title = re.sub(r"^(?:admin|user|verifier|faq)\s*:\s*", "", title.replace("*", ""), flags=re.I).strip()
            title = title.rstrip("?").strip()
            if title.isupper():
                title = title.capitalize()
            mentions = bool(stems & {stem(w) for w in re.findall(r"[a-z]{2,}", title.lower())})
            if title and len(title) <= 90 and ((i == 0 and first_any) or mentions) \
                    and title.lower() not in {o.lower() for o in options}:
                options.append(title)
            if len(options) == limit:
                break
        return options

    @staticmethod
    def _unclear_term_clarification(question: str, ranked: list[Candidate]) -> str:
        """A short question about a documented term that found no confident answer ("What does mean by
        certificate?", "certificate meaning?"): ask what the user wants to know about it, with the documented
        topics that mention the term, instead of "I don't have confirmed information". "" when the question is long,
        has no documented term, or one of its terms is in none of the topics (then it really is undocumented:
        "What is the CEO's salary?" stays a decline)."""
        words = re.findall(r"[a-z0-9']+", (question or "").lower())
        terms = [w for w in words if len(w) >= 3 and w not in STOPWORDS and w not in convo.QUESTION_WORDS
                 and w not in UNCLEAR_FILLER_WORDS]
        if not terms or len(terms) > 3 or len(words) > 9:
            return ""
        topic = convo.definition_topic(question) or " ".join(terms)
        options = ChatService._topic_options(topic, ranked[:20])
        titled = {stem(w) for o in options for w in re.findall(r"[a-z]{3,}", o.lower())}
        if len(options) < 2 or any(stem(t) not in titled for t in terms):
            return ""
        bullets = "\n".join(f"- {o[0].upper()}{o[1:]}" for o in options)
        return (f"I want to make sure I answer the right thing about **{topic}**. Could you tell me a bit more about "
                f"what you'd like to know? For example:\n{bullets}\n\nOr type your full question and I'll answer it.")

    @staticmethod
    def _known_word(word: str) -> bool:
        """A common English function word or a term that occurs in an indexed knowledge base."""
        if word in STOPWORDS or word in convo.QUESTION_WORDS:
            return True
        token = stem(word.lower())
        manager = get_index_manager()
        return any(token in manager.get(kb).doc_freq for kb in manager.kb_names())

    def _conversational_response(self, message: convo.MessageIntent, query: str, user: AuthenticatedUser,
                                 session_id: str, history: list[dict] | None = None) -> ChatResponse | None:
        """Direct reply (no retrieval, no LLM) for messages that are not knowledge questions; None otherwise."""
        if message.needs_rag:
            return None
        route = {"intent": "greeting", "knowledge_bases": [], **message.to_dict()}
        if message.intent in (convo.GREETING, convo.SMALL_TALK, convo.CLOSING):
            first = not any(h.get("role") == "assistant" for h in (history or []))
            # a reaction / small talk recognised by the clean-up call carries its fixed reply
            reply = message.reply if message.intent == convo.SMALL_TALK and message.reply else \
                small_talk_reply(query, user.roles, first=first, intent=message.intent)
            return ChatResponse(answer=reply,
                                session_id=session_id,
                                message_id=None, answer_type="closing" if is_closing(query) else "greeting",
                                confidence=1.0, route=route)
        if message.intent == convo.FRUSTRATION:
            return ChatResponse(answer=message.reply, session_id=session_id, message_id=None,
                                answer_type="frustration", confidence=1.0, route=route | {"intent": "frustration"})
        if message.intent in (convo.ACCOUNT, convo.ESCALATION):
            return ChatResponse(answer=message.reply, session_id=session_id, message_id=None,
                                answer_type="account" if message.intent == convo.ACCOUNT else "escalation",
                                confidence=1.0, route=route | {"intent": message.intent.lower()})
        if message.intent == convo.OUT_OF_SCOPE:
            return ChatResponse(answer=self.settings.out_of_scope_text, session_id=session_id, message_id=None,
                                answer_type="out_of_scope", route=route | {"intent": "out_of_scope"})
        # typo / incomplete input, vague question, gibberish: ask the user - never guess, never refuse
        return ChatResponse(answer=message.reply or convo.rephrase_text(), session_id=session_id, message_id=None,
                            answer_type="clarification", confidence=1.0, route=route | {"intent": "clarify"})

    def _lenient_scope(self, route: RouteDecision, understanding: Understanding | None, query: str, roles: set[str],
                       allowed_kbs: list[str] | None, qvec) -> str:
        """Replace the keyword-only out-of-scope decision with an LLM / semantic check (lenient).

        * keyword router says out of scope ("unknown subject" / no KB matched): ask the LLM scope classifier (reusing
          the normalization verdict when there is one). IN_SCOPE, or a retrieved passage scoring at least
          SCOPE_RETRIEVAL_MIN_SCORE, -> answer from the knowledge bases; OUT_OF_SCOPE -> refuse; UNCLEAR -> clarify.
        * router found a knowledge base but the LLM said OUT_OF_SCOPE: refuse only if retrieval also finds nothing.
        Deliberate exclusions (HR topics) and assistant scoping are never overridden. Returns the action taken."""
        s = self.settings
        reason = route.reason or ""
        verdict = understanding.scope if understanding else None
        kbs = [kb for kb in self.router.kb_cfgs() if route_allows(kb, roles) and (allowed_kbs is None or kb in allowed_kbs)]
        if route.intent in ("kb_query", "comparison"):
            if verdict == "OUT_OF_SCOPE" and self._scope_score(query, roles, kbs, qvec) < s.scope_retrieval_min_score:
                route.intent, route.reason = "out_of_scope", "scope check: clearly unrelated"
                return "llm_out_of_scope"
            return ""
        if route.intent != "out_of_scope" or not (reason.startswith(("unknown subject", "no knowledge base matched"))
                                                  or route.method == "llm") or not kbs:
            return ""
        if verdict is None and self.llm is not None and s.normalization_llm:
            judged = llm_understand(query, self.llm)
            verdict = judged[1] if judged else None
        if verdict == "OUT_OF_SCOPE":
            return "llm_out_of_scope"
        if verdict == "GREETING":
            route.intent, route.reason = "greeting", "scope check: greeting"
            return "greeting"
        if verdict == "IN_SCOPE" or self._scope_score(query, roles, kbs, qvec) >= s.scope_retrieval_min_score:
            route.intent, route.knowledge_bases = "kb_query", kbs
            route.reason = f"scope check: {'llm in scope' if verdict == 'IN_SCOPE' else 'relevant documents found'}"
            return "llm_in_scope" if verdict == "IN_SCOPE" else "retrieval_in_scope"
        if verdict == "UNCLEAR" and not convo.opinion_kind(query) \
                and not (understanding and understanding.message_type == "opinion"):
            # ("any alternative" stays out of scope: the out-of-scope path replies to that point, never "clarify?")
            route.intent, route.reason = "clarify", "scope check: unclear"
            route.clarification = convo.INCOMPLETE_REPLY
            return "unclear"
        return "out_of_scope"

    def _scope_score(self, query: str, roles: set[str], kbs: list[str], qvec) -> float:
        """Best reranked passage score for the query across the given knowledge bases (semantic scope evidence)."""
        candidates: list[Candidate] = []
        for kb in kbs:
            candidates += self.retriever.retrieve(query, kb, roles, top_n=10, query_vector=qvec)
        ranked = self.reranker.rerank(query, candidates) if candidates else []
        return ranked[0].rerank_score if ranked else 0.0

    def _golden_response(self, golden_best: GoldenMatch, golden_info: dict | None, base: dict,
                         answer_type: str = "golden_direct") -> ChatResponse:
        cand = Candidate(chunk=golden_best.chunk, kb=golden_best.kb, rerank_score=golden_best.score)
        ref = SourceRef(sid="S1", candidate=cand, is_golden=True, metadata=golden_best.chunk.metadata)
        return ChatResponse(answer=golden_best.answer, answer_type=answer_type, knowledge_bases=[golden_best.kb],
                            citations=self._citations([ref], ["S1"]), golden_match=golden_info,
                            confidence=round(golden_best.score, 3),
                            contains_sample_data=bool(golden_best.chunk.metadata.get("is_sample")),
                            retrieved=[{"id": cand.id, "kb": cand.kb, "score": round(golden_best.score, 3),
                                        "doc_name": cand.meta.get("doc_name"), "qid": golden_best.qid}], **base)

    @staticmethod
    def _semantic_golden_ok(golden_best: GoldenMatch | None, ce_top: Candidate | None) -> bool:
        """Use an approved answer for a paraphrased question when its meaning is very close (dense similarity), or
        close enough AND the re-ranker's own top source is that same approved Q&A / the same FAQ entry."""
        if golden_best is None or ce_top is None:
            return False
        if (golden_best.components or {}).get("question_kind_penalty"):
            return False                   # "WHO can use it?" vs the approved "WHY use it?" - a different question
        dense = float((golden_best.components or {}).get("dense", 0.0))
        if dense >= SEMANTIC_GOLDEN_STRONG:
            return True
        question = str(golden_best.chunk.metadata.get("question", "")).lower().rstrip("?. ")
        section = str(ce_top.meta.get("section", "")).lower()
        same_source = ce_top.id == golden_best.chunk.id or (bool(question) and question in section)
        return same_source and ce_top.rerank_score >= SEMANTIC_GOLDEN_RERANK and dense >= SEMANTIC_GOLDEN_MIN

    def _best_golden(self, query: str, route: RouteDecision, roles: set[str], qvec) -> GoldenMatch | None:
        """Best approved answer. Routed KBs are always searched; other accessible KBs only count when the
        match is strong enough for a direct answer (approved answers take priority over routing guesses)."""
        best: GoldenMatch | None = None
        for kb in get_index_manager().kb_names():
            if not get_index_manager().get(kb).golden or not (route_allows(kb, roles)):
                continue
            matches = self.golden.match(query, kb, roles, qvec, top_n=1)
            if not matches:
                continue
            m = matches[0]
            if kb not in route.knowledge_bases and not GoldenMatcher.is_direct(m):
                continue
            if best is None or m.score > best.score:
                best = m
        return best

    def _golden_assists(self, query: str, route: RouteDecision, roles: set[str], qvec,
                        exclude: GoldenMatch | None = None, n: int = GOLDEN_EXTRA_ASSISTS) -> list[GoldenMatch]:
        """Approved answers (routed, accessible KBs only) scoring >= the assist threshold, best first."""
        found: list[GoldenMatch] = []
        for kb in route.knowledge_bases:
            if not route_allows(kb, roles) or not get_index_manager().get(kb).golden:
                continue
            for m in self.golden.match(query, kb, roles, qvec, top_n=n + 1):
                if GoldenMatcher.is_assist(m) and (exclude is None or m.chunk.id != exclude.chunk.id):
                    found.append(m)
        return sorted(found, key=lambda m: m.score, reverse=True)[:n]

    @staticmethod
    def _article_parts(cand) -> list:
        """All parts of the matched article (same document + heading) from the in-memory index of its KB."""
        try:
            from backend.retrieval.kb_index import get_index_manager

            return get_index_manager().get(cand.kb).article_parts(str(cand.meta.get("doc_id") or ""),
                                                                  str(cand.meta.get("section") or ""))
        except Exception:
            logger.exception("Could not look up the article of %s", cand.id)
            return []

    def _retrieve_sub_questions(self, sub_questions: list[str], route: RouteDecision, roles: set[str],
                                candidates: list[Candidate]) -> dict[str, list[Candidate]]:
        """Retrieve every sub-question separately (plus its best approved answer) and add the results to
        `candidates`. Returns {sub_question: its own candidate pool} for the coverage check after re-ranking."""
        pools: dict[str, list[Candidate]] = {}
        by_id = {c.id: c for c in candidates}
        for sq in sub_questions:
            expanded = self.router.expand(sq)
            svec = self.embedder.embed_query(expanded)
            pool = self._retrieve(expanded, route, roles, svec, top_n=SUB_QUESTION_TOP_N)
            pool += [Candidate(chunk=m.chunk, kb=m.kb, fused_score=0.0)
                     for m in self._golden_assists(expanded, route, roles, svec, n=1)
                     if m.chunk.id not in {c.id for c in pool}]
            for c in pool:
                if c.id not in by_id:
                    by_id[c.id] = c
                    candidates.append(c)
            pools[sq] = pool
        return pools

    def _ensure_sub_question_coverage(self, top: list[Candidate], ranked: list[Candidate],
                                      pools: dict[str, list[Candidate]]) -> list[Candidate]:
        """Every part of a multi-part question gets at least one source: when none of a sub-question's two best
        chunks (re-ranked against the sub-question itself) made the context, its best one is added."""
        min_score = self.settings.min_rerank_score
        out, have = list(top), {c.id for c in top}
        by_id = {c.id: c for c in ranked}

        def page(c: Candidate) -> tuple:
            return (c.meta.get("doc_name") or c.meta.get("source_file") or "", c.meta.get("section") or c.id)

        pages = {page(c) for c in top}
        added = 0
        for sq, pool in pools.items():
            if not pool:
                continue
            # re-rank copies: the shared candidates keep their scores against the full question
            scored = [c for c in self.reranker.rerank(sq, [replace(c, debug=dict(c.debug)) for c in pool])
                      if c.rerank_score >= min_score]
            # covered only when this part's own best page is in the context: for "revoking vs recalling" the
            # Recall article can rank second for "revoking a certificate", but it does not answer that part
            if not scored or scored[0].id in have or page(scored[0]) in pages:
                continue
            best = by_id.get(scored[0].id, scored[0])
            # a leading slot, right after the best source: for "difference between revoking and recalling" the Revoke
            # article answers half of the question, so it must not sit behind loosely related "difference" FAQs
            out.insert(min(len(out), 1 + added), best)
            added += 1
            have.add(best.id)
            pages.add(page(best))
        return out

    def _with_implied_subject(self, query: str, route: RouteDecision, reranked: list[Candidate]) -> str:
        """The question with the company named ("who is the HR?" -> "who is the HR of <Company>?") when it names
        no product, company or entity and nothing scored above the re-rank threshold; "" otherwise."""
        from backend.routing.router import names_alternation

        if route.entities or route.intent == "comparison" or not query.strip():
            return ""
        if reranked and reranked[0].rerank_score >= self.settings.min_rerank_score:
            return ""
        names = "|".join(n for n in names_alternation().split("|") if n)
        if names and re.search(rf"\b(?:{names})\b", query, re.IGNORECASE):
            return ""
        company = current_product().display_name
        return f"{query.rstrip(' ?')} of {company}?" if company else ""

    def _retrieve(self, query: str, route: RouteDecision, roles: set[str], qvec, top_n: int = 25,
                  variants: list[str] | None = None) -> list[Candidate]:
        """Hybrid retrieval per routed KB. `variants`: further phrasings of the same question - when given (and
        MULTI_QUERY_RETRIEVAL is on) every phrasing is searched and the lists are fused (retrieve_multi)."""
        merged: dict[str, Candidate] = {}
        if route.intent == "comparison" and len(route.entities) >= 2:
            for entity in route.entities:
                others = [e for e in route.entities if e != entity]
                sub_query = query
                for o in others:
                    sub_query = sub_query.replace(o, " ")
                sub_query = f"{entity} {sub_query}"
                for kb in route.knowledge_bases:
                    for cand in self.retriever.retrieve(sub_query, kb, roles, top_n=15, entities=[entity]):
                        if cand.id not in merged or cand.fused_score > merged[cand.id].fused_score:
                            merged[cand.id] = cand
        else:
            phrasings = list(dict.fromkeys([query] + [v for v in (variants or []) if v and v.strip()]))
            phrasings = phrasings[: max(1, self.settings.multi_query_max)]
            multi = self.settings.multi_query_retrieval and len(phrasings) > 1
            vectors = [qvec] + [self.embedder.embed_query(v) for v in phrasings[1:]] if multi else None
            for kb in route.knowledge_bases:
                found = (self.retriever.retrieve_multi(phrasings, kb, roles, top_n=top_n, entities=route.entities,
                                                       query_vectors=vectors) if multi else
                         self.retriever.retrieve(query, kb, roles, top_n=top_n, entities=route.entities,
                                                 query_vector=qvec))
                for cand in found:
                    merged[cand.id] = cand
        return list(merged.values())

    @staticmethod
    def _ensure_entity_coverage(top: list[Candidate], ranked: list[Candidate], entities: list[str]) -> list[Candidate]:
        out = list(top)
        for entity in entities:
            if not any(c.meta.get("entity_name") == entity for c in out):
                extra = next((c for c in ranked if c.meta.get("entity_name") == entity), None)
                if extra:
                    out.append(extra)
        return out

    @staticmethod
    def _golden_covers(query: str, match: GoldenMatch, max_missing: float = GOLDEN_MAX_MISSING_INTENT) -> bool:
        """Safety check: the approved Q&A must cover the question's specific (high-IDF) terms, so an approved
        answer is never returned for a different question that merely looks similar."""
        m = match.chunk.metadata
        text = " ".join(str(m.get(k, "")) for k in ("question", "alternates", "keywords", "answer"))
        if weighted_coverage(query, text, match.kb) < 0.5:
            return False
        # The approved QUESTION side (question, rephrasings, keywords) must also carry the query's intent: e.g.
        # "What are the BENEFITS of blockchain certificates?" must not reuse "What is a blockchain certificate?".
        from backend.common.text_utils import content_terms
        terms = content_terms(query)
        q_side = content_terms(" ".join(str(m.get(k, "")) for k in ("question", "alternates", "keywords")))
        missing = terms - q_side
        if not terms or not missing:
            return True
        idx = get_index_manager().get(match.kb)
        weights = {t: idx.idf(t) for t in terms}
        return sum(weights[t] for t in missing) / (sum(weights.values()) or 1.0) <= max_missing

    @staticmethod
    def _apply_entity_focus(ranked: list[Candidate], entities: list[str]) -> None:
        """For questions about a specific product, prefer its chunks and demote chunks about other products."""
        wanted = {e.lower() for e in entities}
        for c in ranked:
            name = str(c.meta.get("entity_name", "")).lower()
            if name and name not in wanted:
                c.rerank_score *= 0.6
            elif c.entity_match:
                c.rerank_score = min(1.0, c.rerank_score + 0.1)
        ranked.sort(key=lambda c: c.rerank_score, reverse=True)

    @staticmethod
    def _relative_cutoff(top: list[Candidate], ratio: float) -> list[Candidate]:
        """Drop passages far weaker than the best one instead of always filling every slot: a question with one
        relevant FAQ entry no longer sends four loosely related passages along with it. The best passage is always
        kept; ratio <= 0 disables the cutoff."""
        if ratio <= 0 or len(top) <= 1:
            return top
        floor = ratio * max(c.rerank_score for c in top)
        return [top[0]] + [c for c in top[1:] if c.rerank_score >= floor]

    @staticmethod
    def _distinct_top(ranked: list[Candidate], k: int,
                      threshold: float = NEAR_DUPLICATE_CONTAINMENT) -> list[Candidate]:
        """The first k candidates, skipping one whose text nearly repeats a candidate already taken (the same FAQ
        answer as an approved row, its help-centre copy and the website page): the slot goes to the next distinct
        source, so the model reads more facts in the same context. A skipped chunk fills a slot only when fewer
        than k distinct ones exist."""
        kept: list[Candidate] = []
        kept_terms: list[set[str]] = []
        skipped: list[Candidate] = []
        for c in ranked:
            if len(kept) >= k:
                break
            terms = content_terms(str(c.meta.get("answer") or c.chunk.text))
            if len(terms) >= NEAR_DUPLICATE_MIN_TERMS and any(
                    len(terms & t) / min(len(terms), len(t)) >= threshold
                    for t in kept_terms if len(t) >= NEAR_DUPLICATE_MIN_TERMS):
                skipped.append(c)
                continue
            kept.append(c)
            kept_terms.append(terms)
        return kept + skipped[: k - len(kept)]

    def _fallback_unsafe(self, question: str, top: list[Candidate]) -> str:
        """Why an extractive answer must not be given after the LLM failed, or "".

        With an LLM configured, `_insufficient` trusts a confident re-ranker and leaves declining to the model. When
        the model then fails, the quoted passage gets no such check. Declined here:
        - two or more content words of the question absent from the top passages ("uptime SLA", "24x7 phone",
          "Aadhaar-based identity"): the passage is about a neighbouring topic. A paraphrase usually misses one
          word ("receives", "rules"). Premise questions ("Since it stores data on AWS ...") are kept: the passage
          states the facts that correct the premise.
        - a question about something no indexed document mentions (undocumented-term guard)."""
        if not top:
            return "no sources"
        if convo.has_premise(question):
            return ""
        unknown = self._undocumented_terms(question, question)
        if unknown:
            return "undocumented term(s): " + ", ".join(unknown)
        text = " ".join(str(c.meta.get("embed_text") or c.chunk.text) for c in top[:3]).lower()
        present = {stem(w) for w in re.findall(r"[a-z0-9]+", text)}
        # a list question ("list the certificate modes and ...") spreads its terms over all the passages it uses
        listing = re.search(r"\b(list|all|every|modes|types|options)\b", question, re.IGNORECASE)
        if listing:
            present |= {stem(w) for c in top for w in
                        re.findall(r"[a-z0-9]+", str(c.meta.get("embed_text") or c.chunk.text).lower())}

        def absent(word: str) -> bool:      # "pre-printed": every part must be present
            return any(stem(p) not in present for p in word.split("-") if p)
        missing = sorted({w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9-]{2,}", question)
                          if w.lower() not in STOPWORDS and w.lower() not in INSTRUCTION_WORDS
                          and absent(w.lower())})
        if len(missing) >= 2:
            return "not in the sources: " + ", ".join(missing)
        return ""

    def _insufficient(self, query: str, top: list[Candidate]) -> bool:
        """Refuse when even the best chunks cover too little of the question's specific (high-IDF) terms."""
        if self.llm is not None and top and top[0].rerank_score >= LLM_CONFIDENT_RERANK:
            return False   # the reranker is confident; the LLM + grounding check decide (handles paraphrases)
        query = query.replace("(context:", "(")   # the follow-up marker word itself is not a term to cover
        best_cov = max(weighted_coverage(query, (c.meta.get("embed_text") or c.chunk.text), c.kb) for c in top[:3])
        threshold = self.settings.min_query_coverage_llm if self.llm is not None else self.settings.min_query_coverage
        return best_cov < threshold

    @staticmethod
    def _citations(refs: list[SourceRef], used: list[str]) -> list[Citation]:
        by_id = {r.sid: r for r in refs}
        out = []
        for sid in used:
            ref = by_id.get(sid)
            if not ref:
                continue
            m = ref.metadata
            page = m.get("page")
            out.append(Citation(
                id=sid, doc_name=str(m.get("doc_name", "")), kb=str(m.get("kb", "")),
                source_file=str(m.get("source_file", "")),
                page=int(page) if isinstance(page, (int, float)) and page and page > 0 else None,
                section=str(m.get("section", "")), doc_id=str(m.get("doc_id", "")),
                version=int(m["version"]) if str(m.get("version", "")).isdigit() else None, qid=str(m.get("qid", "")),
                snippet=(str(m.get("answer")) if ref.is_golden else ref.matched_text)[:300],
                score=round(ref.candidate.rerank_score, 3), is_sample=bool(m.get("is_sample")), is_golden=ref.is_golden,
                url=str(m.get("source_url") or ""), question=str(m.get("question") or "") if ref.is_golden else ""))
        return out


_service: ChatService | None = None


def get_chat_service() -> ChatService:
    global _service
    if _service is None:
        _service = ChatService()
    return _service
