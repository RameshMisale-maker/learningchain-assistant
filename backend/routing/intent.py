"""Conversational intelligence layer - understands WHAT KIND of message arrived before any retrieval runs.

Before this layer every input was treated as a knowledge question: "Ho", "Wht", "What is", "xyz123" or
"Tell me more" went through routing/retrieval and came back as "outside what I can help with" or "insufficient
information". Now each message is classified first:

    GREETING                  hi, hello, good morning (+ typos such as "helo")       -> direct reply, no retrieval
    SMALL_TALK                how are you, thanks, ok, bye                           -> direct reply, no retrieval
    TYPO_OR_INCOMPLETE_INPUT  ho, wht, hw, "what is", "how to", "tell me"             -> smart clarification
    CLARIFICATION_REQUIRED    what?, which one?, when?                               -> clarification (history-aware)
    UNKNOWN_OR_GIBBERISH      xyz123, @@@###, asdfghjkl                              -> ask to rephrase
    OUT_OF_SCOPE_QUERY        tell me a joke, weather ...                            -> polite scope reply
    FOLLOW_UP_QUERY           tell me more, explain the second point, its features   -> context resolution -> RAG
    KNOWLEDGE_QUERY           everything else                                        -> existing RAG pipeline

Design rules
* Rules first: greetings, typos, gibberish and obvious small talk never cost an LLM call.
* The LLM (if configured) is consulted only for short messages the rules cannot place (unknown words).
* The user's original text is never changed - suggestions are offered, not applied - and knowledge queries reach
  retrieval exactly as typed. Safety checks (injection, restricted topics) run BEFORE this layer, so nothing here
  can bypass them, and no reply in this module states product facts (no invented information).
"""
from __future__ import annotations

import difflib
import logging
import re
from functools import lru_cache
from dataclasses import dataclass
from typing import Callable

from backend.common.text_utils import STOPWORDS
from backend.routing.router import FOLLOW_UP_RE, greeting_re, names_alternation, refers_back, without_acronyms

logger = logging.getLogger(__name__)

GREETING = "GREETING"
SMALL_TALK = "SMALL_TALK"
TYPO_OR_INCOMPLETE = "TYPO_OR_INCOMPLETE_INPUT"
CLARIFICATION = "CLARIFICATION_REQUIRED"
KNOWLEDGE = "KNOWLEDGE_QUERY"
FOLLOW_UP = "FOLLOW_UP_QUERY"
OUT_OF_SCOPE = "OUT_OF_SCOPE_QUERY"
GIBBERISH = "UNKNOWN_OR_GIBBERISH"
ACCOUNT = "ACCOUNT_SPECIFIC"          # this user's own payment / receipt / verification status - no lookup tools
ESCALATION = "ESCALATION"            # complaint, refund dispute, legal or harassment issue -> human support
FRUSTRATION = "FRUSTRATION"          # anger, insults, swearing: stay calm, ask what went wrong
CLOSING = "CLOSING"                  # the user is ending the conversation ("no thanks", "that's all", "bye")
INTENTS = (GREETING, SMALL_TALK, TYPO_OR_INCOMPLETE, CLARIFICATION, KNOWLEDGE, FOLLOW_UP, OUT_OF_SCOPE, GIBBERISH, ACCOUNT,
           ESCALATION, FRUSTRATION, CLOSING)

# Ending the conversation: "no" after "anything else?", "that's all", "bye" -> goodbye + rating request.
CLOSING_RE = re.compile(r"^\s*(no|nope|nah|no\s*,?\s*thanks?|no\s*,?\s*thank\s*(you|u)|no\s+more(\s+questions?)?|"
                        r"nothing(\s+else)?|that'?s\s+(all|it)|that\s+is\s+(all|it)|i'?m\s+done|im\s+done|"
                        r"all\s+good|i'?m\s+good|bye+|goodbye|good\s*bye|see\s+(you|ya)|take\s+care)\s*[!.?]*\s*$",
                        re.IGNORECASE)
# Short acknowledgements after a goodbye: no LLM call, no new message, the rating stays visible.
ACK_WORDS = {"ok", "okay", "okk", "k", "kk", "thanks", "thank you", "thank u", "thanku", "thankyou", "thx", "ty",
             "bye", "bye bye", "goodbye", "done", "ok thanks", "okay thanks", "ok thank you", "okay thank you",
             "ok bye", "okay bye", "thanks bye", "cool", "great", "fine", "sure", "alright", "all right", "noted"}
_ACK_EMOJI = ("👍", "🙏", "😊", "🙂", "✅", "👌")   # thumbs up, folded hands, ...
# a reaction to the last answer, not a new question: "that is great", "that's very helpful", "great answer",
# "wow, awesome", "got it", "makes sense" (punctuation already removed; a negative "that is not good" does not match)
PRAISE_RE = re.compile(
    r"^(oh |wow |ok |okay |ah )?((that'?s|that s|that is|this is|it'?s|it s|it is|you are|you'?re|you re) )?"
    r"((so|very|really|super|pretty|quite|truly) )?"
    r"(great|good|nice|cool|awesome|amazing|perfect|excellent|helpful|useful|wonderful|fantastic|brilliant|"
    r"clear|informative|superb|impressive|lovely|interesting)"
    r"( (answer|reply|response|info|information|explanation|job|work|one))?( (thanks|thank you|thank u|thx))?$"
    r"|^((that|this|it) (helps|helped|is what i needed|answers my question)|got it|understood|makes sense|"
    r"well done|good job|great job|nice one)( (thanks|thank you|thank u|thx))?$")
# "okay hello chatbot, Ramesh here", "hi, this is Ramesh", "hello bot I am Priya" - a greeting with an introduction
_GREETING_INTRO = (
    r"^\s*(?:(?:ok(?:ay)?|so|well|hi+|hello+|hey+|helo|hai|namaste|good\s+(?:morning|afternoon|evening))[\s,!.]*)+"
    r"(?:(?:there|team|all|chatbot|chat\s*bot|bot|assistant|{names})[\s,!.]*)?"
    r"(?:(?:i\s*am|i'?m|im|this\s+is|it'?s|my\s+name\s+is|myself)\s+[a-z][a-z.'-]*(?:\s+[a-z][a-z.'-]*)?"
    r"|[a-z][a-z.'-]*(?:\s+[a-z][a-z.'-]*)?\s+(?:here|this\s+side))?[\s,!.]*$")
_GREETING_WORD = re.compile(r"\b(hi+|hello+|hey+|helo|hai|namaste|good\s+(morning|afternoon|evening))\b", re.IGNORECASE)


_OWN_DATA_RE = re.compile(r"\b(my|mine|our|ours|i|i'm|i've|me|we|us)\b", re.IGNORECASE)
_PRONOUN_RE = re.compile(r"\b(it|this|that|them|those|these|one)\b", re.IGNORECASE)
_PRONOUNS = {"it", "this", "that", "them", "those", "these", "one"}
VAGUE_PRONOUN_REPLY = ("Sure - which feature or item do you mean? Please mention it in your question, and I'll walk you "
                       "through it.")


_INTRO_NAME_RE = re.compile(
    r"\b(?:i\s*am|i'm|im|this\s+is|my\s+name\s+is|myself|it'?s)\s+([a-z][a-z'-]{1,30})\b|"
    r"\b([a-z][a-z'-]{1,30})\s+(?:here|this\s+side)\b", re.IGNORECASE)
_NOT_NAMES = {"back", "here", "new", "fine", "good", "ok", "okay", "looking", "trying", "a", "an", "the", "from",
              "with", "student", "admin", "user", "verifier", "chatbot", "bot", "assistant", "there", "again", "just",
              "also", "still", "so", "well", "hello", "hi", "hey", "not", "very", "really", "interested", "confused"}


def introduced_name(text: str) -> str:
    """The name a user gives in a greeting ("Ramesh here", "this is Priya", "I am Ravi") - "" when there is none.
    Only counted when the message also greets ("hi", "hello", "good morning") or the name is written with a capital
    letter, so "this is useless" or "I am stuck" are never taken as names."""
    text = text or ""
    greets = bool(_GREETING_WORD.search(text))
    for m in _INTRO_NAME_RE.finditer(text):
        raw = (m.group(1) or m.group(2) or "").strip("'-")
        name = raw.lower()
        if not raw or name in _NOT_NAMES or name in STOPWORDS or FRUSTRATION_RE.search(raw):
            continue
        if greets or raw[:1].isupper():
            return raw[:1].upper() + raw[1:].lower()
    return ""


def mentions_own_data(text: str) -> bool:
    """The user refers to their own account / records ("my payment", "our verification status", "I paid")."""
    return bool(_OWN_DATA_RE.search(text or ""))


# what a user's own ACCOUNT record is about - "I", "me" alone is not enough ("I assume there are a lot of problems
# using this application" is an opinion, not a request for account data)
_ACCOUNT_OBJECT_RE = re.compile(
    r"\b(payments?|paid|pay|charged|transactions?|refunds?|receipts?|invoices?|bills?|orders?|subscriptions?|"
    r"verification\s+status|status|profile|account|login|log\s+in|password|money|deducted|fees?|balance|"
    r"certificates?|records?|registration|enrol+ment|purchase\w*)\b", re.IGNORECASE)


def mentions_own_account(text: str) -> bool:
    """The user refers to their own account record: a first-person word AND an account object ("my payment",
    "I paid twice", "our verification status") - an opinion or worry that merely says "I" is not one."""
    return mentions_own_data(text) and bool(_ACCOUNT_OBJECT_RE.search(text or ""))


# Opinion / comparison / worry messages. The help content rarely covers them, so instead of the bare "no confirmed
# information" sentence the user gets a reply that answers the point they raised (see opinion_reply()).
_ALTERNATIVES_RE = re.compile(
    r"\b(alternatives?|alternate\s+(options?|tools?|products?|apps?|platforms?|solutions?)|competitors?|competition|"
    r"substitutes?|replacements?|instead\s+of\s+(it|this|that|using)|"
    r"(other|similar|better|another|different)\s+(options?|tools?|products?|apps?|applications?|platforms?|"
    r"software|solutions?|companies|providers?|vendors?))\b", re.IGNORECASE)
_LIMITATIONS_RE = re.compile(
    r"\b(negatives?|negative\s+(points?|sides?|aspects?)|disadvantages?|drawbacks?|downsides?|down\s+sides?|cons|"
    r"limitations?|weakness(es)?|demerits?|shortcomings?|flaws?|pitfalls?|bad\s+(points?|sides?|things?)|"
    r"risks?\s+of\s+using)\b", re.IGNORECASE)
_CONCERN_RE = re.compile(
    r"\b(i\s+(assume|think|feel|guess|suspect|believe|heard|fear|expect)|i'?m\s+(worried|afraid|concerned|scared|"
    r"not\s+sure)|i\s+am\s+(worried|afraid|concerned|scared|not\s+sure)|worried|concerned)\b.*\b(problems?|issues?|"
    r"difficult\w*|hard|complicated|complex|bugs?|errors?|troubles?|not\s+work\w*|doesn'?t\s+work|fail\w*|"
    r"unreliable|risky|unsafe|slow)\b", re.IGNORECASE)
# "is it worth using?", "why should I use it?", "what are the benefits?" - answered with the documented features
_VALUE_RE = re.compile(
    r"\b(worth\s+(it|using|trying|buying|the\s+(money|price|cost)|my\s+time)|"
    r"(should|would|must)\s+(i|we)\s+(use|buy|choose|try|go\s+for|adopt|pick)|"
    r"why\s+(should|would|do|must)\s+(i|we|anyone|someone|people)\s+(use|choose|buy|pick|need)|"
    r"why\s+(use|choose|pick)|benefits?|advantages?|pros|usp|value\s+(of|for)|"
    r"(is|are)\s+(it|this|that|they|you)(\s+(app|application|platform|product|tool|software|chatbot|bot|"
    r"assistant|service|system))?\s+(good|useful|helpful|any\s+good|reliable|valuable|effective)|"
    r"how\s+(does|can|will|would)\s+(it|this|that|you)\s+help|"
    r"what('?s|\s+is)\s+(good|special|great|unique)\s+about|what\s+makes\s+(it|this|you)\s+(good|special|different|better))\b",
    re.IGNORECASE)
_GENERIC_SUBJECT_WORDS = {"it", "this", "that", "they", "them", "you", "your", "app", "application", "platform",
                          "product", "products", "tool", "software", "system", "service", "services", "chatbot", "bot",
                          "assistant", "website", "site", "portal", "solution", "using", "use", "worth", "really",
                          "good", "useful", "helpful", "benefit", "benefits", "advantage", "advantages", "pros",
                          "should", "would", "why", "how", "help", "choose", "buy", "try", "value", "money", "time",
                          "price", "cost", "special", "unique", "great", "reliable", "valuable", "effective", "makes",
                          "different", "better", "anyone", "someone", "people", "need", "go", "adopt", "pick", "usp",
                          "trying", "buying", "any", "me", "my", "we", "our", "us", "i"}
OPINION_KINDS = ("alternatives", "limitations", "value", "concern")


def value_search_query(text: str, standalone: str) -> str:
    """Search query for a 'worth it / benefits' question: the product's key features and benefits, or - when the
    question names its own subject ('is bulk upload worth using?') - that subject's features and benefits."""
    from backend.products import current_product

    own = [w for w in _words(text) if w not in STOPWORDS and w not in QUESTION_WORDS and w not in _GENERIC_SUBJECT_WORDS]
    if own:
        return f"{standalone} - key features and benefits"
    return f"What are the key features and benefits of {current_product().covers_text('and')}?"


def opinion_kind(text: str) -> str:
    """'alternatives' / 'limitations' / 'concern' for an opinion, comparison or worry message, else ''."""
    t = text or ""
    if _ALTERNATIVES_RE.search(t):
        return "alternatives"
    if _LIMITATIONS_RE.search(t):
        return "limitations"
    if _VALUE_RE.search(t):
        return "value"
    if _CONCERN_RE.search(t):
        return "concern"
    return ""


def opinion_reply(kind: str) -> str:
    """The reply for an opinion / comparison / worry message the help content does not answer."""
    from backend.products import current_product

    product = current_product()
    template = {"alternatives": product.replies.opinion_alternatives, "limitations": product.replies.opinion_limitations,
                "value": product.replies.opinion_value, "concern": product.replies.opinion_concern}[kind]
    return template.format(product=product.covers_text("and"), support=product.support_contact_markdown,
                           help_topics=product.help_topics or ", ".join(product.topics))


# A question that takes something for granted: "Since it stores data on AWS, ...", "As you can edit our data, ...",
# "Which of your offices in Bangalore ...". Only these get the wrong-assumption retry (ChatService) - a plain yes/no
# question about something undocumented ("Does it support Aadhaar?") must still be declined.
PREMISE_RE = re.compile(r"^\s*(since|because|given\s+that|now\s+that|considering)\b|"
                        r"^\s*as\s+\w+(\s+\w+)?\s+(is|are|can|does|do|has|have|will|stores|uses|supports|offers)\b|"
                        r"\bwhich\s+(of\s+)?(your|the|its|their|\w+'s)\s+\w+\s+(in|at|on|from)\b|"
                        # "the <company> office in <city>", "your branch at <city>" (4 Dec live test)
                        r"\b(the|your|its|their|\w+'s)\s+(\w+\s+)?(office|offices|branch|branches|campus|centre|"
                        r"center|facility|headquarters|hq)\s+(in|at)\s+\w+|"
                        # "your <city> office", "<company>'s <city> branch"
                        r"\b(your|its|their|\w+'s)\s+\w+\s+(office|branch|campus|centre|center)\b", re.IGNORECASE)


def has_premise(text: str) -> bool:
    """The question presupposes a fact (see PREMISE_RE)."""
    return bool(PREMISE_RE.search(text or ""))


# A yes / no question about whether a place exists ("Do we have an office in Bangalore?", "Is there a branch in
# Chennai?", "Does the company have a presence in Dubai?"). When the sources list the real locations the honest reply is
# a confident "No - our offices are in ..." rather than "no confirmed information" (user request, 8 Dec).
EXISTENCE_RE = re.compile(
    r"^\s*(do|does|did|is|are|have|has)\b.{0,60}?\b(office|offices|branch|branches|campus|centre|center|facility|"
    r"presence|location|locations|headquarters|hq)\b.{0,40}?\b(in|at)\s+(?P<place>[^?.!,;]{2,60})", re.IGNORECASE)
_PLACE_STOP = re.compile(r"\s+(that|which|who|where|for|to|and|or|with|handling|handles|near|so|because)\b.*$",
                         re.IGNORECASE)


def asks_existence(text: str) -> bool:
    """A yes / no question about whether an office / branch / presence exists somewhere (see EXISTENCE_RE)."""
    return bool(EXISTENCE_RE.search(text or ""))


def existence_place(text: str) -> str:
    """The place asked about in an existence question: "Do we have an office in Bangalore that handles support?" ->
    "Bangalore"; "" when the message is not one."""
    m = EXISTENCE_RE.search(text or "")
    if not m:
        return ""
    place = _PLACE_STOP.sub("", m.group("place")).strip(" '\"")
    place = re.sub(r"^(the|a|an)\s+(city\s+of\s+)?", "", place, flags=re.IGNORECASE)
    return place[:40]


# "How do I upload <named file type> ...?" takes for granted that the named thing is supported
HOW_TO_RE = re.compile(r"^\s*(how\s+(do|can|should|would|could)\s+(i|we|you|one|users?)\b|how\s+to\b|steps\s+to\b|"
                       r"where\s+(do|can)\s+(i|we)\b)", re.IGNORECASE)


def asks_how_to(text: str) -> bool:
    """A how-to question ("How do I ...", "how to ...", "steps to ...")."""
    return bool(HOW_TO_RE.search(text or ""))


# "why?" / "why not?" / "how come?" - about the previous reply
WHY_RE = re.compile(r"^\s*(but\s+)?(why|why\s+not|why\s+so|how\s+come|why\s+is\s+that|why\s+can'?t\s+you|"
                    r"why\s+won'?t\s+you|why\s+don'?t\s+you)\s*[?!.]*\s*$", re.IGNORECASE)
DECLINE_TYPES = ("blocked", "restricted", "out_of_scope", "refusal", "account", "escalation", "access_denied")


def last_assistant_turn(history: list[dict] | None) -> dict:
    """The previous assistant message, whatever its type ({} when there is none)."""
    return next((h for h in reversed(history or []) if h.get("role") == "assistant"), {})


def why_reply(text: str, history: list[dict] | None) -> str:
    """'why?' right after a decline -> the reason for that decline; '' otherwise."""
    if not WHY_RE.match(text or ""):
        return ""
    kind = str(last_assistant_turn(history).get("answer_type") or "")
    if kind not in DECLINE_TYPES:
        return ""
    from backend.products import current_product

    product = current_product()
    template = product.replies.why_declined.get(kind, "")
    return template.format(product=product.covers_text("and"), support=product.support_contact_markdown)         if template else ""


# a short message that only makes sense with the previous turn: "any alternative?", "why?", "what else?"
_ELLIPTICAL_RE = re.compile(
    r"^\s*(why(\s+not)?|how\s+come|what\s+else|anything\s+else\s+like\s+(it|this|that)|such\s+as|like\s+what|"
    r"for\s+example|which\s+ones?|really|are\s+you\s+sure|any\s+(other|more)(\s+\w+)?)\s*[?.!]*\s*$", re.IGNORECASE)


def is_elliptical_follow_up(text: str) -> bool:
    """A short message whose subject is the previous turn ("any alternative", "any negatives?", "why?")."""
    words = _words(text)
    return bool(words) and len(words) <= 4 and (bool(_ELLIPTICAL_RE.match(text or "")) or bool(opinion_kind(text)))


# a question that asks about "them" without saying so: "how many are named?", "which one uses API integration?",
# "how many are there?", "who else?", "which of these is cheapest?"
_SUBJECTLESS_RE = re.compile(
    r"^\s*(?:and\s+|so\s+|ok(?:ay)?\s+)?(?:how\s+many|how\s+much|which\s+(?:one|ones)|which\s+of\s+(?:them|these|those)|"
    r"who\s+else|what\s+else|any\s+others?|the\s+(?:first|second|third|last)\s+one)\b"
    r"(?:\s+(?:are|is|were|was|do|does|did|of\s+them|there|named|listed|mentioned|in\s+total|altogether|exactly|"
    r"uses?|has|have|supports?|needs?|involves?|requires?|[a-z]+))*\s*[?.!]*\s*$", re.IGNORECASE)
_SUBJECT_NOUN_RE = re.compile(r"\bhow\s+(?:many|much)\s+(?!are\b|is\b|were\b|was\b|of\b|do\b|does\b|did\b|in\b|"
                              r"named\b|listed\b|mentioned\b|there\b|exactly\b|altogether\b)[a-z]+", re.IGNORECASE)


def is_subjectless_follow_up(text: str) -> bool:
    """"how many are named?" / "which one uses API integration?" after an answer: the subject is the previous
    turn. "How many universities use it?" names its subject and is a question of its own."""
    words = _words(text)
    return bool(words) and len(words) <= 7 and bool(_SUBJECTLESS_RE.match(text or "")) \
        and not _SUBJECT_NOUN_RE.search(text or "")


def is_vague_pronoun_question(text: str, history: list[dict] | None) -> bool:
    """A short question whose only subject is a pronoun with nothing to refer to ("How do I configure it?",
    "What is this?") - the topic is unknown, so ask instead of guessing."""
    if last_assistant_answer(history or []):
        return False                      # "it" can refer to the previous answer: a normal follow-up
    words = _words(text)
    if not words or len(words) > 7 or not _PRONOUN_RE.search(without_acronyms(text)):
        return False
    content = [w for w in words if w not in STOPWORDS and w not in QUESTION_WORDS and w not in _PRONOUNS
               and w not in {"i", "do", "does", "can", "how", "please", "pls"}]
    return len(content) <= 1             # at most the verb: "configure", "set", "use", "change"


_BROAD_TOPIC_RE = re.compile(
    r"^\s*(?:(?:can you |could you |please )?tell me (?:more )?about|what about|how about|and|"
    r"info(?:rmation)? (?:on|about))\s+(?:the |a |an |your |my )?(?P<topic>[a-z][\w-]*(?:\s+[a-z][\w-]*)?)"
    r"\s*[?.!]*\s*$", re.IGNORECASE)


def broad_topic(text: str, history: list[dict] | None) -> str:
    """The topic of a bare topic request with no question in it ("Tell me about the review.", "What about the
    fees?") when there is no earlier answer it could follow up on; "" otherwise. Such a request can mean several
    documented things, so the caller may ask which one is meant instead of picking one."""
    if last_assistant_answer(history or []):
        return ""                         # "what about the fees?" after an answer is a normal follow-up
    m = _BROAD_TOPIC_RE.match(text or "")
    return m.group("topic").strip() if m else definition_topic(text)


# "what does mean by certificate?", "what is meant by a certificate", "what does certificate mean?", "meaning of
# certificate", "define certificate", "what is a certificate?" - a one/two-word term asked for its meaning
_TERM = r"(?:the\s+|a\s+|an\s+)?(?P<topic>[a-z][\w-]*(?:\s+[a-z][\w-]*)?)"
_WHAT = r"(?:what|wat|wht)"
_DEFINITION_RES = [re.compile(r"^\s*" + p + r"\s*[?.!]*\s*$", re.IGNORECASE) for p in (
    _WHAT + r"\s+(?:does|do|is|it)\s+(?:it\s+)?(?:mean|means|meant)\s+(?:by\s+)?" + _TERM,
    _WHAT + r"\s+(?:does|do)\s+" + _TERM + r"\s+mean",
    r"(?:" + _WHAT + r"\s+is\s+the\s+)?meaning\s+of\s+" + _TERM,
    r"define\s+" + _TERM,
    _WHAT + r"\s+(?:is|are)\s+(?:a|an)\s+(?P<topic>[a-z][\w-]*)",
)]


# a question asking to explain a concept: "what is a smart contract?", "how does blockchain work?", "explain hashing",
# "benefits of cloud computing", "difference between AI and machine learning"
_CONCEPT_QUESTION_RE = re.compile(
    r"^\s*(?:(?:can|could)\s+you\s+|please\s+)?(?:"
    r"(?:what|wat|wht)\s*(?:is|are|'s|s)\b|what\s+(?:does|do)\b[^?]*\bmean|(?:what\s+is\s+the\s+)?meaning\s+of|define|"
    r"explain|describe|tell\s+me\s+(?:about|what)|how\s+(?:does|do|is|are)\b|why\s+(?:is|are|does|do)\b|"
    r"what\s+(?:are\s+)?(?:the\s+)?(?:benefits|advantages|disadvantages|uses|use\s+cases|types|features|"
    r"limitations|risks)\s+of|(?:what\s+is\s+the\s+)?difference\s+between|is\s+(?:a\s+|an\s+)?\w+(?:\s+\w+)?\s+(?:safe|secure)"
    r")\b", re.IGNORECASE)
# the question is about the company / product or the user, not the concept ("what is YOUR blockchain platform?",
# "how do I upload a certificate?", "what is the price?")
_NOT_GENERAL_RE = re.compile(
    r"\b(?:your|you|yours|our|ours|we|us|my|mine|i|me|company|product|platform|portal|admin|login|log\s+in|password|"
    r"account|dashboard|price|pricing|cost|fee|fees|office|contact|support|demo|customer|client|clients|module|"
    r"upload|download|template|templates|issue|issued|issuing|revoke|student|students|university|universities|"
    r"institution|institutions)\b", re.IGNORECASE)


def general_concept(text: str) -> str:
    """The concept of the product's field that a "what is ...?" / "how does ... work?" question asks about ("smart
    contract" for "What is a smart contract?"), or "" when the question is not a general concept question: it names
    the company / product, the user ("my", "I"), a product feature (upload, template, revoke ...), or no concept from
    the product config's `general_concepts`. Such a question may get a labelled general explanation when the
    documentation has no answer."""
    from backend.products import current_product

    t = (text or "").strip()
    words = _words(t)
    if not words or len(words) > 14 or not _CONCEPT_QUESTION_RE.match(t) or _NOT_GENERAL_RE.search(t):
        return ""
    names = "|".join(n for n in names_alternation().split("|") if n)   # the alternation may end with "|"
    if names and re.search(rf"\b(?:{names})\b", t, re.IGNORECASE):
        return ""
    lowered = " " + " ".join(words) + " "
    for concept in sorted(current_product().general_concepts, key=len, reverse=True):
        c = " ".join(_words(concept))
        if c and re.search(rf" {re.escape(c)}(?:s|es)? ", lowered):
            return concept
    return ""


# "give me the <company> website link", "what is your website?", "<product> URL" - not "how do I log in on the
# website?", "website terms of use" or "links to third-party websites"
_WEBSITE_RE = re.compile(r"\b(?:web\s*site|web\s*page|home\s*page|site\s+link|url|web\s*address|web\s*link)s?\b",
                         re.IGNORECASE)
_WEBSITE_NOT_RE = re.compile(
    r"\b(?:how|why|when|can\s+i|do\s+i|register|sign\s*up|log\s*in|login|upload|download|verify|terms|privacy|cookie|"
    r"third[\s-]*party|policy|policies|secure|safe|down|slow|error|not\s+working|on\s+the|in\s+the|from\s+the|"
    r"through\s+the|what\s+(?:is|are)\s+(?:a|an))\b", re.IGNORECASE)


def website_names(text: str) -> list[str] | None:
    """The message asks for a website address: the names it asks about ([] = no name given), or None when it does
    not ask for a website."""
    from backend.products import current_product

    t = text or ""
    if len(_words(t)) > 12 or not _WEBSITE_RE.search(t) or _WEBSITE_NOT_RE.search(t):
        return None
    websites = current_product().websites
    return [name for name in websites if re.search(rf"\b{re.escape(name)}\b", t, re.IGNORECASE)]


def definition_topic(text: str) -> str:
    """The term of a "what does X mean?" / "what is a X?" question ("" otherwise)."""
    for rx in _DEFINITION_RES:
        m = rx.match(text or "")
        if m:
            return m.group("topic").strip()
    return ""


def is_closing(text: str) -> bool:
    """The user is ending the conversation (e.g. "no" after "anything else?", "that's all", "bye")."""
    return bool(CLOSING_RE.match(text or ""))


def is_acknowledgement(text: str) -> bool:
    """A short acknowledgement (ok, okay, thanks, thank you, bye, done, a thumbs-up), case-insensitive, after
    removing punctuation, emoji skin tones and repeated letters ("okkk", "thanksss")."""
    t = (text or "").strip().lower()
    if not t:
        return False
    for emoji in _ACK_EMOJI:
        t = t.replace(emoji, " ok ")
    t = re.sub(r"[🏻-🏿️]", "", t)           # skin tones / variation selectors
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)                              # "okkkk" -> "ok", "thanksss" -> "thanks"
    t = re.sub(r"\s+", " ", t).strip()
    words = t.split()
    if words and len(words) <= 8 and PRAISE_RE.match(t):     # "that is great", "that's very helpful, thanks"
        return True
    if not words or len(words) > 4:
        return False
    if t in ACK_WORDS or " ".join(dict.fromkeys(words)) in ACK_WORDS:   # "ok ok" -> "ok"
        return True
    return all(w in {"ok", "okay", "thanks", "thank", "you", "u", "bye", "done", "great", "cool", "so", "much",
                     "very", "a", "lot", "again"} for w in words) and words[0] in {"ok", "okay", "thanks", "thank",
                                                                             "bye", "done", "great", "cool"}


@lru_cache(maxsize=8)
def _compile_intro(names: str):
    return re.compile(_GREETING_INTRO.replace("{names}", names), re.IGNORECASE)


def is_greeting_with_intro(text: str) -> bool:
    """A greeting, optionally addressing the bot and introducing the user, with no question in it."""
    from backend.routing.router import names_alternation

    t = (text or "").strip()
    return bool(t) and "?" not in t and bool(_GREETING_WORD.search(t)) and         bool(_compile_intro(names_alternation()).match(t))

# ---------------------------------------------------------------- social messages (greeting + name + "how are you")
# A message is "social" when nothing is left after removing these parts. Then every part gets answered (greeting,
# name, how-are-you); if a real question is left over it is answered as a question instead.
_SOCIAL_PARTS = [
    r"(?:good\s+(?:morning|afternoon|evening|day)|gud\s+(?:morning|mrng)|namaste|namaskar|greetings|"
    r"hi+|hello+|hey+|helo+|hai|hii+|yo|hiya)",                                       # greetings
    r"(?:how\s+(?:are|r)\s+(?:you|u|ya)(?:\s+(?:doing\s+today|doing|today|keeping))?(?:\s+today)?|"
    r"how\s+do\s+you\s+do|how(?:'s|\s+is)\s+(?:it\s+going|your\s+day|everything)|what'?s\s+up|wass?up|sup|"
    r"hope\s+(?:you(?:'re|\s+are)\s+)?(?:doing\s+)?(?:well|good|fine|great)(?:\s+today)?)",   # well-being
    r"(?:nice\s+to\s+(?:meet|talk\s+to)\s+you|pleased\s+to\s+meet\s+you|glad\s+to\s+meet\s+you|"
    r"(?:are\s+you|r\s+u)\s+(?:there|available|online))",                            # courtesy
    r"(?:(?:i\s*am|i'm|im|this\s+is|my\s+name\s+is|myself|it'?s)\s+[a-z][a-z'-]{1,30}"
    r"|[a-z][a-z'-]{1,30}\s+(?:here|this\s+side))",                                 # introductions
    r"(?:there|team|all|everyone|chatbot|chat\s*bot|bot|assistant|sir|madam|dear|friend)",   # addressing the bot
    r"(?:ok(?:ay)?|so|well|and|just|wanted\s+to\s+say|quick\s+one)",                   # fillers
]
_SOCIAL_RE = re.compile(r"\b(?:" + "|".join(_SOCIAL_PARTS) + r")\b", re.IGNORECASE)
_WELLBEING_RE = re.compile(_SOCIAL_PARTS[1], re.IGNORECASE)
_COURTESY_RE = re.compile(_SOCIAL_PARTS[2], re.IGNORECASE)
_HELLO_RE = re.compile(r"\b" + _SOCIAL_PARTS[0] + r"\b", re.IGNORECASE)


@dataclass
class SocialMessage:
    greeting: bool          # said hello
    wellbeing: bool         # asked how the assistant is ("how are you doing?")
    name: str               # name the user gave ("Ramesh here")
    courtesy: bool = False  # "nice to meet you", "are you there?"


def social_message(text: str) -> SocialMessage | None:
    """The message is purely social (greeting, name, how-are-you, courtesy) -> its parts; otherwise None.
    "Hi Ramesh here, how are you doing?" -> greeting + name + well-being. "Hi, how do I verify?" -> None."""
    from backend.routing.router import names_alternation

    t = (text or "").strip()
    if not t or not re.search(r"[a-z]", t, re.IGNORECASE) or FRUSTRATION_RE.search(t):
        return None                                   # anger / insults are handled by the frustration reply
    rest = _SOCIAL_RE.sub(" ", t)
    rest = re.sub(rf"\b({names_alternation()})\b", " ", rest, flags=re.IGNORECASE)     # "hello <product> bot"
    rest = re.sub(r"[\s,.!?;:'\"\-()]+", " ", rest).strip()
    if rest and not all(w.lower() in {"i", "and", "to", "you", "u", "the", "a", "dear", "today", "too"}
                        for w in rest.split()):
        return None
    greeting, wellbeing = bool(_HELLO_RE.search(t)), bool(_WELLBEING_RE.search(t))
    courtesy, name = bool(_COURTESY_RE.search(t)), introduced_name(t)
    if not (greeting or wellbeing or courtesy or name):
        return None                                   # only fillers ("ok so") - not a greeting
    return SocialMessage(greeting=greeting, wellbeing=wellbeing, name=name, courtesy=courtesy)


def greeting_line(prefix: str) -> str:
    """First line answering the greeting part of "Hi Ramesh here, how are you? How do I verify ...?" - "" if none."""
    social = social_message(prefix)
    if social is None:
        return ""
    name = social.name
    timed = re.search(r"\b(?:good|gud|gd)\s*(morning|afternoon|evening)\b", prefix or "", re.IGNORECASE)
    hello = f"Good {timed.group(1).lower()}" if timed else "Hi"
    line = f"{hello} {name}!" if name else f"{hello}!"
    if social.wellbeing:
        line += " I'm doing well, thanks for asking."
    return line


def strip_social(text: str) -> str:
    """Remove a leading greeting / name / how-are-you so the real question is searched on its own:
    "Hi Ramesh here, how do I revoke a certificate?" -> "how do I revoke a certificate?". Unchanged when nothing
    social leads the message or when too little would be left."""
    from backend.routing.router import names_alternation

    t = (text or "").strip()
    lead = re.compile(r"^\s*(?:(?:" + "|".join(_SOCIAL_PARTS) + rf"|{names_alternation()})\b[\s,.!?:;-]*)",
                      re.IGNORECASE)
    rest, changed = t, True
    while changed and rest:
        new = lead.sub("", rest, count=1)
        changed, rest = new != rest, new
    removed = t[:len(t) - len(rest)]
    # a product name on its own is the SUBJECT, not a greeting: "<Company> is what?" keeps its name ("hi <Company>
    # bot, how do I ...?" still loses both); and something must be left that asks about a topic
    if not _SOCIAL_RE.search(removed) or not [w for w in _words(rest) if w not in STOPWORDS and w not in QUESTION_WORDS]:
        return t
    return rest if rest != t and len(_words(rest)) >= 2 else t


# a question written subject-first: "<Company> is what?", "certificate means what?", "<Company> located where?"
_SUBJECT_FIRST_RE = re.compile(
    r"^\s*(?P<subj>[^?]{2,60}?)\s+(?:(?P<verb>is|are|was|were)\s+)?(?P<qw>what|who|where|when|why|how)"
    r"(?:\s+(?P<tail>is|are|it\s+is))?\s*\?*\s*$", re.IGNORECASE)
_SUBJECT_MEANS_RE = re.compile(r"^\s*(?P<subj>[^?]{2,60}?)\s+(?:means|meaning)(?:\s+what)?\s*\?*\s*$", re.IGNORECASE)


def reorder_question(text: str) -> str:
    """Put a subject-first question into normal order so it is understood like the usual wording:
    "<Company> is what?" -> "What is <Company>?", "certificate means what?" / "certificate meaning?" -> "What does
    certificate mean?". Anything else is returned unchanged."""
    t = (text or "").strip()
    m = _SUBJECT_MEANS_RE.match(t)
    if m and _content_words(m.group("subj")):
        return f"What does {m.group('subj').strip()} mean?"
    m = _SUBJECT_FIRST_RE.match(t)
    if not m:
        return t
    subj = m.group("subj").strip()
    first = _words(subj)[0] if _words(subj) else ""
    if first in QUESTION_WORDS or first in _ASKING_WORDS or not _content_words(subj):
        return t                                     # already a question ("how do I do what?") or no subject
    verb = (m.group("verb") or ("is" if m.group("tail") else "")).lower()
    if not verb:
        located = re.match(r"^(?P<s>.+?)\s+(?P<p>located|based|situated|headquartered|used|issued|stored)$", subj, re.I)
        if not located:
            return t                                 # "certificate what?" - too little to reorder safely
        # "<Company> located where?" -> "Where is <Company> located?"
        return f"{m.group('qw').capitalize()} is {located.group('s')} {located.group('p')}?"
    return f"{m.group('qw').capitalize()} {verb} {subj}?"


def _content_words(text: str) -> list[str]:
    return [w for w in _words(text) if w not in STOPWORDS and w not in QUESTION_WORDS]


INCOMPLETE_REPLY = "Sure - what would you like to know? Please share your full question."


# Product-specific replies come from the product config (config/products/<id>.yaml -> replies).
def _replies():
    from backend.products import current_product
    return current_product().replies


def rephrase_text() -> str:
    return _replies().rephrase


def account_reply() -> str:
    return _replies().account


def escalation_reply() -> str:
    return _replies().escalation


def frustration_text() -> str:
    return _replies().frustration


def frustration_again_text() -> str:
    return _replies().frustration_again


def incomplete_hints() -> dict[str, str]:
    from backend.products import current_product
    return current_product().incomplete_hints or {"what": ""}


_GREETING_ONLY = (
    r"^\s*((hi+|hello+|hey+|hiya|helo+|hlo+|hllo|hellow|helllo|hai|hy|hie|yo|greetings|namaste|namaskar)"
    r"(\s+(there|team|{names}bot|all))?|(good|gud|gd)\s*(morning|afternoon|evening|day)|gm)\s*[!.?]*\s*$")
AFFIRM_RE = re.compile(r"^\s*(yes|yeah|yep|yup|sure|ya|of course|go ahead)\s*[!.?]*\s*$", re.IGNORECASE)
# the WHOLE message asks what the assistant can do ("What can you help me with?") - answered from the product's
# capabilities text; "What can you tell me about revocation?" is a real question and does not match
CAPABILITY_RE = re.compile(
    r"^\s*(?:(?:so|ok|okay|and|hi|hello|hey)[\s,]+)*(?:"
    r"(?:what|how)\s+(?:else\s+|all\s+)?(?:can|could|do|will|would)\s+you\s+(?:help|do|assist|support)(?:\s+me)?"
    r"(?:\s+(?:with|for))?(?:\s+(?:here|today|now))?"
    r"|what\s+(?:kind|type|sort)s?\s+of\s+(?:things|questions|topics|stuff|help)\s+(?:can|could|do)\s+(?:i|you)\s+"
    r"(?:ask|answer|help\s+with|get)(?:\s+(?:you|here))?(?:\s+(?:about|with))?"
    r"|what\s+(?:things|questions|topics)\s+(?:can|could|do)\s+(?:i|you)\s+(?:ask|answer)(?:\s+(?:you|here))?(?:\s+about)?"
    r"|what\s+can\s+i\s+ask(?:\s+you)?(?:\s+about)?"
    r"|what\s+are\s+you\s+(?:able\s+to\s+do|capable\s+of|for|good\s+at)"
    r"|what\s+(?:is|are)\s+your\s+(?:purpose|role|job|capabilities|features|functions)"
    r"|what\s+do\s+you\s+do|how\s+do\s+you\s+work|how\s+does\s+this\s+(?:chat|bot|chatbot|assistant)\s+work"
    r")\s*[?.!]*\s*$", re.IGNORECASE)
# the user asks for a person ("Can I talk to a human?") - the support contacts, without the complaint apology
HANDOVER_RE = re.compile(
    r"\b(?:talk|speak|chat|connect|transfer|put)\s+(?:me\s+)?(?:to|with|through\s+to)\s+(?:a\s+|an\s+|the\s+|your\s+|"
    r"some\s+)?(?:human|person|real\s+person|live\s+(?:agent|person|chat|support)|agent|representative|rep|someone|"
    r"somebody|executive|staff|support\s+(?:team|agent|person|executive|staff)|customer\s+(?:care|service|support)"
    r"(?:\s+(?:team|agent|executive))?)\b"
    r"|\b(?:want|need|get\s+me|prefer)\s+(?:a\s+|to\s+talk\s+to\s+a\s+)?(?:human|real\s+person|live\s+agent|person)\b"
    r"|\b(?:human|live|real)\s+(?:agent|support|operator)\b", re.IGNORECASE)

QUESTION_WORDS = ["what", "how", "who", "why", "when", "where", "which", "can", "could", "does", "do", "is", "are",
                  "tell", "explain", "show", "give", "list", "describe"]
# Frequent shorthand / misspellings of the words a question starts with. None = genuinely ambiguous.
TYPOS: dict[str, str | None] = {
    "ho": "how", "hw": "how", "hwo": "how", "howw": "how", "hiw": "how",
    "wht": "what", "wat": "what", "wut": "what", "whta": "what", "waht": "what", "wha": "what", "whatt": "what",
    "whn": "when", "wen": "when", "whr": "where", "wher": "where", "were": None, "wy": "why", "y": "why",
    "hu": "who", "whu": "who", "wich": "which", "whch": "which", "cn": "can", "cud": "could", "tel": "tell",
    "tll": "tell", "expln": "explain", "explan": "explain", "m": "me", "wh": None, "w": None,
}
AMBIGUOUS_STARTS = ["What", "Where", "When", "Who", "Why", "Which"]
CLARIFY_ONLY_RE = re.compile(
    r"^\s*(what|when|where|who|why|which|which\s+one|what\s+do\s+you\s+mean|meaning|huh|sorry|pardon|come\s+again|"
    r"i\s+don'?t\s+understand|not\s+clear)\s*\?+\s*$|^\s*(huh|pardon|come again)\s*[!.]*\s*$", re.IGNORECASE)
ELABORATE_RE = re.compile(
    r"^\s*(please\s+)?((can|could|would)\s+you\s+)?(please\s+)?"
    r"(tell\s+me\s+more|more(\s+(details?|info(rmation)?|on\s+(that|this|it)))?|explain(\s+(that|this|it|them|"
    r"further|more|in\s+detail))?|elaborate(\s+(on\s+)?(that|this|it))?|go\s+on|continue|keep\s+going|"
    r"and\s+(then|more)|expand\s+(on\s+)?(that|this|it)|give\s+(me\s+)?(more\s+)?(details|examples?)|"
    r"what\s+else|anything\s+else\s+about\s+(it|that|this)|"
    r"(explain|describe|tell\s+me\s+about|what\s+about|what\s+is|more\s+on)\s+the\s+"
    r"(first|second|third|fourth|fifth|last|next|previous|\d+(st|nd|rd|th))\s*(one|point|step|item|feature|option)?|"
    r"(the\s+)?(first|second|third|fourth|fifth|last)\s+(one|point|step|item|feature|option))"
    r"(\s+please)?\s*[?.!]*\s*$", re.IGNORECASE)
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4,
            "5th": 5, "last": -1}
OUT_OF_SCOPE_RE = re.compile(
    r"\b(tell\s+(me\s+)?a\s+joke|jokes?\b|weather|temperature\s+(today|outside)|cricket|football|ipl|match\s+score|"
    r"recipe|cook(ing)?\b|movie|film|song|lyrics|poem|horoscope|astrology|news\s+today|latest\s+news|"
    r"write\s+(me\s+)?(a\s+)?(code|program|essay|story|poem)|play\s+a\s+game|translate\b|capital\s+of|"
    r"president\s+of|prime\s+minister)\b", re.IGNORECASE)
ACCOUNT_RE = re.compile(
    r"\b(has|have|did|is|was|were|are)\s+(my|our)\s+(payment|transaction|refund|order|subscription|verification|"
    r"certificate|application|receipt|invoice)s?\b(?!\s+(safe|secure|protected|tamper|fake|forged|stolen|hack))|"
    r"\b(status|update)\s+of\s+(my|our)\s+(payment|transaction|refund|order|verification|application)\b|"
    r"\b(my|our)\s+(payment|transaction|refund|order|verification|application)\s+(status|is pending|is not|isn't|"
    r"failed|went through|gone through|deducted|stuck)\b|"
    r"\b(check|show|send|get|download)\s+(me\s+)?(my|our)\s+(receipt|invoice|payment status|verification status|"
    r"transaction history)\b|\bmoney (was |got )?deducted\b", re.IGNORECASE)
_ESCALATION = (
    r"\b(complain\w*|harass\w*|abusive|legal action|legal notice|lawyer|lawsuit|sue (you|{names}us)|consumer (court|forum)|"
    r"(want|need|demand|give me)\s+(a\s+|my\s+)?(refund|money back)|refund\s+(is\s+)?(not|never|still)\b)")
FRUSTRATION_RE = re.compile(
    r"\b(go to hell|shut up|get lost|screw (you|this)|damn|dammit|wtf|wth|f+u+c+k\w*|f\*+\w*|sh[i1]t\w*|bullshit|crap|"
    r"idiot\w*|stupid|dumb|moron\w*|useless|pathetic|rubbish|nonsense|garbage|trash|worthless|hopeless|"
    r"waste of (my )?time|not (at all )?helpful|no help|you (are|r) (bad|terrible|horrible|the worst)|"
    r"(worst|terrible|horrible|awful|bad) (bot|app|service|support|experience|chatbot|assistant)|"
    r"(i hate|hate) (you|this)|so annoying|frustrat\w*|fed up|sick of (this|you))\b|"
    r"\b(this|it|you) (sucks?|is (so )?bad)\b", re.IGNORECASE)
_KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890")
_WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass
class MessageIntent:
    intent: str
    reply: str = ""               # direct reply for intents that do not use retrieval
    suggestion: str = ""          # e.g. "How" for "Ho" - offered to the user, never applied to the query
    uses_history: bool = False    # conversation history was needed to understand / resolve the message
    method: str = "rules"         # rules | llm
    reason: str = ""

    @property
    def needs_rag(self) -> bool:
        return self.intent in (KNOWLEDGE, FOLLOW_UP)

    def to_dict(self) -> dict:
        return {"conversation_intent": self.intent, "intent_method": self.method, "uses_history": self.uses_history,
                "suggestion": self.suggestion, "intent_reason": self.reason}


# ------------------------------------------------------------------------------------------------ helpers
@lru_cache(maxsize=32)
def _compile_names(pattern: str, names: str) -> re.Pattern:
    return re.compile(pattern.replace("{names}", names), re.IGNORECASE)


def greeting_only_re() -> re.Pattern:
    return _compile_names(_GREETING_ONLY, names_alternation())


def escalation_re() -> re.Pattern:
    return _compile_names(_ESCALATION, names_alternation())


def is_small_talk(text: str) -> bool:
    """Greeting / thanks / bye / yes - handled by fixed replies, so no normalization or LLM call is needed."""
    return bool(greeting_only_re().match(text or "") or greeting_re().match(text or "") or AFFIRM_RE.match(text or "")
                or CAPABILITY_RE.match(text or ""))


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def last_assistant_answer(history: list[dict]) -> str:
    """The previous assistant answer that carried content (not a greeting or a clarification)."""
    for h in reversed(history or []):
        if h.get("role") == "assistant" and h.get("answer_type", "generated") not in ("greeting", "closing",
                                                                                     "clarification", "blocked"):
            return str(h.get("content") or "")
    return ""


def answer_items(answer: str, limit: int = 6) -> list[str]:
    """Points of a previous answer: bold headings, else bullet / numbered list items (citation markers removed)."""
    items = [m.strip(" :-") for m in re.findall(r"\*\*(.+?)\*\*", answer)]
    items = [i for i in items if 2 < len(i) < 80 and not i.lower().startswith(("note", "key features", "summary"))]
    if len(items) < 2:
        items = [re.sub(r"\*\*|\[S\d+\]", "", m).strip(" :-")
                 for m in re.findall(r"^\s*(?:[-*•]|\d+[.)])\s+(.+)$", answer, flags=re.MULTILINE)]
    return [re.sub(r"\[S\d+\]", "", i).strip() for i in items if i][:limit]


def ordinal_item(message: str, answer: str) -> str:
    """'explain the second point' -> the second point of the previous answer ('' when not found)."""
    m = re.search(r"\b(first|second|third|fourth|fifth|last|1st|2nd|3rd|4th|5th)\b", message.lower())
    items = answer_items(answer, limit=10)
    if not m or not items:
        return ""
    n = ORDINALS[m.group(1)]
    if n == -1:
        return items[-1]
    return items[n - 1] if n <= len(items) else ""


def _typo_target(word: str) -> tuple[str | None, bool]:
    """(intended question word or None, matched?) for a short misspelt question word."""
    if word in TYPOS:
        return TYPOS[word], True
    if word in QUESTION_WORDS or len(word) < 3 or len(word) > 6:
        return None, False
    close = difflib.get_close_matches(word, QUESTION_WORDS, n=2, cutoff=0.75)
    if len(close) == 1:
        return close[0], True
    return None, bool(close)


def _looks_gibberish(word: str, known: Callable[[str], bool]) -> bool:
    if known(word):
        return False
    letters = re.sub(r"[^a-z]", "", word)
    if not letters:
        return True                                           # digits / symbols only
    if letters != word and any(ch.isdigit() for ch in word):
        return True                                           # xyz123, a1b2c3
    if any(word[i:i + 4] in row for row in _KEYBOARD_ROWS for i in range(len(word) - 3)):
        return True                                           # asdf, qwerty, hjkl runs
    if len(word) >= 4 and not re.search(r"[aeiouy]", word):
        return True                                           # no vowels: "zxcvb", "bcdfg"
    if re.search(r"(.)\1{3,}", word):
        return True                                           # "aaaaa"
    return False


def _last_assistant(history: list[dict]) -> dict | None:
    return next((h for h in reversed(history or []) if h.get("role") == "assistant"), None)


def frustration_reply(history: list[dict]) -> tuple[str, bool]:
    """Calm, short reply to frustration. Second frustrated message in a row -> offer the support team. Otherwise
    offer to retry the user's last real question when there is one."""
    last = _last_assistant(history)
    if last and last.get("answer_type") == "frustration":
        return frustration_again_text(), True
    prev_q = next((h.get("content", "") for h in reversed(history or []) if h.get("role") == "user"
                   and not FRUSTRATION_RE.search(h.get("content", "")) and len(_words(h.get("content", ""))) >= 3), "")
    if prev_q:
        topic = prev_q.strip().rstrip("?.!")[:80]
        return (f"Sorry you're having a frustrating time. Was it my answer about \"{topic}\"? Tell me what went wrong "
                "and I'll try again, or I can connect you with our support team."), True
    return frustration_text(), False


def _clarify_reply(history: list[dict], message: str) -> tuple[str, bool]:
    prev = last_assistant_answer(history)
    if prev:
        items = answer_items(prev, limit=5)
        if "which" in message.lower() and items:
            opts = ", ".join(f'"{i}"' for i in items[:-1]) + f' or "{items[-1]}"' if len(items) > 1 else f'"{items[0]}"'
            return (f"Are you referring to one of the points we discussed earlier - {opts}? "
                    "Please tell me which one and I'll explain it."), True
        return "Could you clarify which part of my previous answer you'd like to know more about?", True
    return "Could you clarify what you'd like to know?", False


# ------------------------------------------------------------------------------------------------ classifier
def classify_message(text: str, history: list[dict] | None = None, known_word: Callable[[str], bool] | None = None,
                     llm=None) -> MessageIntent:
    """Classify one (already validated and safety-screened) user message. Never raises."""
    history = history or []
    t = (text or "").strip()
    words = _words(t)
    known = known_word or (lambda w: w in STOPWORDS or w in QUESTION_WORDS)
    has_history = bool(last_assistant_answer(history))

    # 0. ending the conversation: goodbye + rating request (backend/services/chat_service.py)
    if is_closing(t):
        return MessageIntent(CLOSING, reason="closing")

    # 1. greetings / small talk (incl. typos such as "helo", "gud morning") - no retrieval, no LLM
    if greeting_only_re().match(t) or is_greeting_with_intro(t):
        return MessageIntent(GREETING, reason="greeting")
    social = social_message(t)            # "Hi Ramesh here, how are you doing?" - every part is social
    if social is not None:
        return MessageIntent(GREETING if (social.greeting or social.name) else SMALL_TALK, reason="social message")
    if greeting_re().match(t) or AFFIRM_RE.match(t) or is_acknowledgement(t):
        return MessageIntent(SMALL_TALK, reason="small talk")
    if CAPABILITY_RE.match(t):          # "What can you help me with?" - not a knowledge question
        return MessageIntent(SMALL_TALK, reply=_replies().what_can_you_do, reason="capabilities")
    if HANDOVER_RE.search(t):           # "Can I talk to a human?" - support contacts, no apology
        return MessageIntent(ESCALATION, reply=_replies().human_handover, reason="asks for a person -> support")

    # 1b. frustration, anger, insults or swearing: calm acknowledgement, ask what went wrong (support if repeated)
    real_question = bool(words) and words[0] in QUESTION_WORDS and len(words) >= 4
    if FRUSTRATION_RE.search(t) and len(words) <= 10 and not real_question:
        reply, used = frustration_reply(history)
        return MessageIntent(FRUSTRATION, reply=reply, uses_history=used, reason="frustration")

    # 2. no letters at all ("@@@###", "???", "123")
    if not re.search(r"[^\W\d_]", t):
        return MessageIntent(GIBBERISH, reply=rephrase_text(), reason="no words")
    if not words:                       # written only in another script (e.g. Devanagari): a question to answer
        return MessageIntent(KNOWLEDGE, reason="non-Latin script")

    # 2b. this user's own account (no lookup tools) and complaints / disputes (human support) - fixed replies
    if escalation_re().search(t):
        return MessageIntent(ESCALATION, reply=escalation_reply(), reason="complaint / dispute -> support")
    if ACCOUNT_RE.search(t):
        return MessageIntent(ACCOUNT, reply=account_reply(), reason="personal account data")

    # 3. requests to continue / elaborate - resolved from the conversation, or clarified when there is none
    if ELABORATE_RE.match(t):
        if has_history:
            return MessageIntent(FOLLOW_UP, uses_history=True, reason="elaboration request")
        return MessageIntent(CLARIFICATION, reason="elaboration without a previous topic",
                             reply="Sure - which topic would you like me to explain?")

    # 3b. "why?" after a reply: explain a decline; after an answer, answer "why" about that topic from the sources
    if WHY_RE.match(t) and last_assistant_turn(history):
        reason = why_reply(t, history)
        if reason:
            return MessageIntent(CLARIFICATION, reply=reason, uses_history=True, reason="why after a decline")
        if has_history:
            return MessageIntent(FOLLOW_UP, uses_history=True, reason="why about the previous answer")

    # 4. a bare interrogative: "What?", "Which one?", "When?"
    if CLARIFY_ONLY_RE.match(t):
        reply, used = _clarify_reply(history, t)
        return MessageIntent(CLARIFICATION, reply=reply, uses_history=used, reason="bare interrogative")

    # 4a. an opinion / comparison / worry question ("any alternative", "is it worth it?", "any negatives?") is a
    #     question about the product even with no earlier topic ("it" = the product): it goes to the answer path,
    #     which replies to its point - never "could you clarify?". With history, short ones are follow-ups (step 9).
    if opinion_kind(t) and not (has_history and is_elliptical_follow_up(t)):
        return MessageIntent(KNOWLEDGE, reason=f"opinion question ({opinion_kind(t)})")

    # 4b. "How do I configure it?" as the first message: nothing for "it" to refer to -> ask which feature
    if is_vague_pronoun_question(t, history):
        return MessageIntent(CLARIFICATION, reply=VAGUE_PRONOUN_REPLY, reason="pronoun without a topic")

    # 4c. "how many are there?" / "which one uses API integration?" right after an answer: about that answer (before
    #     the incomplete-input rules below, which would ask to retype a question made only of function words)
    if has_history and is_subjectless_follow_up(t):
        return MessageIntent(FOLLOW_UP, uses_history=True, reason="question without a subject -> previous topic")

    # 5. a lone (misspelt) question word: "Ho", "Wht", "Hw", "Wh" - the intent is genuinely unclear, so ask for the
    #    question. The user's spelling is never mentioned or corrected in replies: multi-word messages with typos
    #    are normalized and answered (backend/routing/normalize.py).
    if 1 <= len(words) <= 2 and not t.endswith("?") or len(words) == 1:
        first, matched = _typo_target(words[0]) if words else (None, False)
        rest_ok = all(w in STOPWORDS or w in TYPOS for w in words[1:])
        if matched and rest_ok and (first is None or first in QUESTION_WORDS):
            if first is None:
                opts = ", ".join(f'"{w}"' for w in AMBIGUOUS_STARTS[:-1]) + f' or "{AMBIGUOUS_STARTS[-1]}"'
                return MessageIntent(TYPO_OR_INCOMPLETE, reason=f"lone word: {words[0]}", reply=INCOMPLETE_REPLY)
            return MessageIntent(TYPO_OR_INCOMPLETE, suggestion=first.capitalize(), reason=f"lone word: {words[0]}",
                                 reply=INCOMPLETE_REPLY)

    # 6. only function words / truncated words: "What is", "How to", "Tell me", "Can you", "How t"
    if words and len(words) <= 5 and all(w in STOPWORDS or w in QUESTION_WORDS or w in TYPOS
                                                  or len(w) == 1 for w in words):
        return MessageIntent(TYPO_OR_INCOMPLETE, reason="incomplete question", reply=INCOMPLETE_REPLY)

    # 7. random characters: "xyz123", "asdfghjkl"
    if len(words) <= 3 and all(_looks_gibberish(w, known) for w in words):
        return MessageIntent(GIBBERISH, reply=rephrase_text(), reason="gibberish")

    # 8. clearly unrelated requests (the router's own out-of-scope checks still apply to everything else)
    if OUT_OF_SCOPE_RE.search(t):
        return MessageIntent(OUT_OF_SCOPE, reason="unrelated request")

    # 9. short message referring back to the conversation: "What about its features?", "And them?"
    if has_history and len(words) <= 8 and refers_back(t):
        return MessageIntent(FOLLOW_UP, uses_history=True, reason="reference to the previous turn")
    # ... or one with no subject of its own: "any alternative?", "any negatives", "why?" -> about the previous topic
    if has_history and is_elliptical_follow_up(t):
        return MessageIntent(FOLLOW_UP, uses_history=True, reason="short message about the previous topic")

    # 10. short message with words the rules can't place -> ask the LLM (if any); otherwise treat as a question
    # (a question word followed by a subject - "What is <Product>?" - is already a well-formed question)
    unknown = [w for w in words if not known(w)]
    question_shaped = words[0] in QUESTION_WORDS and len(words) >= 2
    if llm is not None and len(words) <= 3 and unknown and not question_shaped:
        judged = _llm_classify(llm, t, history)
        if judged is not None:
            return judged
    return MessageIntent(KNOWLEDGE, reason=DEFAULT_KNOWLEDGE_REASON)


# ------------------------------------------------------------------------------------------------ message type (LLM)
DEFAULT_KNOWLEDGE_REASON = "knowledge question"   # the rules found nothing conversational: handled as a question
# rule decisions the clean-up call's message type may refine: the default, and the two word-based follow-up guesses
# ("that's exactly what I needed" mentions "that", but it is a reaction, not a question about the previous answer)
REFINABLE_REASONS = (DEFAULT_KNOWLEDGE_REASON, "reference to the previous turn", "short message about the previous topic")
_ASKING_WORDS = {"what", "how", "who", "whom", "whose", "why", "when", "where", "which", "can", "could", "would",
                 "should", "does", "do", "did", "will", "shall", "may", "tell", "explain", "show", "list", "describe",
                 "give"}
# words of a message addressed to someone ("that is great", "you are not helping", "I think it will fail") - a bare
# keyword search ("revoke certificate") has none and never costs a classification call
_CONVERSATIONAL_WORDS = {"i", "i'm", "im", "me", "my", "we", "our", "you", "your", "you're", "that", "that's", "this",
                         "it", "it's", "its", "so", "very", "not", "no", "hmm", "ok", "okay", "wow", "oh", "yes",
                         "really", "think", "feel", "guess", "assume"}
# a question word opening a clause ("..., but how do I ...", "... and what about ...") - not "exactly what I needed"
_CLAUSE_QUESTION_RE = re.compile(r"([,;.!]|\b(but|and|so|also|then|now)\b)\s*(" + "|".join(sorted(_ASKING_WORDS)) +
                                 r")\b", re.IGNORECASE)
_NEGATIVE_RE = re.compile(r"\b(not|no|never|wrong|incorrect|useless|bad|poor|worst|waste|stupid|nonsense|"
                          r"doesn'?t|isn'?t|didn'?t|can'?t|won'?t|unhelpful|confusing|rubbish)\b", re.IGNORECASE)


def needs_message_type(text: str) -> bool:
    """A short message without a question ("that is great", "you are not helping", "I think it will have many
    problems") that the rules would treat as a knowledge question: the clean-up call is asked what kind of message
    it is. Real questions (a question word, a "?") and bare keyword searches never need it - no extra call."""
    t = (text or "").strip()
    words = _words(t)
    if not words or len(words) > 10 or "?" in t or words[0] in ("is", "are") or words[0] in _ASKING_WORDS:
        return False
    if _CLAUSE_QUESTION_RE.search(t):          # "that is great, but how do I revoke" - a question after all
        return False
    return any(w in _CONVERSATIONAL_WORDS for w in words)


def apply_message_type(message: MessageIntent, message_type: str, text: str,
                       history: list[dict] | None = None) -> MessageIntent:
    """Use the clean-up call's message type when the rules fell through to "knowledge question" or only guessed a
    follow-up from its words (REFINABLE_REASONS). The reply is always a fixed text, so the label can change the route
    but never the facts. Safety, greeting, account and the other rule-based intents are never overridden."""
    if message.intent not in (KNOWLEDGE, FOLLOW_UP) or message.reason not in REFINABLE_REASONS or not message_type:
        return message
    history = history or []
    has_history = bool(last_assistant_answer(history))
    if message_type == "reaction":
        reply = _replies().acknowledged if has_history else _replies().chit_chat
        return MessageIntent(SMALL_TALK, reply=reply, method="llm", reason="llm: reaction to the previous answer")
    if message_type == "small_talk":
        return MessageIntent(SMALL_TALK, reply=_replies().chit_chat, method="llm", reason="llm: small talk")
    if message_type == "complaint" and _NEGATIVE_RE.search(text or ""):
        reply, used = frustration_reply(history)
        return MessageIntent(FRUSTRATION, reply=reply, uses_history=used, method="llm",
                             reason="llm: complaint about the assistant")
    if message_type == "follow_up" and has_history:
        return MessageIntent(FOLLOW_UP, uses_history=True, method="llm", reason="llm: follow-up to the previous answer")
    if message_type == "opinion" and message.intent == KNOWLEDGE:
        return MessageIntent(KNOWLEDGE, method="llm", reason="llm: opinion question")
    return message


def _llm_classify(llm, text: str, history: list[dict]) -> MessageIntent | None:
    """LLM fallback for ambiguous short messages. Only the label (and a one-word suggestion) is used - the reply
    shown to the user is always one of this module's fixed templates, so the LLM cannot invent information."""
    from backend.generation.prompt_builder import format_history, load_prompt

    try:
        data, _ = llm.complete_json("You classify chatbot messages. Output JSON only.",
                                    load_prompt("intent_prompt.txt").format(history=format_history(history, 2),
                                                                            message=text), max_tokens=300)
    except Exception as exc:   # fail open: the message is handled as a normal question
        logger.warning("LLM intent classification failed: %s", exc)
        return None
    intent = str(data.get("intent", "")).strip().upper()
    if intent not in INTENTS or intent in (FRUSTRATION, ACCOUNT, ESCALATION):
        return None      # these three are decided by the rules only (an LLM guess must never label a greeting angry)
    suggestion = str(data.get("suggestion") or "").strip()
    suggestion = suggestion if re.fullmatch(r"[A-Za-z][A-Za-z ]{0,30}", suggestion) else ""
    result = MessageIntent(intent, suggestion=suggestion, method="llm", reason="llm classification",
                           uses_history=intent == FOLLOW_UP)
    if intent == TYPO_OR_INCOMPLETE:
        if len(_words(text)) >= 2:          # a misspelt question is still a question: answer it, never ask to retype
            result.intent, result.reason = KNOWLEDGE, "llm: misspelt question treated as a question"
        else:
            result.reply = INCOMPLETE_REPLY
    elif intent == CLARIFICATION:
        result.reply, result.uses_history = _clarify_reply(history, text)
    elif intent == GIBBERISH:
        result.reply = rephrase_text()
    elif intent == FOLLOW_UP and not last_assistant_answer(history):
        result.intent, result.uses_history = KNOWLEDGE, False
    return result
