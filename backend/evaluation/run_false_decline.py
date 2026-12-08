"""False-decline evaluation: does the bot answer what it should, and still decline what it should?

Cases (datasets/evaluation_dataset/false_decline_dataset.csv), one row each:
    general_concept  "What is a smart contract?"            -> answered (from the documents or a labelled general one)
    reworded         "<Company> is what?", typos, two-part  -> answered
    follow_up        "A || how many are named?"             -> every turn answered, with the conversation history
    out_of_domain    "What is the capital of France?"       -> declined
`turns` holds the messages separated by " || ", `expect` one answer|decline per turn.

Metrics: false-decline rate (should answer, declined - target < 5%) and false-answer rate (should decline,
answered - target 0%), overall and per kind. A run where more than 10% of the turns used the no-LLM fallback (LLM
rate limit) is marked INVALID: the fallback is deliberately strict, so it would measure the rate limit, not the bot.

    python -m backend.evaluation.run_false_decline [--label NAME]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path

from backend.evaluation.metrics import REFUSAL_TYPES
from config.settings import BASE_DIR as ROOT

DATASET = ROOT / "datasets" / "evaluation_dataset" / "false_decline_dataset.csv"
REPORTS = ROOT / "reports"
FALSE_DECLINE_TARGET = 0.05
FALLBACK_MAX_SHARE = 0.10
DECLINED_TYPES = set(REFUSAL_TYPES) | {"service_unavailable"}


def load_cases(path: Path = DATASET) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    for c in cases:
        c["turn_list"] = [t.strip() for t in c["turns"].split("||") if t.strip()]
        c["expect_list"] = [e.strip() for e in c["expect"].split("|")]
        if len(c["turn_list"]) != len(c["expect_list"]):
            raise ValueError(f"{c['case_id']}: {len(c['turn_list'])} turns but {len(c['expect_list'])} expectations")
    return cases


def run_case(service, case: dict, user) -> list[dict]:
    """Play the turns of one case in order, each with the conversation so far."""
    from backend.products.context import use_product

    history: list[dict] = []
    rows = []
    with use_product(case["product"]):
        for i, (question, expect) in enumerate(zip(case["turn_list"], case["expect_list"]), start=1):
            resp = service.answer(question, user, persist=False, history=history)
            declined = resp.answer_type in DECLINED_TYPES
            fallback = any(w.startswith(("LLM unavailable", "llm_unavailable")) for w in resp.warnings or [])
            rows.append({"case_id": case["case_id"], "product": case["product"], "kind": case["kind"], "turn": i,
                         "question": question, "expect": expect, "answer_type": resp.answer_type,
                         "declined": declined, "correct": declined == (expect == "decline"),
                         "llm_fallback": fallback, "answer": resp.answer[:300].replace("\n", " ")})
            history += [{"role": "user", "content": question},
                        {"role": "assistant", "content": resp.answer, "answer_type": resp.answer_type}]
    return rows


def summarize(rows: list[dict]) -> dict:
    def block(rs: list[dict]) -> dict:
        should_answer = [r for r in rs if r["expect"] == "answer"]
        should_decline = [r for r in rs if r["expect"] == "decline"]
        return {"turns": len(rs),
                "false_decline_rate": (sum(r["declined"] for r in should_answer) / len(should_answer))
                if should_answer else None,
                "false_answer_rate": (sum(not r["declined"] for r in should_decline) / len(should_decline))
                if should_decline else None,
                "general_answers": sum(r["answer_type"] == "general" for r in rs)}

    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    fallback_share = sum(r["llm_fallback"] for r in rows) / len(rows) if rows else 0.0
    return {"overall": block(rows), "by_kind": {k: block(v) for k, v in sorted(by_kind.items())},
            "llm_fallback_share": fallback_share, "valid": fallback_share <= FALLBACK_MAX_SHARE}


def write_report(rows: list[dict], summary: dict, label: str) -> Path:
    REPORTS.mkdir(exist_ok=True)
    with open(REPORTS / f"false_decline_{label}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (REPORTS / f"false_decline_{label}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def pct(v):
        return "-" if v is None else f"{v:.1%}"
    o = summary["overall"]
    lines = [f"# False-decline evaluation ({label})", "",
             ("**INVALID RUN** - " if not summary["valid"] else "") +
             f"no-LLM fallback used on {summary['llm_fallback_share']:.0%} of turns (max {FALLBACK_MAX_SHARE:.0%}).", "",
             f"- False-decline rate: **{pct(o['false_decline_rate'])}** (target < {FALSE_DECLINE_TARGET:.0%})",
             f"- False-answer rate: **{pct(o['false_answer_rate'])}** (target 0%)",
             f"- Labelled general answers: {o['general_answers']}", "",
             "| Kind | Turns | False declines | False answers | General answers |", "|---|---|---|---|---|"]
    for kind, b in summary["by_kind"].items():
        lines.append(f"| {kind} | {b['turns']} | {pct(b['false_decline_rate'])} | {pct(b['false_answer_rate'])} | "
                     f"{b['general_answers']} |")
    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        lines += ["", "## Wrong decisions", "", "| Case | Turn | Question | Expected | Got | Answer |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {r['case_id']} | {r['turn']} | {r['question']} | {r['expect']} | {r['answer_type']} | "
                  f"{r['answer'][:120].replace('|', '/')} |" for r in wrong]
    path = REPORTS / f"false_decline_{label}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--label", default="latest")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    from backend.security.auth import AuthenticatedUser
    from backend.services.chat_service import ChatService

    service = ChatService()
    user = AuthenticatedUser("eval_false_decline", {"public"})
    rows = [row for case in load_cases() for row in run_case(service, case, user)]
    summary = summarize(rows)
    path = write_report(rows, summary, args.label)
    o = summary["overall"]
    print(f"false-decline {o['false_decline_rate']:.1%} | false-answer {o['false_answer_rate']:.1%} | "
          f"fallback {summary['llm_fallback_share']:.0%} ({'valid' if summary['valid'] else 'INVALID'}) -> {path}")


if __name__ == "__main__":
    main()
