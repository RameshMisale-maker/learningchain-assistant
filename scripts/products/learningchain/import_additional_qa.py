"""Import the additional LearningChain Q&A sheet (Questions, Answers) as approved answers of the products KB.

    python scripts/products/learningchain/import_additional_qa.py datasets/source/LearningChain_Additional_QA.csv
    python -m ingestion.cli sync --kb products                     # index the result

What it does
* The source file is kept unchanged; this script writes datasets/learningchain_additional_qa.csv (golden format,
  ids AQ-001..) which knowledge_bases.yaml lists as a products golden file.
* Cleaning (each case reviewed by hand, see the tables below):
  - DROP: rows whose answer belongs to a different question (a pasted-in-the-wrong-cell row);
  - exact repeats (same normalised question) are kept once;
  - FIXES: spelling / grammar corrections only - no fact is added, removed or changed;
  - each row gets a category, keywords and extra phrasings (META) so paraphrased questions also match.
* Safety checks, the same rule as import_faq_master.py: a question may not repeat a question already served by
  another golden file, and an alternate phrasing that equals another entry's question is dropped (the question wins).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "datasets" / "learningchain_additional_qa.csv"
GOLDEN_COLUMNS = ["Question ID", "Category", "Question", "Approved Answer", "Keywords", "Alternate Questions",
                  "Access Roles", "Status", "Source URL"]
INACTIVE = {"retired", "inactive", "draft", "rejected", "archived"}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()


# Rows dropped: normalised question -> (start of the wrong answer, reason). Only the matching row is dropped, so the
# correct row with the same question is kept.
DROP = {
    "what does the rate contracts report show": (
        "It is recommended to use the official program name",
        "answer belongs to 'What should I enter in Certificate Name?'; the correct Rate Contracts answer is kept"),
}

# Spelling / grammar only: normalised question -> [(old text, new text)].
FIXES = {
    "what does the dashboard show": [("verififcation", "verification"), ("Recent  Certifications verifications",
                                                                         "Recent Certificate Verifications")],
    "how to reset the password": [(
        'Click on the "Forgot Password" then Enter your Register Email->Click on the link to which email '
        "received-enter and confirm the password-> click on update the password",
        'Click "Forgot Password" -> enter your registered email -> open the link sent to that email -> enter and '
        'confirm the new password -> click "Update Password".')],
    "will the pdf appear on every certificate": [(
        "Yes,  Backpage will be appear on every page",
        "Yes. The back page PDF is attached to every certificate issued under that program.")],
    "what does the fraud verification report show": [("records that are  fraud .", "records that are flagged as fraud.")],
    "what details are required to register": [("mobile,  UserName", "mobile, UserName")],
    "name the dashboard report cards": [("Visual Verification Report ,", "Visual Verification Report,")],
}

# normalised question -> (category, keywords, extra phrasings)
META = {
    "what are the steps to sign in": ("Login & Account", "sign in, login, username, password, captcha",
                                      ["Sign in steps", "How to sign in?", "Steps to login", "How do I log in to LearningChain?",
                                       "How do I log into my account?"]),
    "what do you see after logging in": ("Login & Account", "landing page, after login, modules",
                                         ["What appears after login?", "What is the landing page?"]),
    "where is forgot password located": ("Login & Account", "forgot password, location, login page",
                                         ["Where is the forgot password link?", "Where do I find Forgot Password?"]),
    # no "steps ..." / "update password" phrasing: the embedder treats reset ~ change, and changing a known password
    # (Settings > Change Password, help centre) is a different flow that must not get this answer
    "how to reset the password": ("Login & Account", "reset password, forgot password, email link",
                                  ["I forgot my password", "How can I reset a forgotten password?"]),
    "what must a password contain": ("Login & Account", "password, uppercase, lowercase, special character, number",
                                     ["Password requirements", "What is the password policy?"]),
    "list the certificates modules": ("Navigation & Modules", "certificates module, approvals, certificate types, "
                                      "certificate names, mail templates, student review, digilocker mapping",
                                      ["What is in the Certificates module?", "Certificates menu options"]),
    "list the reports modules": ("Navigation & Modules", "reports module, rate contracts, credits, certificates, "
                                 "verifications, fraud verifications, payment receipts",
                                 ["What is in the Reports module?", "Which reports are available in the Reports menu?",
                                  "What options does the Reports menu have?", "List of reports in LearningChain"]),
    "what does the dashboard show": ("Dashboard", "dashboard, kpis, certificate activity, rate contract, reports",
                                     ["What is on the dashboard?", "Dashboard overview"]),
    "what is the public verification link for": ("Dashboard", "public verification link, verifier, embed, website",
                                                 ["Why use the public verification link?",
                                                  "How do verifiers use the public verification link?"]),
    "what does the rate contract section show in dashboard": (
        "Dashboard", "rate contract, validity, term progress, remaining days, payment mode, renewal",
        ["Rate contract card on the dashboard", "What does the dashboard rate contract card show?"]),
    "what period does the certificate activity chart cover": (
        "Dashboard", "certificate activity, select date, 7 days, 30 days, 90 days, financial year",
        ["What is certificate activity?", "Certificate activity date options", "What date ranges can I select?",
         "What time periods can the certificate activity chart show?", "Certificate activity graph periods"]),
    "name the dashboard report cards": ("Dashboard", "report cards, generations, verification, visual verification, "
                                        "student wallet", ["Which report cards are on the dashboard?"]),
    "how can you filter the recent certification list in dashboard": (
        "Dashboard", "recent certifications, filter, certificate type", ["Filter recent certifications"]),
    "what happens when you select a report card": ("Dashboard", "report card, full report, filter, export",
                                                   ["What happens when I click a report card?"]),
    "what are the two approval modes": ("Approvals & Student Review", "approval modes, bulk approval, single approval",
                                        ["Types of approval", "Approval options",
                                         "How many ways are there to approve certificates?",
                                         "What are the ways to approve records?"]),
    "steps for bulk approval": ("Approvals & Student Review", "bulk approval, batch, generate",
                                ["Bulk approval steps"]),
    "steps for single approval": ("Approvals & Student Review", "single approval, certificate type, approve",
                                  ["Single approval steps"]),
    "can you select multiple records for generation": ("Approvals & Student Review", "multiple records, generation, "
                                                       "select", ["Can I approve several records at once?"]),
    "how do you register a new user": ("User Registration", "register user, registration, role",
                                       ["How do I add a new user?", "How to create a user?"]),
    "what details are required to register": ("User Registration", "registration details, first name, last name, "
                                              "email, mobile, username, password",
                                              ["Which fields are needed to register a user?"]),
    "who can create new users": ("User Registration", "create users, admin, institution",
                                 ["Who can register users?", "Can a user create other users?",
                                  "Can only the admin add users?", "Who is allowed to add new users?"]),
    "what is the registration password rule": ("User Registration", "registration password, 4-10 characters, "
                                               "uppercase, lowercase, special character, number",
                                               ["Password rule for new users", "How long must a new user's password be?"]),
    "what options are in the profile menu": ("Profile & Help", "profile menu, my profile, change password, logout",
                                             ["Profile menu options"]),
    "how do you open the help center": ("Profile & Help", "help center, help, toolbar",
                                        ["Where is the Help Center?", "How do I open help?"]),
    "how many appearance settings are there": ("Appearance Settings", "appearance settings, theme, sidebar, layout",
                                               ["What appearance settings are available?", "Theme settings"]),
    "what are the theme option choices": ("Appearance Settings", "theme option, light, dark",
                                          ["Is there a dark mode?", "Light or dark theme",
                                           "Does LearningChain support dark mode?", "Can I use a dark theme?"]),
    "can you switch light dark any time": ("Appearance Settings", "switch theme, light, dark",
                                           ["Can I change the theme any time?"]),
    "what do sidebar colors change": ("Appearance Settings", "sidebar colors, navigation menu",
                                      ["What is Sidebar Colors?"]),
    "what does theme direction do": ("Appearance Settings", "theme direction, ltr, rtl, sidebar side",
                                     ["What is LTR and RTL?", "How do I move the sidebar to the right?"]),
    "what are the sidebar type options we have": ("Appearance Settings", "sidebar type, full, mini, icons",
                                                  ["Sidebar type options", "What is a mini sidebar?"]),
    "what are the layout type options": ("Appearance Settings", "layout type, vertical, horizontal, menu",
                                         ["Layout options", "Can I show the modules in a top menu?"]),
    "what does the certificate types page show": ("Certificate Type Setup", "certificate types page, created date, "
                                                  "usage count, transactions", ["What is on the Certificate Types page?"]),
    "what are mail templates used for in learningchain": ("Emails & Notifications", "mail templates, emails, events",
                                                          ["What are mail templates?", "Purpose of mail templates"]),
    "how do i create a mail template in learningchain": ("Emails & Notifications", "create mail template, event, "
                                                         "activate, recipients",
                                                         ["How do I activate a mail template?",
                                                          "Steps to create a mail template",
                                                          "How do I set up an email template?",
                                                          "How to create and activate an email template?"]),
    "what is certificate name details": ("Certificate Name Setup", "certificate name details, program name, year",
                                         ["What is the Certificate Name Details section?"]),
    "what should i enter in certificate name": ("Certificate Name Setup", "certificate name, program name, official",
                                                ["What goes in the Certificate Name field?"]),
    "what is the back page pdf": ("Certificate Name Setup", "back page, pdf, template",
                                  ["What is a back page?", "What is the certificate back page?"]),
    "why do i need to upload a back page pdf": ("Certificate Name Setup", "back page, upload, pdf",
                                                ["Why upload a back page?"]),
    "what is the maximum file size for the back page pdf": ("Certificate Name Setup", "back page, file size, 5 mb",
                                                            ["Back page size limit",
                                                             "What is the size limit for the back page PDF?",
                                                             "How large can the back page PDF be?"]),
    "can i upload a word document as the back page": ("Certificate Name Setup", "back page, word, docx, pdf only",
                                                      ["Which file type is allowed for the back page?",
                                                       "Can I upload the back page as a Word or DOCX file?",
                                                       "Is only PDF allowed for the back page?"]),
    "will the pdf appear on every certificate": ("Certificate Name Setup", "back page, every certificate",
                                                 ["Is the back page added to every certificate?"]),
    "what does the rate contracts report show": ("Reports & Analytics", "rate contracts report, contract value, "
                                                 "amount paid, balance, contract period, status",
                                                 ["Rate contracts report"]),
    "what does the certificate generation report show": ("Reports & Analytics", "generation report, total generated, "
                                                         "delivered, qr scans, revoked, export",
                                                         ["Certificate generation report", "Generations report",
                                                          "What information is in the certificate generation report?",
                                                          "What does the generations report contain?"]),
    "what does the certificate verification report show": ("Reports & Analytics", "verification report, total "
                                                           "verifications, most-verified program, growth, export",
                                                           ["Certificate verification report"]),
    "what does the fraud verification report show": ("Reports & Analytics", "fraud verification report, prn, "
                                                     "verifier, export", ["Fraud verification report"]),
    "what does the payment receipts report show": ("Reports & Analytics", "payment receipts report, transactions, "
                                                   "success rate, failed payments, payment id",
                                                   ["Payment receipts report"]),
}


def served_questions() -> dict[str, str]:
    """Normalised question -> id, for every row served by the OTHER products golden files."""
    cfg = yaml.safe_load((ROOT / "config" / "knowledge_bases.yaml").read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for rel in cfg["knowledge_bases"]["products"]["golden_files"]:
        path = ROOT / rel
        if path.resolve() == OUT.resolve() or not path.exists():
            continue
        d = pd.read_csv(path, encoding="utf-8-sig")
        for _, r in d[~d["Status"].astype(str).str.lower().isin(INACTIVE)].iterrows():
            out[norm(r["Question"])] = str(r["Question ID"])
    return out


def main(source: str) -> int:
    raw = pd.read_csv(source, encoding="utf-8-sig")
    q_col = next(c for c in raw.columns if c.strip().lower().startswith("question"))
    a_col = next(c for c in raw.columns if c.strip().lower().startswith("answer"))
    others = served_questions()
    rows, seen, notes = [], set(), []
    for i, r in raw.iterrows():
        question, answer = str(r[q_col]).strip(), str(r[a_col]).strip()
        key = norm(question)
        if not key or answer.lower() in ("", "nan"):
            notes.append(f"source row {i + 2}: empty question or answer - skipped")
            continue
        if key in DROP and answer.startswith(DROP[key][0]):
            notes.append(f"source row {i + 2}: dropped ({DROP[key][1]})")
            continue
        if key in seen:
            notes.append(f"source row {i + 2}: exact repeat of '{question}' - kept once")
            continue
        if key in others:
            raise SystemExit(f"'{question}' is already answered by {others[key]} - merge it there instead")
        if key not in META:
            raise SystemExit(f"No category/keywords for new question '{question}' - add it to META")
        for old, new in FIXES.get(key, []):
            if old not in answer:
                raise SystemExit(f"Fix for '{question}' no longer applies (text changed): {old!r}")
            answer = answer.replace(old, new)
        if not question.endswith("?"):
            question += "?"
        seen.add(key)
        category, keywords, alts = META[key]
        rows.append({"Question ID": f"AQ-{len(rows) + 1:03d}", "Category": category, "Question": question,
                     "Approved Answer": answer, "Keywords": keywords, "alts": alts, "Access Roles": "",
                     "Status": "active", "Source URL": ""})
    taken = set(others) | seen               # an alternate may never be another entry's question
    for row in rows:
        own, kept = norm(row["Question"]), []
        for a in row.pop("alts"):
            if norm(a) != own and norm(a) not in taken and norm(a) not in {norm(k) for k in kept}:
                kept.append(a)
            else:
                notes.append(f"{row['Question ID']}: alternate '{a}' dropped (another entry's question)")
        row["Alternate Questions"] = " | ".join(kept)
    pd.DataFrame(rows, columns=GOLDEN_COLUMNS).to_csv(OUT, index=False, encoding="utf-8")
    print(f"{len(raw)} source rows -> {len(rows)} approved answers -> {OUT.relative_to(ROOT)}")
    for line in notes:
        print("  -", line)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
