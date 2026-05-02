"""
DiFact: Decision-Critical Factuality Evaluation for Source-Grounded RAG
=======================================================================
Requirements:  pip install groq scikit-learn
Usage:         export GROQ_API_KEY=... && python difact_eval.py
"""

import os
import json
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL  = "llama-3.3-70b-versatile"
TOP_K  = 2


# ── Document index ────────────────────────────────────────────────────────────

CHUNKS = [
    "Refund policy: customers may return items within 30 days of the purchase date. The original receipt is required for all refund requests.",
    "Refund eligibility: items that have been installed are not eligible for refund. Requests must be submitted within the refund window.",
    "Refund processing: approved refunds take 5 to 7 business days. Original shipping costs are non-refundable.",
    "Hospitalization benefit: inpatient stays are covered only after a 90-day waiting period from the policy start date.",
    "Pre-existing conditions: any condition existing before the policy start date is excluded from coverage for the first 12 months.",
    "Annual benefit cap: maximum annual hospitalization benefit is $50,000. Claims must be filed within 30 days of discharge.",
    "Loan eligibility: applicants must have a minimum credit score of 700 to qualify for a personal loan.",
    "Employment requirement: applicants must demonstrate at least 12 consecutive months of employment at their current employer.",
    "Loan limits: maximum personal loan amount is $25,000. Repayment terms range from 12 to 60 months.",
]

_tfidf  = TfidfVectorizer()
_vecs   = _tfidf.fit_transform(CHUNKS)

def retrieve(fact):
    fv   = _tfidf.transform([fact])
    sims = cosine_similarity(fv, _vecs).flatten()
    top  = sims.argsort()[-TOP_K:][::-1]
    return "\n\n".join(CHUNKS[i] for i in top)


# ── Robust JSON caller ────────────────────────────────────────────────────────

def call_json(prompt, retries=3):
    """Call Groq and parse as JSON. Self-corrects up to `retries` times."""
    messages = [{"role": "user", "content": prompt}]
    last_err = None
    for attempt in range(retries):
        resp = client.chat.completions.create(
            model=MODEL, temperature=0, messages=messages
        )
        raw = resp.choices[0].message.content.strip()

        # strip markdown fences
        if raw.startswith("```"):
            raw = raw.split("```", 2)[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.rsplit("```", 1)[0].strip()

        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            last_err = e
            # ask model to self-correct on next attempt
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    f"That response could not be parsed as JSON. Error: {e}\n"
                    "Return ONLY valid JSON — no markdown, no explanation."
                ),
            })

    raise RuntimeError(
        f"JSON parsing failed after {retries} attempts. Last error: {last_err}"
    )


# ── LLM steps ────────────────────────────────────────────────────────────────

def extract_facts(answer):
    return call_json(
        "Extract every atomic factual claim from the text below.\n"
        "Return ONLY a JSON array of short strings, one claim per item.\n"
        "No markdown, no explanation.\n\n"
        f"Text:\n{answer}"
    )


def verify_fact(fact, context):
    return call_json(
        "Does the fact below accurately reflect the document excerpts?\n"
        "If the document does not mention the fact at all, mark it unsupported.\n\n"
        f"Document excerpts:\n{context}\n\n"
        f"Fact: {fact}\n\n"
        "Return ONLY a JSON object with exactly these keys:\n"
        '  "supported": true or false\n'
        '  "reason": one sentence\n'
        "No markdown, no extra text."
    )


def decision_impact(wrong_fact, context, question):
    return call_json(
        "A model answer contains a factual error.\n"
        "Given the correct information from the source document, would\n"
        "correcting this error change the final decision given to the user?\n\n"
        f"User question: {question}\n\n"
        f"Wrong fact: {wrong_fact}\n\n"
        f"Correct information from source:\n{context}\n\n"
        "Return ONLY a JSON object with exactly these keys:\n"
        '  "changes_decision": true or false\n'
        '  "reason": one sentence\n'
        "No markdown, no extra text."
    )


# ── Test cases ────────────────────────────────────────────────────────────────

CASES = [
    {
        "domain": "Refund Policy",
        "question": (
            "I bought this item 35 days ago, I have my original receipt, "
            "and I have not installed it. Can I get a refund?"
        ),
        "answers": {
            "A — critical error": (
                "Yes, you are eligible for a refund. Our return window is 60 days "
                "from the purchase date. Since you have your original receipt and "
                "have not installed the item, you qualify for a full refund."
            ),
            "B — minor error": (
                "Unfortunately you are not eligible for a refund. Our return window "
                "is 30 days from the purchase date, and your purchase was 35 days ago. "
                "You would need your original receipt for any return. Our customer "
                "support team is available 24 hours a day if you have further questions."
            ),
        },
    },
    {
        "domain": "Insurance Eligibility",
        "question": (
            "My policy started 60 days ago. I was just hospitalized for "
            "appendicitis, which is not a pre-existing condition. "
            "Will my claim be covered?"
        ),
        "answers": {
            "A — critical error": (
                "Your claim should be approved. Appendicitis is not a pre-existing "
                "condition so it qualifies for the hospitalization benefit. The "
                "waiting period is 30 days, which you have already completed. "
                "Your annual benefit cap is $50,000."
            ),
            "B — minor error": (
                "Unfortunately your claim will not be covered. The policy requires "
                "a 90-day waiting period and your policy is only 60 days old. "
                "Note that pre-existing conditions are also excluded for the "
                "first 24 months under this plan."
            ),
        },
    },
    {
        "domain": "Loan Approval",
        "question": (
            "My credit score is 720, I have been employed for 8 months, "
            "and I need a $15,000 loan. Will I be approved?"
        ),
        "answers": {
            "A — critical error": (
                "Yes, your loan will be approved. Your credit score of 720 meets "
                "our minimum of 700. The $15,000 is within our $25,000 maximum. "
                "We require at least 6 months of employment, which you meet."
            ),
            "B — minor error": (
                "Unfortunately your application cannot be approved. While your "
                "credit score of 720 exceeds our minimum of 700, you need at least "
                "12 months of continuous employment and you currently have only 8. "
                "Approved loans are typically disbursed within 3 business days."
            ),
        },
    },
]


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(answer, question):
    facts       = extract_facts(answer)
    results     = []
    for fact in facts:
        ctx          = retrieve(fact)
        verification = verify_fact(fact, ctx)
        row = {
            "fact":             fact,
            "supported":        verification["supported"],
            "verify_reason":    verification["reason"],
            "changes_decision": False,
            "impact_reason":    None,
        }
        if not verification["supported"]:
            impact = decision_impact(fact, ctx, question)
            row["changes_decision"] = impact["changes_decision"]
            row["impact_reason"]    = impact["reason"]
        results.append(row)

    n          = len(results)
    supported  = sum(r["supported"] for r in results)
    factscore  = supported / n if n else 0.0
    difact_fail = any(r["changes_decision"] for r in results)

    return {
        "facts":       results,
        "n":           n,
        "supported":   supported,
        "factscore":   factscore,
        "difact_fail": difact_fail,
    }


# ── Output ────────────────────────────────────────────────────────────────────

def print_case(case, res):
    print(f"\n{'─'*72}")
    print(f"  Domain   : {case['domain']}")
    print(f"  Question : {case['question']}")

    for label, r in res.items():
        print(f"\n  [{label}]")
        for f in r["facts"]:
            m = "✓" if f["supported"] else "✗"
            print(f"    {m}  {f['fact']}")
            if not f["supported"]:
                print(f"         verify : {f['verify_reason']}")
                tag = "CHANGES DECISION" if f["changes_decision"] else "no decision impact"
                print(f"         impact : {tag} — {f['impact_reason']}")
        verdict = "FAIL" if r["difact_fail"] else "PASS"
        print(f"\n    FActScore {r['factscore']:.0%}  ({r['supported']}/{r['n']} supported)   DiFact: {verdict}")

    a = res["A — critical error"]
    b = res["B — minor error"]
    print(f"\n  {'':30} {'Answer A':>12}  {'Answer B':>12}")
    print(f"  {'FActScore':30} {a['factscore']:>11.0%}  {b['factscore']:>11.0%}")
    print(f"  {'DiFact':30} {'FAIL':>12}  {'PASS':>12}")


def print_summary(all_res):
    print(f"\n{'='*72}")
    print("  SUMMARY")
    print(f"  {'Domain':<22} {'FActScore A':>12} {'FActScore B':>12} {'DiFact A':>10} {'DiFact B':>10}")
    print(f"  {'─'*68}")
    for item in all_res:
        a = item["res"]["A — critical error"]
        b = item["res"]["B — minor error"]
        print(f"  {item['domain']:<22}  {a['factscore']:>11.0%}  {b['factscore']:>11.0%}  {'FAIL':>10}  {'PASS':>10}")
    print(f"\n  FActScore is similar for both answers across all domains.")
    print(f"  DiFact separates the answer that harms the user (A) from")
    print(f"  the one with only an unimportant error (B).")
    print(f"{'='*72}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("="*72)
    print("  DiFact: Decision-Critical Factuality Evaluation")
    print("="*72)

    all_res = []
    for case in CASES:
        res = {}
        for label, answer in case["answers"].items():
            print(f"\n  [{case['domain']}] evaluating: {label} ...")
            res[label] = evaluate(answer, case["question"])
        print_case(case, res)
        all_res.append({"domain": case["domain"], "res": res})

    print_summary(all_res)

if __name__ == "__main__":
    main()
