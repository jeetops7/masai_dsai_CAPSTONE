"""Part E1: turn ticket text into validated records, retrying with feedback, and measure what retries cost.

Usage:  python part_e_extract.py
"""
import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE = 300
SHIPPED_ATTEMPTS = 2
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Try up to max_attempts times. A ticket that never passes is returned as rejected, not raised."""
    feedback, chars, reason = "", 0, ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as err:
            reason, detail = "parse", "it is not a plain JSON object (%s)" % err
        else:
            problems = check(result)
            if not problems:
                return {"ticket_id": ticket_id, "status": "accepted", "attempts": attempt, "failure_reason": "",
                        "issue_type": result["issue_type"], "urgency": result["urgency"], "prompt_chars": chars}
            reason, detail = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: " + detail
    return {"ticket_id": ticket_id, "status": "rejected", "attempts": max_attempts, "failure_reason": reason,
            "issue_type": "", "urgency": "", "prompt_chars": chars}


def write_json(obj, name):
    with open("outputs/" + name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    print(name, obj)


def main():
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(SAMPLE)
    cleaned = tickets["text"].map(clean_for_prompt)

    before, after = int(tickets["text"].str.len().sum()), int(cleaned.str.len().sum())
    write_json({"chars_before": before, "chars_after": after,
                "reduction_pct": round(100 * (before - after) / before, 2)}, "prompt_cleaning.json")

    tradeoff = []
    for max_attempts in (1, 2, 3):
        runs = pd.DataFrame([extract(tid, text, max_attempts) for tid, text in zip(tickets["ticket_id"], cleaned)])
        accepted = int((runs["status"] == "accepted").sum())
        tradeoff.append((max_attempts, accepted, len(runs) - accepted, "%.4f" % (runs["attempts"].sum() / len(runs)),
                         int(runs["prompt_chars"].sum())))
        if max_attempts == SHIPPED_ATTEMPTS:
            shipped = runs
    table = pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"])
    table.to_csv("outputs/extraction_tradeoff.csv", index=False)
    print(table)

    shipped.drop(columns="prompt_chars").to_csv("outputs/extraction_results.csv", index=False)
    ok = shipped[shipped["status"] == "accepted"].merge(tickets[["ticket_id", "category"]], on="ticket_id")
    agree = (ok["issue_type"] == ok["category"].map(CATEGORY_TO_ISSUE)).mean()
    write_json({"accepted": len(ok), "issue_type_agreement": round(float(agree), 4)}, "extraction_quality.json")


if __name__ == "__main__":
    main()
