"""Part E5: order the validated tickets into two call queues and compare who ends up in the first 25.

Usage:  python part_e_queue.py     (needs Part D's churn_scores.csv and E1's extraction_results.csv)
"""
import json

import pandas as pd

QUEUE = 25
URGENCY = {"urgent": 0, "normal": 1, "low": 2}
BAND = {"High": 0, "Medium": 1, "Low": 2}


def load():
    found = pd.read_csv("outputs/extraction_results.csv")
    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])
    df = (found[found["status"] == "accepted"].merge(tickets, on="ticket_id", validate="one_to_one")
          .merge(scores, on="subscriber_id", validate="many_to_one")
          .merge(features, on="subscriber_id", validate="many_to_one"))
    df["urgency_rank"], df["band_rank"] = df["urgency"].map(URGENCY), df["risk_band"].map(BAND)
    return df, features["churned"].mean()


def distinct_churn(queue):
    people = queue.drop_duplicates("subscriber_id")
    return len(people), float(people["churned"].mean())


def main():
    df, base = load()
    # ticket_id closes both keys, so no tie is left for the sort to break
    by_urgency = df.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(QUEUE)
    by_risk = df.sort_values(["urgency_rank", "band_rank", "created_at", "ticket_id"]).head(QUEUE)

    cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    by_risk[cols].to_csv("outputs/priority_queue.csv", index=False)

    n_urgency, rate_urgency = distinct_churn(by_urgency)
    n_risk, rate_risk = distinct_churn(by_risk)
    result = {"base_churn_rate": round(float(base), 4),
              "urgency_only_distinct_subscribers": n_urgency, "urgency_only_churn_rate": round(rate_urgency, 4),
              "risk_aware_distinct_subscribers": n_risk, "risk_aware_churn_rate": round(rate_risk, 4),
              "risk_aware_lift": round(rate_risk / float(base), 2),
              "urgency_only_low_band_tickets": int((by_urgency["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(by_risk[cols].to_string(index=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
