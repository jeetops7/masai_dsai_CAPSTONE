"""Part B, Tasks 1 and 2: build data/care.db from the clean files and prove that the constraints bite.

Usage:  python build_db.py
Writes data/care.db, outputs/db_counts.csv and outputs/constraint_tests.csv.
"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]      # parents before children


def connect(path=DB):
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")      # off by default, and set per connection
    return con


def insert(con, table, row):
    cols = ", ".join(row)
    marks = ", ".join("?" * len(row))
    con.execute("INSERT INTO %s (%s) VALUES (%s)" % (table, cols, marks), list(row.values()))


def load(con):
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    bookkeeping = [c for c in subs.columns if c.endswith("_imputed")] + ["billing_mismatch", "signup_date_invalid"]
    frames = {
        "plans": pd.read_csv("data/plans.csv"),
        "subscribers": subs.drop(columns=bookkeeping),
        "agents": pd.read_csv("data/agents.csv"),
        "tickets": pd.read_csv("data/clean/tickets.csv"),
        "monthly_usage": pd.read_csv("data/clean/monthly_usage.csv"),
    }
    for table in TABLES:
        # empty cells are NaN here and to_sql stores them as NULL
        frames[table].to_sql(table, con, if_exists="append", index=False)
    con.commit()


def count_rows(con):
    return [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in TABLES]


def constraint_tests(con):
    used_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    person = {"subscriber_id": "S9001", "name": "Test Person", "phone": "1111111111", "city": "Pune", "plan_id": "P01",
              "contract": "one-year", "tenure_months": 5, "monthly_charges_inr": 299, "autopay": 0,
              "retention_offer_declined": 0, "churned": 0}
    ticket = {"ticket_id": "T9001", "subscriber_id": "S9999", "created_at": "2026-10-01T10:00:00",
              "category": "billing", "channel": "app", "priority": "Low", "city": "Pune", "agent_id": "A01",
              "text": "test"}
    cases = [
        ("fk_unknown_plan", "subscribers", person | {"plan_id": "P99"}),
        ("pk_duplicate", "subscribers", person | {"subscriber_id": "S0001"}),
        ("unique_phone", "subscribers", person | {"phone": used_phone}),
        ("not_null_name", "subscribers", person | {"name": None}),
        ("fk_unknown_subscriber", "tickets", ticket),
    ]
    results = []
    for name, table, row in cases:
        try:
            insert(con, table, row)
            results.append((name, "false", "insert was accepted"))
        except sqlite3.IntegrityError as err:
            results.append((name, "true", str(err)))
        finally:
            con.rollback()

    insert(con, "subscribers", person)       # gives neither country nor support_calls_30d
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers "
                                 "WHERE subscriber_id = 'S9001'").fetchone()
    con.rollback()
    results.append(("defaults", "false", "country=%s;support_calls_30d=%d" % (country, calls)))
    return results


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    load(con)
    counts = count_rows(con)
    tests = constraint_tests(con)
    if count_rows(con) != counts:
        raise SystemExit("a constraint test left rows behind")
    con.close()

    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    pd.DataFrame(tests, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)
    print(counts)
    for row in tests:
        print(row)


if __name__ == "__main__":
    main()
