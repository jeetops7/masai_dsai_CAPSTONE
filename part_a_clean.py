"""Part A, Tasks 3 to 6: audit, validate and clean the raw exports, then price the imputation choice.

Usage:  python part_a_clean.py
Writes data/clean/*.csv and the audit, validation, rejection, log and imputation files in outputs/.
"""
import hashlib
import json
import os
import random

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import MISSING, SCHEMA, summarise

RAW = "data/raw_subscribers.csv"
CLEAN_SUBS = "data/clean/subscribers.csv"
CLEAN_TICKETS = "data/clean/tickets.csv"
CLEAN_USAGE = "data/clean/monthly_usage.csv"

SUB_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
            "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
            "signup_date_invalid"]
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id",
               "resolution_hours", "text"]


def read_raw():
    return pd.read_csv(RAW, dtype=str, keep_default_na=False)


def known_plans():
    return set(pd.read_csv("data/plans.csv", dtype=str)["plan_id"])


def to_number(col):
    return pd.to_numeric(col, errors="coerce")


# ---------------------------------------------------------------- audit (nothing is changed here)

def audit(raw, plan_ids):
    def missing(col):
        return int(raw[col].str.strip().isin(MISSING).sum())

    tenure = to_number(raw["tenure_months"])
    charges = to_number(raw["monthly_charges_inr"])
    billed = to_number(raw["total_billed_inr"])
    comparable = tenure.between(1, 72) & (charges > 0)
    plan = raw["plan_id"].str.strip()
    no_exact = raw.drop_duplicates()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", raw.duplicated().sum()),
        ("key_duplicate_rows_after_exact", no_exact.duplicated("subscriber_id").sum()),
        ("missing_tenure_months", missing("tenure_months")),
        ("missing_monthly_charges_inr", missing("monthly_charges_inr")),
        ("missing_support_calls_30d", missing("support_calls_30d")),
        ("missing_plan_id", missing("plan_id")),
        ("contract_distinct_raw", raw["contract"].nunique()),
        ("city_distinct_raw", raw["city"].nunique()),
        ("tenure_out_of_range", (tenure.notna() & ~tenure.between(1, 72)).sum()),
        ("monthly_charges_not_positive", (charges <= 0).sum()),
        ("billing_total_mismatch", (comparable & (billed != tenure * charges)).sum()),
        ("unparseable_signup_date", pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum()),
        ("unknown_plan_id", (~plan.isin(MISSING) & ~plan.isin(plan_ids)).sum()),
    ]
    return pd.DataFrame([(name, int(value)) for name, value in checks], columns=["check", "value"])


# ---------------------------------------------------------------- cleaning steps, one function each

def trim(df):
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def mark_missing(df):
    df = df.copy()
    for col in df.columns.drop("cancellation_reason"):     # empty there means "did not cancel"
        df[col] = df[col].mask(df[col].isin(MISSING))
    return df


def normalise_text(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = df["contract"].str.lower().str.replace(" ", "-").replace("mnth-to-month", "month-to-month")
    df["city"] = df["city"].str.title()
    return df


def drop_duplicates(df, log):
    no_exact = df.drop_duplicates(keep="first")
    # stable sort: on equal last_updated the row that comes later in the file stays last and is kept
    latest = (no_exact.sort_values("last_updated", kind="stable")
              .drop_duplicates("subscriber_id", keep="last").sort_index())
    log["exact_duplicates_dropped"] = len(df) - len(no_exact)
    log["stale_key_duplicates_dropped"] = len(no_exact) - len(latest)
    return latest


def reject_bad_plans(df, plan_ids, log):
    no_plan = df["plan_id"].isna()
    unknown = ~no_plan & ~df["plan_id"].isin(plan_ids)
    rejected = [("subscriber", sid, "missing_plan_id") for sid in df.loc[no_plan, "subscriber_id"]]
    rejected += [("subscriber", sid, "unknown_plan_id") for sid in df.loc[unknown, "subscriber_id"]]
    log["rejected_subscribers"] = len(rejected)
    return df[~no_plan & ~unknown].copy(), rejected


def convert_numbers(df):
    df = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "total_billed_inr", "support_calls_30d",
                "retention_offer_declined", "churned"]:
        df[col] = to_number(df[col])
    df["tenure_months"] = df["tenure_months"].where(df["tenure_months"].between(1, 72))
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(df["monthly_charges_inr"] > 0)
    return df


def impute(df, log):
    df = df.copy()
    fill = {
        "tenure_months": df["tenure_months"].median(),
        "support_calls_30d": df["support_calls_30d"].median(),
        "monthly_charges_inr": df.groupby("plan_id")["monthly_charges_inr"].transform("median"),
    }
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[col + "_imputed"] = df[col].isna()
        df[col] = df[col].fillna(fill[col])
        log["imputed_" + col] = int(df[col + "_imputed"].sum())
    return df


def clean_dates(df, log):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    log["signup_date_invalid_flagged"] = int(df["signup_date_invalid"].sum())
    return df


def flag_billing(df, log):
    df = df.copy()
    observed = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = observed & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    log["billing_mismatch_flagged"] = int(df["billing_mismatch"].sum())
    return df


def whole_numbers_as_int(col):
    """299.0 -> 299 when nothing is lost by it."""
    return col.astype(int) if (col % 1 == 0).all() else col


def clean_subscribers(raw, plan_ids):
    log = {}
    df = normalise_text(mark_missing(trim(raw)))
    df = drop_duplicates(df, log)
    df, rejected = reject_bad_plans(df, plan_ids, log)
    df = impute(convert_numbers(df), log)
    df = flag_billing(clean_dates(df, log), log)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)
    df["monthly_charges_inr"] = whole_numbers_as_int(df["monthly_charges_inr"])
    df = df.sort_values("subscriber_id").reset_index(drop=True)[SUB_COLS]
    log["subscribers_out"] = len(df)
    return df, rejected, log


def clean_tickets(rows, subscriber_ids):
    df = pd.DataFrame(rows, columns=TICKET_COLS).sort_values("ticket_id")
    orphan = ~df["subscriber_id"].isin(subscriber_ids)
    rejected = [("ticket", tid, "orphan_subscriber") for tid in df.loc[orphan, "ticket_id"]]
    df = df[~orphan].copy()
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return df, rejected


def clean_usage(subscriber_ids):
    df = pd.read_csv("data/monthly_usage.csv")
    orphan = ~df["subscriber_id"].isin(subscriber_ids)
    ids = df.loc[orphan, "subscriber_id"] + "|" + df.loc[orphan, "month"]
    return df[~orphan], [("monthly_usage", rid, "orphan_subscriber") for rid in ids]


# ---------------------------------------------------------------- the whole run

def write_csv(df, path):
    df.to_csv(path, index=False, lineterminator="\n")


def run_cleaning():
    """One full run from the raw files to data/clean/. Returns the log, the rejects and the file hash."""
    subs, rejected, log = clean_subscribers(read_raw(), known_plans())
    ids = set(subs["subscriber_id"])
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    tickets, bad_tickets = clean_tickets(rows, ids)
    usage, bad_usage = clean_usage(ids)
    write_csv(subs, CLEAN_SUBS)
    write_csv(tickets, CLEAN_TICKETS)
    write_csv(usage, CLEAN_USAGE)
    log.update(tickets_out=len(tickets), usage_rows_out=len(usage), rejected_tickets=len(bad_tickets),
               rejected_usage_rows=len(bad_usage))
    with open(CLEAN_SUBS, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return subs, rejected + bad_tickets + bad_usage, log, digest


def imputation_experiment(subs):
    """Hide 200 known charges and see how far each fill value lands from the truth."""
    known = subs.loc[~subs["monthly_charges_inr_imputed"], ["plan_id", "monthly_charges_inr"]].reset_index(drop=True)
    hidden_rows = random.Random(7).sample(range(len(known)), 200)
    hidden, rest = known.loc[hidden_rows], known.drop(index=hidden_rows)
    guesses = {
        "global_mean": rest["monthly_charges_inr"].mean(),
        "global_median": rest["monthly_charges_inr"].median(),
        "plan_median": hidden["plan_id"].map(rest.groupby("plan_id")["monthly_charges_inr"].median()),
    }
    rows = [(name, round((hidden["monthly_charges_inr"] - g).abs().mean(), 2)) for name, g in guesses.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    raw = read_raw()
    write_csv(audit(raw, known_plans()), "outputs/audit_report.csv")

    _, _, _, sha1 = run_cleaning()
    subs, rejected, log, sha2 = run_cleaning()
    if sha1 != sha2:
        raise SystemExit("cleaning is not repeatable: the two runs wrote different files")

    cleaned = pd.read_csv(CLEAN_SUBS, dtype=str, keep_default_na=False)
    report = summarise(raw.to_dict("records"), SCHEMA, "raw") + summarise(cleaned.to_dict("records"), SCHEMA, "clean")
    write_csv(pd.DataFrame(report, columns=["stage", "field", "rule", "violations"]), "outputs/validation_report.csv")
    write_csv(pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]), "outputs/rejected_rows.csv")

    order = ["exact_duplicates_dropped", "stale_key_duplicates_dropped", "rejected_subscribers", "imputed_tenure_months",
             "imputed_monthly_charges_inr", "imputed_support_calls_30d", "billing_mismatch_flagged",
             "signup_date_invalid_flagged", "subscribers_out", "tickets_out", "usage_rows_out", "rejected_tickets",
             "rejected_usage_rows"]
    log = {k: int(log[k]) for k in order}
    log["sha256_run1"], log["sha256_run2"] = sha1, sha2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    write_csv(imputation_experiment(subs), "outputs/imputation_experiment.csv")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
