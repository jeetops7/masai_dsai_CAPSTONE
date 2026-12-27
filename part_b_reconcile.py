"""Part B, Task 4: check the SQL answers against pandas and DuckDB, and time the engines.

Why the comparison allows 0.01: SQLite's ROUND sends an exact half away from zero, pandas sends it to the
even digit. On a tie the two can therefore differ by 0.01 (S1861 in q08: -15.63 against -15.62). The extra
1e-9 is needed because abs(-15.63 - -15.62) is 0.010000000000001563 in floating point.

Usage:  python part_b_reconcile.py     (after run_queries.py)
"""
import re
import shutil
import statistics
import time

import duckdb
import numpy as np
import pandas as pd

from build_db import connect

subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
plans = pd.read_csv("data/plans.csv")
tickets = pd.read_csv("data/clean/tickets.csv")
usage = pd.read_csv("data/clean/monthly_usage.csv")


# ---------------------------------------------------------------- pandas versions, from the clean files

def pandas_q02():
    out = (subs.merge(plans[["plan_id"]], on="plan_id").groupby("plan_id", as_index=False)
           .agg(subscribers=("subscriber_id", "count"), avg_charges_inr=("monthly_charges_inr", "mean"),
                churn_rate_pct=("churned", "mean")))
    out["churn_rate_pct"] *= 100
    return out.round(2)


def pandas_q03():
    merged = plans.merge(subs[["plan_id", "subscriber_id"]], on="plan_id", how="left")
    return merged.groupby(["plan_id", "plan_name"], as_index=False).agg(subscribers=("subscriber_id", "count"))


def pandas_q05():
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pandas_q07():
    df = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    charges = df.groupby("city")["monthly_charges_inr"]
    df = df.assign(row_num=df.groupby("city").cumcount() + 1,
                   rnk=charges.rank(method="min", ascending=False).astype(int),
                   dense_rnk=charges.rank(method="dense", ascending=False).astype(int),
                   city_avg_charges_inr=charges.transform("mean").round(2))
    return df[df["row_num"] <= 3].reset_index(drop=True)


def pandas_q08():
    df = usage.sort_values(["subscriber_id", "month"]).copy()
    gb = df.groupby("subscriber_id")["data_gb"]
    df["usage_sep_gb"] = gb.shift(1)
    df["usage_3m_avg_gb"] = gb.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).round(2)
    df["usage_change_pct"] = (100 * (df["data_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]).round(2)
    df = df[df["month"] == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    return df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct",
               "usage_3m_avg_gb"]].reset_index(drop=True)


# ---------------------------------------------------------------- the SQL text, shared by SQLite and DuckDB

def read_queries():
    with open("queries.sql", encoding="utf-8") as f:
        parts = re.split(r"^-- name: (\w+)\s*$", f.read(), flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


QUERIES = read_queries()


def run_duckdb(name):
    # the DataFrames take the table names that queries.sql uses
    subscribers, monthly_usage = subs, usage      # noqa: F841  (DuckDB finds them by variable name)
    return duckdb.sql(QUERIES[name]).df()


# ---------------------------------------------------------------- compare

def same(a, b):
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            if not np.isclose(x.astype(float), y.astype(float), atol=0.01 + 1e-9, rtol=0, equal_nan=True).all():
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


def median_seconds(fn, repeats=7):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return round(statistics.median(times), 5)


def main():
    checks = [("q02_plan_summary", "pandas", pandas_q02), ("q03_plan_leftjoin", "pandas", pandas_q03),
              ("q05_set_operations", "pandas", pandas_q05), ("q07_top_per_city", "pandas", pandas_q07),
              ("q08_usage_trend", "pandas", pandas_q08),
              ("q07_top_per_city", "duckdb", lambda: run_duckdb("q07_top_per_city"))]
    rows = []
    for name, engine, fn in checks:
        from_sql, other = pd.read_csv("outputs/sql_%s.csv" % name), fn()
        rows.append((name.split("_")[0], engine, len(from_sql), len(other), str(same(from_sql, other)).lower()))
    recon = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    recon.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(recon)

    con = connect()
    unpaged = re.sub(r"\bLIMIT\b.*", "", QUERIES["q01_filter"], flags=re.S)
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % len(pd.read_sql_query(unpaged, con)))

    timings = []
    for name, pandas_fn in [("q07_top_per_city", pandas_q07), ("q08_usage_trend", pandas_q08)]:
        q = name.split("_")[0]
        timings.append(("sqlite", q, median_seconds(lambda: pd.read_sql_query(QUERIES[name], con))))
        timings.append(("pandas", q, median_seconds(pandas_fn)))
        timings.append(("duckdb", q, median_seconds(lambda: run_duckdb(name))))
    con.close()
    speed = pd.DataFrame(timings, columns=["engine", "query", "seconds"])
    speed.to_csv("outputs/engine_comparison.csv", index=False)
    print(speed)

    # Part D reads the feature table under this name
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")


if __name__ == "__main__":
    main()
