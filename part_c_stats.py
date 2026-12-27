"""Part C, Tasks 1 to 4: describe the closed tickets, test the care promise, and check how far to trust the tests.

Usage:  python part_c_stats.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
H0_HOURS = 24
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    tickets = pd.read_csv("data/clean/tickets.csv", parse_dates=["created_at"])
    return tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)


# ---------------------------------------------------------------- Task 1

def descriptives(hours):
    return [("n", len(hours)), ("mean", hours.mean()), ("median", hours.median()), ("std_sample", hours.std(ddof=1)),
            ("std_population", hours.std(ddof=0)), ("skew", hours.skew()), ("q1", hours.quantile(0.25)),
            ("q3", hours.quantile(0.75))]


def outliers(hours):
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    rows = [("iqr", k, int((hours > q3 + k * (q3 - q1)).sum())) for k in (1.0, 1.5, 3.0)]
    z = (hours - hours.mean()) / hours.std(ddof=0)
    return rows + [("zscore", 3.0, int((z.abs() > 3).sum()))]


# ---------------------------------------------------------------- Task 2

def sampling(df):
    population = df["city"].value_counts(normalize=True)
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = []
    for method, s in samples.items():
        shares = s["city"].value_counts(normalize=True).reindex(population.index, fill_value=0)
        rows.append((method, len(s), abs(s["resolution_hours"].mean() - df["resolution_hours"].mean()),
                     (shares - population).abs().sum() / 2))
    return rows


def clt(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    sd, se = means.std(ddof=1), values.std() / np.sqrt(50)
    return {"empirical_sd_of_means": round(float(sd), 4), "theoretical_se": round(float(se), 4),
            "ratio": round(float(sd / se), 4), "skew_of_means": round(float(pd.Series(means).skew()), 4),
            "skew_of_population": round(float(pd.Series(values).skew()), 4)}


# ---------------------------------------------------------------- Task 3

def one_sample_t(x, mu):
    """t = (mean - mu) / (s / sqrt(n)); also used for the paired test on the differences."""
    x = np.asarray(x, dtype=float)
    t = (x.mean() - mu) / (x.std(ddof=1) / np.sqrt(len(x)))
    return t, len(x) - 1


def two_sided_p(t, df):
    return 2 * stats.t.sf(abs(t), df)


def hypothesis_tests(df):
    hours = df["resolution_hours"].to_numpy()
    rows = []

    t, dof = one_sample_t(hours, H0_HOURS)
    rows.append(("T1", "one-sample t: mean resolution time against 24 hours", t, dof, two_sided_p(t, dof)))

    weekday = df["created_at"].dt.day_of_week < 5
    a, b = hours[weekday], hours[~weekday]
    t = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    dof = len(a) + len(b) - 2        # the brief's simplification, not Welch-Satterthwaite
    rows.append(("T2", "two-sample t: weekday against weekend tickets", t, dof, two_sided_p(t, dof)))

    agents = pd.read_csv("data/agents.csv")
    t, dof = one_sample_t(agents["hours_before"] - agents["hours_after"], 0)
    rows.append(("T3", "paired t: agent hours before minus after training", t, dof, two_sided_p(t, dof)))

    metro = df[df["city"].isin(METROS)]
    f, p = stats.f_oneway(*[metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS])
    rows.append(("T4", "one-way ANOVA: mean resolution time in four metro cities", f, len(METROS) - 1, p))

    chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))
    rows.append(("T5", "chi-square independence: city against channel, four metro cities", chi2, dof, p))

    return [(i, d, round(float(s), 4), int(k), float(p), "reject_H0" if p < ALPHA else "fail_to_reject_H0")
            for i, d, s, k, p in rows]


# ---------------------------------------------------------------- Task 4

def confidence_intervals(df):
    rows = []
    for city in METROS:
        x = df.loc[df["city"] == city, "resolution_hours"].to_numpy()
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        rows.append((city, len(x), x.mean(), x.mean() - half, x.mean() + half))
    return rows


def error_rates(values, studies=2000):
    rows = []
    for true_mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        rng = np.random.default_rng(11)
        population = values - values.mean() + true_mean
        critical = stats.t.ppf(0.975, n - 1)
        rejected = 0
        for _ in range(studies):
            t, _dof = one_sample_t(rng.choice(population, size=n, replace=True), H0_HOURS)
            rejected += abs(t) > critical
        rows.append((true_mean, n, rejected / studies))
    return rows


def save(rows, columns, name, decimals=None):
    df = pd.DataFrame(rows, columns=columns)
    if decimals is not None:
        df = df.round(decimals)
    df.to_csv("outputs/" + name, index=False)
    print("\n" + name + "\n" + df.to_string(index=False))


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    hours = df["resolution_hours"]
    values = hours.to_numpy()

    save([(m, "%d" % v if m == "n" else "%.4f" % v) for m, v in descriptives(hours)], ["metric", "value"],
         "descriptives.csv")
    save(outliers(hours), ["method", "parameter", "count"], "outliers.csv")
    save(sampling(df), ["method", "n", "mean_error", "city_tvd"], "sampling.csv", 4)
    save(hypothesis_tests(df), ["test_id", "description", "statistic", "df", "p_value", "decision"],
         "hypothesis_tests.csv")
    save(confidence_intervals(df), ["city", "n", "mean", "ci_low", "ci_high"], "confidence_intervals.csv", 4)
    save(error_rates(values), ["true_mean", "sample_size", "rejection_rate"], "error_rates.csv", 4)
    result = clt(values)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("\nclt.json\n", result)


if __name__ == "__main__":
    main()
