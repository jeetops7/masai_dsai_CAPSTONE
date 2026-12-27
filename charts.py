"""Part C, Task 5: three charts. Each function returns a matplotlib Figure and never saves a file.
Every title states the finding, with the number computed from the data that was passed in."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
PROMISE_HOURS = 24
LEAKS = ["retention_offer_declined"]


def chart_city_bar(tickets):
    metro = tickets[tickets["city"].isin(METROS)]
    means = metro.groupby("city")["resolution_hours"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    colours = ["#b5443c"] + ["#9aa5b1"] * (len(means) - 1)       # only the slowest city is highlighted
    bars = ax.bar(means.index, means.values, color=colours)
    ax.bar_label(bars, fmt="%.1f")
    ax.set_ylim(0, means.max() * 1.15)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f hours per ticket against %.1f in %s"
                 % (means.index[0], means.iloc[0], means.iloc[-1], means.index[-1]))
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def chart_resolution_hist(tickets):
    hours = tickets["resolution_hours"].dropna()
    late = 100 * (hours > PROMISE_HOURS).mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hours, bins=30, color="#4a6fa5", edgecolor="white")
    ax.axvline(PROMISE_HOURS, color="#b5443c", linestyle="--")
    ax.annotate("24 hours", (PROMISE_HOURS, ax.get_ylim()[1] * 0.95), xytext=(5, 0), textcoords="offset points",
                color="#b5443c")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Median ticket closes in %.1f hours, but %.0f%% take longer than 24" % (hours.median(), late))
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def chart_corr_heatmap(features):
    corr = features.select_dtypes("number").corr()
    # the headline skips the leak column, which is only known once a subscriber is already leaving
    with_churn = corr["churned"].drop(["churned"] + [c for c in LEAKS if c in corr])
    top = with_churn.abs().idxmax()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, vmin=-1, vmax=1, center=0, cmap="RdBu_r", annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("%s moves with churn most among usable features (r = %.2f)" % (top, with_churn[top]))
    fig.tight_layout()
    return fig
