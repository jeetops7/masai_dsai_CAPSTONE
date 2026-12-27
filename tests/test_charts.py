"""Property checks on the three charts. Nothing is rendered to disk."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist  # noqa: E402

# seaborn 0.13.2 calls a matplotlib method that is due to be retired; not something these tests are about
pytestmark = pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")


def tickets():
    return pd.read_csv("data/clean/tickets.csv")


def features():
    return pd.read_csv("outputs/subscriber_features.csv")


def has_digit(text):
    return any(ch.isdigit() for ch in text)


def test_city_bar_title_has_a_digit():
    fig = chart_city_bar(tickets())
    assert has_digit(fig.axes[0].get_title())
    plt.close(fig)


def test_city_bar_starts_at_zero_without_legend():
    fig = chart_city_bar(tickets())
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    assert len(ax.patches) == 4
    plt.close(fig)


def test_histogram_title_has_a_digit():
    fig = chart_resolution_hist(tickets())
    assert has_digit(fig.axes[0].get_title())
    plt.close(fig)


def test_histogram_has_more_than_five_bars():
    fig = chart_resolution_hist(tickets())
    assert len(fig.axes[0].patches) > 5
    plt.close(fig)


def test_heatmap_title_has_a_digit():
    fig = chart_corr_heatmap(features())
    assert has_digit(fig.axes[0].get_title())
    plt.close(fig)
