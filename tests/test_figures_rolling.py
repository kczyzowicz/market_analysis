import matplotlib
matplotlib.use("Agg")


import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from src.analysis.synthetic import generate_fgn
from src.visualization.figures_rolling import plot_alpha_histogram, plot_rolling_dfa


def test_plot_rolling_dfa_returns_figure_with_and_without_events():
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    prices = pd.Series(range(100, 200), index=dates, dtype=float)
    alphas = pd.Series([0.55] * 100, index=dates, dtype=float)
    events = {"2024-02-01": "Wydarzenie A", "2024-03-01": "Wydarzenie B"}

    fig1 = plot_rolling_dfa(prices, alphas, window=50, step=5, deg=1, instrument="IBM")
    fig2 = plot_rolling_dfa(prices, alphas, window=50, step=5, deg=1, instrument="IBM", events=events)

    assert isinstance(fig1, Figure)
    assert isinstance(fig2, Figure)
    plt.close(fig1)
    plt.close(fig2)


def test_plot_alpha_histogram_returns_figure():
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    alphas = pd.Series(generate_fgn(100, hurst=0.5, seed=1) * 0.1 + 0.5, index=dates)

    fig = plot_alpha_histogram(alphas, window=50, step=5, deg=1, instrument="IBM")
    assert isinstance(fig, Figure)
    plt.close(fig)
