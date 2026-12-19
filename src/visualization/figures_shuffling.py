"""Figura zakładki Shuffling: porównanie h(q) i f(alpha) oryginału z surogatami."""

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.analysis.shuffling import ShufflingTestResult


def plot_shuffling_comparison(shuff: ShufflingTestResult, instrument: str) -> Figure:
    """Generuje wykres porównawczy h(q) oraz f(alpha) dla oryginału i surogatów."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Test surogatowy (Shuffling): {instrument}", fontsize=14, fontweight="bold")

    ax1.plot(shuff.original.q_values, shuff.original.hq, "o-", color="#2980b9", label="Oryginał")
    ax1.plot(shuff.original.q_values, shuff.hq_mean, "s--", color="#e67e22", label="Shuffled (średnia)")
    ax1.fill_between(
        shuff.original.q_values,
        shuff.hq_mean - 2 * shuff.hq_std,
        shuff.hq_mean + 2 * shuff.hq_std,
        color="#e67e22",
        alpha=0.2,
        label=r"$\pm 2\sigma$",
    )
    ax1.set_title("Porównanie $h(q)$")
    ax1.set_xlabel("$q$")
    ax1.set_ylabel("$h(q)$")
    ax1.legend()

    ax2.plot(shuff.original.alpha, shuff.original.f_alpha, "o-", color="#2980b9", label="Oryginał")
    ax2.plot(shuff.alpha_mean, shuff.f_alpha_mean, "s--", color="#e67e22", label="Shuffled (średnia)")
    ax2.set_title(r"Porównanie spektrum $f(\alpha)$")
    ax2.set_xlabel(r"$\alpha$")
    ax2.set_ylabel(r"$f(\alpha)$")
    ax2.legend()

    fig.tight_layout()
    return fig
