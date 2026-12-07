import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from src.analysis.MFDFA import MFDFAResult, ShufflingTestResult



def plot_rolling_dfa(
    price_series: pd.Series,
    alpha_series: pd.Series,
    window: int,
    step: int,
    deg: int,
    instrument: str,
    unit: str = "dni",
    events: dict[str, str] | None = None,
) -> Figure:
    """Generuje dwupanelowy wykres ceny oraz kroczącego wykładnika Hursta."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]}
    )

    # Panel 1: Cena
    ax1.plot(price_series.index, price_series.values, color="#2c3e50", linewidth=1.2, label=f"Cena {instrument}")
    ax1.set_ylabel("Cena", fontsize=11, fontweight="bold")
    ax1.set_title(f"Analiza Dynamiki Rynku: {instrument}", fontsize=14, pad=15, fontweight="bold")

    # Panel 2: Wykładnik Hursta
    ax2.plot(alpha_series.index, alpha_series.values, color="#2980b9", linewidth=1.8, label=r"Wykładnik $h(2)$ (DFA)")
    ax2.axhline(0.5, color="#e74c3c", linestyle="--", linewidth=1.5, alpha=0.9, label="H = 0.5 (Błądzenie losowe)")
    ax2.fill_between(
        alpha_series.index,
        alpha_series.values,
        0.5,
        where=(alpha_series.values > 0.5),
        color="#2980b9",
        alpha=0.15,
        label="Persystencja (H > 0.5)",
    )
    ax2.set_ylabel(r"Wykładnik Hursta $h(2)$", fontsize=11, fontweight="bold")
    ax2.set_ylim(alpha_series.min() - 0.05, alpha_series.max() + 0.1)

    # Wydarzenia rynkowe
    if events:
        heights = [0.92, 0.80, 0.68, 0.56]
        y_min, y_max = ax1.get_ylim()
        for i, (date_str, label) in enumerate(sorted(events.items())):
            event_date = pd.to_datetime(date_str)
            if price_series.index[0] <= event_date <= price_series.index[-1]:
                for ax in (ax1, ax2):
                    ax.axvline(event_date, color="#d35400", linestyle="-", linewidth=1, alpha=0.6)
                ax1.text(
                    event_date,
                    y_min + (y_max - y_min) * heights[i % len(heights)],
                    f" {label}",
                    fontsize=9,
                    fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.75, edgecolor="#d35400", boxstyle="round,pad=0.3"),
                )

    info_box = f"PARAMETRY:\nOkno: {window} {unit}\nKrok: {step} {unit}\nStopień: {deg}"
    ax2.text(
        0.01, 0.03, info_box, transform=ax2.transAxes, fontsize=9,
        verticalalignment="bottom", bbox=dict(boxstyle="square", facecolor="white", alpha=0.85),
    )

    ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax2.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax2.xaxis.get_major_locator()))
    ax1.legend(loc="upper left", frameon=True)
    ax2.legend(loc="upper right", frameon=True, ncol=3)

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.05)
    return fig


def plot_alpha_histogram(
    alpha_series: pd.Series,
    window: int,
    step: int,
    deg: int,
    instrument: str,
    unit: str = "dni",
    bins: int = 50,
) -> Figure:
    """Generuje histogram rozkładu wartości wykładnika Hursta."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    clean = alpha_series.dropna()
    date_range = f"{clean.index.min().strftime('%Y-%m-%d')} – {clean.index.max().strftime('%Y-%m-%d')}"

    ax.hist(clean, bins=bins, density=True, color="#2980b9", edgecolor="black", alpha=0.75)
    ax.axvline(0.5, color="#e74c3c", linestyle="--", linewidth=2, label="H = 0.5 (Błądzenie losowe)")
    ax.axvline(clean.mean(), color="#27ae60", linestyle="-", linewidth=2, label=f"Średnia: {clean.mean():.3f}")
    ax.axvline(clean.median(), color="#8e44ad", linestyle="-.", linewidth=2, label=f"Mediana: {clean.median():.3f}")

    info_box = f"PARAMETRY:\nOkno: {window} {unit}\nKrok: {step} {unit}\nStopień: {deg}"
    ax.text(
        0.02, 0.96, info_box, transform=ax.transAxes, fontsize=9,
        verticalalignment="top", bbox=dict(boxstyle="square", facecolor="white", alpha=0.85),
    )

    ax.set_title(
        f"Rozkład wykładnika Hursta $h(2)$ — {instrument}\n({date_range})",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_xlabel(r"Wartość wykładnika $h(2)$", fontsize=11)
    ax.set_ylabel("Gęstość prawdopodobieństwa", fontsize=11)
    ax.legend(frameon=True, loc="upper right")

    fig.tight_layout()
    return fig


def plot_mfdfa_summary(result: MFDFAResult, instrument: str) -> Figure:
    """Generuje 4-panelowy wykres diagnostyczny dla pełnej analizy MF-DFA."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"Analiza MF-DFA: {instrument} ($\\Delta\\alpha = {result.delta_alpha:.3f}$)", fontsize=14, fontweight="bold")

    # 1. F_q(s) vs s (wybrane rzędy q)
    ax = axes[0, 0]
    step_q = max(1, len(result.q_values) // 5)
    for i in range(0, len(result.q_values), step_q):
        q = result.q_values[i]
        ax.loglog(result.scales, result.fluctuations[i], "o-", markersize=3, label=f"q={q:.1f}")
    ax.set_title("Funkcje fluktuacji $F_q(s)$")
    ax.set_xlabel("Skala $s$ (log)")
    ax.set_ylabel("$F_q(s)$ (log)")
    ax.legend(fontsize=8)

    # 2. h(q) vs q
    ax = axes[0, 1]
    ax.errorbar(result.q_values, result.hq, yerr=result.hq_err, fmt="o-", color="#2980b9", capsize=3)
    ax.axhline(0.5, color="#e74c3c", linestyle="--", alpha=0.7)
    ax.set_title("Uogólniony wykładnik Hursta $h(q)$")
    ax.set_xlabel("$q$")
    ax.set_ylabel("$h(q)$")

    # 3. tau(q) vs q
    ax = axes[1, 0]
    ax.plot(result.q_values, result.tau, "o-", color="#27ae60")
    ax.set_title(r"Wykładnik masowy $\tau(q)$")
    ax.set_xlabel("$q$")
    ax.set_ylabel(r"$\tau(q)$")

    # 4. Spektrum multifraktalne f(alpha)
    ax = axes[1, 1]
    ax.plot(result.alpha, result.f_alpha, "o-", color="#8e44ad")
    ax.set_title(r"Spektrum multifraktalne $f(\alpha)$")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$f(\alpha)$")

    fig.tight_layout()
    return fig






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