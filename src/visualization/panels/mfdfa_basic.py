"""Podstawowe panele pełnej analizy MF-DFA."""

import numpy as np
from matplotlib.axes import Axes

from src.visualization.panel_registry import MFDFAPanelData, register_panel


@register_panel(
    "mfdfa_fluctuations", "Funkcje fluktuacji $F_q(s)$", group="mfdfa", order=10,
    description="F_q(s) w skali log-log dla wybranych rzędów q. Szare tło: zakres dopasowania h(q), "
                "linie przerywane: dopasowane proste",
)
def draw_fluctuations(ax: Axes, data: MFDFAPanelData) -> None:
    res = data.result
    fit = res.fit_mask
    fit_all = bool(np.all(fit))
    step_q = max(1, len(res.q_values) // 5)
    for i in range(0, len(res.q_values), step_q):
        ax.loglog(res.scales, res.fluctuations[i], "o-", label=f"q={res.q_values[i]:.1f}")
        if np.isfinite(res.hq[i]) and np.any(fit):
            s_fit = res.scales[fit]
            ax.loglog(s_fit, 10 ** (res.intercepts[i] + res.hq[i] * np.log10(s_fit)),
                      "--", color="black", linewidth=0.8, alpha=0.7, zorder=3)
    if not fit_all and np.isfinite(res.fit_s_min) and np.isfinite(res.fit_s_max):
        ax.axvspan(res.fit_s_min, res.fit_s_max, color="gray", alpha=0.12, zorder=0,
                   label="zakres dopasowania")
    ax.set_xlabel("Skala $s$ (log)")
    ax.set_ylabel("$F_q(s)$ (log)")
    ax.legend(fontsize="small")


@register_panel(
    "mfdfa_hq", "Uogólniony wykładnik Hursta $h(q)$", group="mfdfa", order=20,
    description="h(q) z błędami dopasowania; linia przerywana: h = 0.5",
)
def draw_hq(ax: Axes, data: MFDFAPanelData) -> None:
    res = data.result
    ax.errorbar(res.q_values, res.hq, yerr=res.hq_err, fmt="o-", color="#2980b9", capsize=3)
    ax.axhline(0.5, color="#e74c3c", linestyle="--", alpha=0.7)
    ax.set_xlabel("$q$")
    ax.set_ylabel("$h(q)$")


@register_panel(
    "mfdfa_tau", r"Wykładnik masowy $\tau(q)$", group="mfdfa", order=30,
    description="τ(q) = q·h(q) − 1",
)
def draw_tau(ax: Axes, data: MFDFAPanelData) -> None:
    res = data.result
    ax.plot(res.q_values, res.tau, "o-", color="#27ae60")
    ax.set_xlabel("$q$")
    ax.set_ylabel(r"$\tau(q)$")


@register_panel(
    "mfdfa_spectrum", r"Spektrum multifraktalne $f(\alpha)$", group="mfdfa", order=40,
    description="Spektrum osobliwości f(α)",
)
def draw_spectrum(ax: Axes, data: MFDFAPanelData) -> None:
    res = data.result
    ax.plot(res.alpha, res.f_alpha, "o-", color="#8e44ad")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$f(\alpha)$")
