"""Dodatkowe panele diagnostyczne MF-DFA (domyślnie wyłączone)."""

import numpy as np
from matplotlib.axes import Axes

from src.visualization.panel_registry import MFDFAPanelData, register_panel


@register_panel(
    "mfdfa_r2", "Jakość dopasowania $R^2(q)$", group="mfdfa", order=50, default=False,
    description="R² regresji log-log dla każdego q",
)
def draw_r2(ax: Axes, data: MFDFAPanelData) -> None:
    res = data.result
    ax.plot(res.q_values, res.r2, "o-", color="#d35400")
    ax.set_xlabel("$q$")
    ax.set_ylabel("$R^2$")
    ax.set_ylim(min(0.9, float(np.nanmin(res.r2)) - 0.01), 1.0)


@register_panel(
    "mfdfa_series", "Szereg wejściowy (log-zwroty)", group="mfdfa", order=60, default=False,
    description="Analizowany szereg log-zwrotów",
)
def draw_series(ax: Axes, data: MFDFAPanelData) -> None:
    if data.series is None or len(data.series) == 0:
        ax.text(0.5, 0.5, "Brak danych szeregu", ha="center", va="center", transform=ax.transAxes)
        return
    ax.plot(data.series.index, data.series.values, color="#2c3e50", linewidth=0.6)
    ax.set_ylabel("log-zwrot")
    ax.tick_params(axis="x", labelrotation=30)
