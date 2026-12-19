"""Figura podsumowania pełnej analizy MF-DFA (4 podstawowe panele, układ 2×2)."""

from matplotlib.figure import Figure

from src.analysis.mfdfa import MFDFAResult
from src.visualization.compose import LayoutOptions, compose_figure
from src.visualization.panel_registry import MFDFAPanelData, get_panels


def plot_mfdfa_summary(result: MFDFAResult, instrument: str) -> Figure:
    """Generuje 4-panelowy wykres diagnostyczny dla pełnej analizy MF-DFA (układ 2×2)."""
    panels = [p for p in get_panels("mfdfa") if p.default]
    layout = LayoutOptions(
        ncols=2, width_cm=33.0, aspect=0.68, font_size=11, panel_labels=False,
        suptitle=f"Analiza MF-DFA: {instrument} ($\\Delta\\alpha = {result.delta_alpha:.3f}$)",
    )
    return compose_figure(panels, MFDFAPanelData(result=result, instrument=instrument), layout)
