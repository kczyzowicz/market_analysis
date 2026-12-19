"""Składanie wybranych paneli w jedną figurę w zadanym układzie (siatka wierszy × kolumn)."""

from __future__ import annotations

import io
import math
import string
import zipfile
from dataclasses import dataclass, field
from typing import Any, Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.visualization.panel_registry import Panel

CM_PER_INCH = 2.54
EXPORT_FORMATS = {"PNG": "image/png", "PDF": "application/pdf", "SVG": "image/svg+xml"}


@dataclass(frozen=True)
class LayoutOptions:
    ncols: int = 2                     # Liczba kolumn siatki
    width_cm: float = 17.0             # Szerokość całej figury (17 cm ≈ pełna szerokość strony A4)
    aspect: float = 0.75               # Proporcje panelu: wysokość / szerokość
    font_size: float = 10.0            # Bazowy rozmiar czcionki
    panel_labels: bool = True          # Etykiety (a), (b), … przy panelach
    panel_titles: bool = True          # Tytuły paneli
    suptitle: str | None = None        # Tytuł całej figury (None = brak)
    markersize: float = 5.0            # Rozmiar punktów we wszystkich panelach
    # Własny rozmiar punktów dla wybranych paneli: {klucz_panelu: rozmiar}
    markersize_overrides: dict[str, float] = field(default_factory=dict)

    def markersize_for(self, panel_key: str) -> float:
        return self.markersize_overrides.get(panel_key, self.markersize)


def panel_label(index: int) -> str:
    """0 -> (a), 25 -> (z), 26 -> (aa)…"""
    letters = string.ascii_lowercase
    label = ""
    index += 1
    while index > 0:
        index, rem = divmod(index - 1, 26)
        label = letters[rem] + label
    return f"({label})"


def compose_figure(panels: Sequence[Panel], data: Any, layout: LayoutOptions = LayoutOptions()) -> Figure:
    """Rysuje panele w podanej kolejności na siatce ``ncols`` kolumn (wiersz po wierszu)."""
    if not panels:
        raise ValueError("Nie wybrano żadnego panelu do narysowania.")

    n = len(panels)
    ncols = max(1, min(layout.ncols, n))
    nrows = math.ceil(n / ncols)
    width_in = layout.width_cm / CM_PER_INCH
    height_in = width_in / ncols * layout.aspect * nrows
    if layout.suptitle:
        height_in += 0.5

    rc = {
        "font.size": layout.font_size,
        "axes.titlesize": layout.font_size * 1.1,
        "axes.labelsize": layout.font_size,
        "xtick.labelsize": layout.font_size * 0.9,
        "ytick.labelsize": layout.font_size * 0.9,
        "legend.fontsize": layout.font_size * 0.85,
        "figure.titlesize": layout.font_size * 1.3,
        "lines.markersize": layout.markersize,
    }
    # Styl lokalnie (rc_context), żeby nie zmieniać globalnych ustawień matplotlib
    with plt.style.context("seaborn-v0_8-whitegrid"), plt.rc_context(rc):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(width_in, height_in), squeeze=False, layout="constrained"
        )
        flat = axes.ravel()
        for i, (ax, panel) in enumerate(zip(flat, panels)):
            # Rozmiar punktów przez rcParams: panele nie muszą przyjmować parametru markersize
            with plt.rc_context({"lines.markersize": layout.markersize_for(panel.key)}):
                panel.draw(ax, data)
            parts = []
            if layout.panel_labels and n > 1:
                parts.append(panel_label(i))
            if layout.panel_titles:
                parts.append(panel.title)
            if parts:
                ax.set_title(" ".join(parts), loc="left" if layout.panel_labels and n > 1 else "center",
                             fontweight="bold" if not layout.panel_titles else "normal")
        for ax in flat[n:]:
            ax.set_visible(False)
        if layout.suptitle:
            fig.suptitle(layout.suptitle, fontweight="bold")
    return fig


def figure_to_bytes(fig: Figure, fmt: str = "PNG", dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt.lower(), dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def panels_to_zip(
    panels: Sequence[Panel],
    data: Any,
    layout: LayoutOptions,
    fmt: str = "PNG",
    dpi: int = 300,
    prefix: str = "",
) -> bytes:
    """Każdy panel jako osobny plik (szerokość = szerokość jednej kolumny układu), spakowane do ZIP."""
    single = LayoutOptions(
        ncols=1,
        width_cm=layout.width_cm / max(1, min(layout.ncols, len(panels))),
        aspect=layout.aspect,
        font_size=layout.font_size,
        panel_labels=False,
        panel_titles=layout.panel_titles,
        markersize=layout.markersize,
        markersize_overrides=layout.markersize_overrides,
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, panel in enumerate(panels):
            fig = compose_figure([panel], data, single)
            try:
                name = f"{prefix}{i + 1:02d}_{panel.key}.{fmt.lower()}"
                zf.writestr(name, figure_to_bytes(fig, fmt, dpi))
            finally:
                plt.close(fig)
    return buf.getvalue()
