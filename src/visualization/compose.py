"""Składanie wybranych paneli w jedną figurę w zadanym układzie (siatka wierszy × kolumn)."""

from __future__ import annotations

import io
import math
import string
import warnings
import zipfile
from dataclasses import dataclass, field
from typing import Any, Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.visualization.panel_registry import Panel

CM_PER_INCH = 2.54
EXPORT_FORMATS = {"PNG": "image/png", "PDF": "application/pdf", "SVG": "image/svg+xml"}
_LAYOUT_PROBLEM_ATTR = "_layout_problem"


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
        if not _constrained_layout_fits(fig, ncols, nrows):
            panel_w = layout.width_cm / ncols
            setattr(fig, _LAYOUT_PROBLEM_ATTR, (
                f"Panele są za małe na opisy osi i tytuły ({panel_w:.1f} × {panel_w * layout.aspect:.1f} cm "
                f"na panel przy czcionce {layout.font_size:g} pt), więc same wykresy byłyby bardzo małe "
                "albo napisy nachodziłyby na siebie. Zmniejsz liczbę kolumn lub czcionkę, zwiększ szerokość "
                "figury albo proporcje panelu."
            ))
    return fig


# Minimalna część miejsca na panel, jaką musi zająć sam obszar wykresu (reszta to opisy osi i tytuł)
MIN_AXES_FRACTION = 0.25


def _constrained_layout_fits(fig: Figure, ncols: int, nrows: int) -> bool:
    """Liczy układ raz, sprawdza go i „zamraża” pozycje osi.

    Zamrożenie jest potrzebne, bo constrained layout liczony od nowa przy każdym rysowaniu
    (podgląd w Streamlit, eksport) bywa niestabilny przy dużych legendach i małych panelach:
    matplotlib wypisuje wtedy „constrained_layout not applied because axes sizes collapsed to zero”.
    Gdy obszary wykresów są zgniecione przez opisy, wracamy do zwykłej siatki i zwracamy False.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.draw_without_rendering()
    collapsed = any("axes sizes collapsed" in str(w.message) for w in caught)
    slot_w, slot_h = 1.0 / ncols, 1.0 / nrows
    too_small = any(
        ax.get_position().width < MIN_AXES_FRACTION * slot_w
        or ax.get_position().height < MIN_AXES_FRACTION * slot_h
        for ax in fig.axes if ax.get_visible()
    )
    fig.set_layout_engine("none")  # pozycje osi zostają takie, jak policzono powyżej
    if not (collapsed or too_small):
        return True
    # Zwykła siatka zamiast zgniecionych osi (subplots_adjust nie działa po constrained layout)
    fig.subplotpars.update(wspace=0.45, hspace=0.6)
    for ax in fig.axes:
        if ax.get_subplotspec() is not None:
            ax.set_position(ax.get_subplotspec().get_position(fig))
    return False


def layout_problem(fig: Figure) -> str | None:
    """Opis problemu z układem figury z ``compose_figure`` (None = układ dopasowany poprawnie)."""
    return getattr(fig, _LAYOUT_PROBLEM_ATTR, None)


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
