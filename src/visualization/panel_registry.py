"""Rejestr paneli (pojedynczych wykresów) z automatycznym wykrywaniem modułów.

Każdy plik ``*.py`` w pakiecie ``src/visualization/panels/`` jest importowany
automatycznie. Funkcje oznaczone dekoratorem ``@register_panel`` trafiają do
rejestru i od razu pojawiają się w menu wyboru wykresów w aplikacji. Nie trzeba
edytować żadnego innego pliku.

Panel rysuje na **jednej** osi (``Axes``), którą dostaje od kompozytora figury.
Nie ustawia tytułu osi (robi to kompozytor, żeby obsłużyć etykiety (a), (b), …)
ani rozmiaru punktów (``markersize``): ten pochodzi z ustawień w GUI przez rcParams.

Przykład nowego pliku ``src/visualization/panels/moja_analiza.py``::

    from src.visualization.panel_registry import MFDFAPanelData, register_panel

    @register_panel("moj_wykres", "Mój wykres", group="mfdfa", order=200)
    def draw_moj_wykres(ax, data: MFDFAPanelData) -> None:
        ax.plot(data.result.q_values, data.result.hq)
        ax.set_xlabel("$q$")
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd
from matplotlib.axes import Axes

from src.analysis.MFDFA import MFDFAResult

PANELS_PACKAGE = "src.visualization.panels"

DrawFn = Callable[[Axes, Any], None]


@dataclass(frozen=True)
class Panel:
    key: str                 # Unikalny identyfikator (używany w stanie UI)
    title: str               # Nazwa w menu i tytuł panelu na wykresie
    group: str               # Zakładka/źródło danych, np. "mfdfa"
    draw: DrawFn             # Funkcja rysująca: draw(ax, data)
    order: int = 100         # Domyślna kolejność w menu (rosnąco)
    default: bool = True     # Czy panel jest domyślnie zaznaczony
    description: str = ""    # Podpowiedź w menu


@dataclass(frozen=True)
class MFDFAPanelData:
    """Dane przekazywane panelom z grupy ``"mfdfa"`` (zakładka Pełne MF-DFA)."""

    result: MFDFAResult
    instrument: str
    series: pd.Series | None = None  # Szereg wejściowy (log-zwroty), jeśli dostępny


_REGISTRY: dict[str, Panel] = {}
_discovered = False


def register_panel(
    key: str,
    title: str,
    group: str,
    order: int = 100,
    default: bool = True,
    description: str = "",
) -> Callable[[DrawFn], DrawFn]:
    """Dekorator rejestrujący funkcję rysującą jako panel do wyboru w aplikacji."""

    def decorator(fn: DrawFn) -> DrawFn:
        existing = _REGISTRY.get(key)
        same_fn = existing is not None and (
            existing.draw.__module__ == fn.__module__ and existing.draw.__qualname__ == fn.__qualname__
        )
        if existing is not None and not same_fn:
            raise ValueError(
                f"Panel o kluczu '{key}' jest już zarejestrowany ({existing.draw.__module__})."
            )
        _REGISTRY[key] = Panel(key, title, group, fn, order, default, description)
        return fn

    return decorator


def discover_panels(force: bool = False) -> None:
    """Importuje wszystkie moduły z pakietu paneli (pomija pliki zaczynające się od ``_``)."""
    global _discovered
    if _discovered and not force:
        return
    package = importlib.import_module(PANELS_PACKAGE)
    for mod in pkgutil.iter_modules(package.__path__):
        if not mod.name.startswith("_"):
            importlib.import_module(f"{PANELS_PACKAGE}.{mod.name}")
    _discovered = True


def get_panels(group: str) -> list[Panel]:
    """Zwraca panele danej grupy posortowane według ``order``, a potem tytułu."""
    discover_panels()
    return sorted(
        (p for p in _REGISTRY.values() if p.group == group),
        key=lambda p: (p.order, p.title),
    )


def get_panel(key: str) -> Panel:
    discover_panels()
    return _REGISTRY[key]
