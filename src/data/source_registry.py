"""Rejestr źródeł danych rynkowych z automatycznym wykrywaniem modułów.

Każdy plik ``*.py`` w ``src/data/sources/`` jest importowany automatycznie, a funkcje
oznaczone ``@register_source`` pojawiają się w wyborze źródła w panelu bocznym.
Nowe źródło = nowy plik; inne pliki nie wymagają zmian.

Funkcja pobierająca dostaje symbol i wartości opcji (checkboxów) źródła, a zwraca
``SourceData``: dzienne ceny w jednym formacie oraz informację, czy są skorygowane.

Przykład ``src/data/sources/moje_zrodlo.py``::

    from src.data.source_registry import SourceData, SourceOption, register_source

    @register_source(
        "moje", "Moje źródło", symbol_help="Np. ABC",
        options=[SourceOption("adjusted", "Ceny skorygowane", default=True)],
    )
    def fetch_moje(symbol: str, adjusted: bool) -> SourceData:
        df = ...  # DataFrame: indeks dat, kolumny open, high, low, close, volume
        return SourceData(prices=df, adjusted=adjusted)
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

SOURCES_PACKAGE = "src.data.sources"
PRICE_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class SourceOption:
    """Opcja źródła pokazywana w GUI jako checkbox i przekazywana do funkcji pobierającej."""

    key: str
    label: str
    default: bool = False
    help: str = ""


@dataclass
class SourceData:
    """Wynik pobierania: dzienne ceny w jednym formacie."""

    prices: pd.DataFrame            # indeks: daty (bez strefy czasowej), kolumny PRICE_COLUMNS
    adjusted: bool                  # czy ceny są skorygowane o splity i dywidendy
    raw: Any = None                 # surowa odpowiedź (np. JSON) do archiwum, jeśli jest
    notes: list[str] = field(default_factory=list)  # uwagi do pokazania użytkownikowi


@dataclass(frozen=True)
class DataSource:
    key: str
    name: str
    fetch: Callable[..., SourceData]
    symbol_help: str = ""
    default_symbol: str = ""
    options: tuple[SourceOption, ...] = ()
    description: str = ""
    order: int = 100


_REGISTRY: dict[str, DataSource] = {}
_discovered = False


def register_source(
    key: str,
    name: str,
    symbol_help: str = "",
    default_symbol: str = "",
    options: list[SourceOption] | tuple[SourceOption, ...] = (),
    description: str = "",
    order: int = 100,
) -> Callable[[Callable[..., SourceData]], Callable[..., SourceData]]:
    def decorator(fn: Callable[..., SourceData]) -> Callable[..., SourceData]:
        existing = _REGISTRY.get(key)
        if existing is not None and (existing.fetch.__module__, existing.fetch.__qualname__) != (
            fn.__module__, fn.__qualname__
        ):
            raise ValueError(f"Źródło '{key}' jest już zarejestrowane ({existing.fetch.__module__}).")
        _REGISTRY[key] = DataSource(key, name, fn, symbol_help, default_symbol, tuple(options), description, order)
        return fn

    return decorator


def discover_sources(force: bool = False) -> None:
    global _discovered
    if _discovered and not force:
        return
    package = importlib.import_module(SOURCES_PACKAGE)
    for mod in pkgutil.iter_modules(package.__path__):
        if not mod.name.startswith("_"):
            importlib.import_module(f"{SOURCES_PACKAGE}.{mod.name}")
    _discovered = True


def get_sources() -> list[DataSource]:
    discover_sources()
    return sorted(_REGISTRY.values(), key=lambda s: (s.order, s.name))


def get_source(key: str) -> DataSource:
    discover_sources()
    if key not in _REGISTRY:
        raise KeyError(f"Nieznane źródło danych: '{key}'. Dostępne: {', '.join(_REGISTRY)}")
    return _REGISTRY[key]


def normalize_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Wspólne czyszczenie: daty bez strefy czasowej, sortowanie, bez duplikatów i pustych cen."""
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    missing = [c for c in ("close",) if c not in out.columns]
    if missing:
        raise ValueError(f"Brak kolumn w danych: {missing}")
    for col in PRICE_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan")
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "date"
    out = out[list(PRICE_COLUMNS)].astype(float)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out[out["close"].notna() & (out["close"] > 0)]
    if out.empty:
        raise ValueError("Źródło nie zwróciło żadnych notowań.")
    return out
