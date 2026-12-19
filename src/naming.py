"""Jedna konwencja nazw plików wynikowych (cache, eksporty wykresów, ustawienia).

Wzór: ``{instrument}_{analiza}_{od}_{do}_{param-wartość}..._{skrót}.{ext}``

- części rozdziela ``_``, nazwę parametru od wartości ``-`` (np. ``win-250``),
- daty w formacie ISO (``2020-01-01``),
- pełne nazwy parametrów zamiast jednoliterowych skrótów,
- ``skrót`` (opcjonalny) to kilka znaków liczonych z kompletu parametrów i danych;
  pełne parametry leżą obok w pliku ``.json`` o tej samej nazwie.

Przykład: ``IBM_rolling_2015-01-02_2024-12-31_win-250_step-5_deg-1_3f9a2c.parquet``
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from typing import Any

import numpy as np
import pandas as pd

_UNSAFE = re.compile(r"[^0-9A-Za-z.\-]+")


def clean_part(text: str) -> str:
    """Usuwa z fragmentu nazwy znaki niebezpieczne w nazwach plików (w tym ``_``)."""
    return _UNSAFE.sub("-", str(text)).strip("-") or "x"


def format_value(value: Any) -> str:
    """Zwięzły zapis wartości parametru: 0.70 -> 0.7, 250.0 -> 250, (20, 200) -> 20-200."""
    if isinstance(value, (tuple, list)):
        return "-".join(format_value(v) for v in value)
    if isinstance(value, (float, np.floating)):
        return f"{float(value):g}"
    if isinstance(value, (dt.date, pd.Timestamp)):
        return f"{value:%Y-%m-%d}"
    return clean_part(value)


def fgn_instrument_name(hurst: float, n: int, seed: int) -> str:
    """Nazwa syntetycznego szeregu fGn: wszystko, co go jednoznacznie wyznacza."""
    return f"fgn-H{hurst:.2f}-N{int(n)}-seed{int(seed)}"


def date_bounds(index: pd.Index) -> tuple[str, str] | tuple[None, None]:
    if len(index) == 0 or not isinstance(index, pd.DatetimeIndex):
        return None, None
    return f"{index.min():%Y-%m-%d}", f"{index.max():%Y-%m-%d}"


def file_stem(
    instrument: str,
    analysis: str,
    start: str | dt.date | None = None,
    end: str | dt.date | None = None,
    **params: Any,
) -> str:
    """Nazwa pliku bez rozszerzenia. Parametry z wartością None są pomijane, kolejność jak w wywołaniu."""
    parts = [clean_part(instrument), clean_part(analysis)]
    if start is not None and end is not None:
        parts += [format_value(start), format_value(end)]
    parts += [f"{clean_part(k)}-{format_value(v)}" for k, v in params.items() if v is not None]
    return "_".join(parts)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [float(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (dt.date, pd.Timestamp)):
        return value.isoformat()
    return value


def jsonable_params(params: dict[str, Any]) -> dict[str, Any]:
    return {k: _jsonable(v) for k, v in params.items()}


def params_hash(params: dict[str, Any], length: int = 6) -> str:
    """Krótki, stabilny skrót kompletu parametrów (niezależny od kolejności kluczy)."""
    text = json.dumps(jsonable_params(params), sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def data_fingerprint(values: np.ndarray | pd.Series, length: int = 12) -> str:
    """Odcisk danych: ten sam szereg daje ten sam odcisk, inny szereg (np. inny seed) — inny."""
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    return hashlib.sha1(arr.tobytes()).hexdigest()[:length]
