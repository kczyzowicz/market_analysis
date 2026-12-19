"""Zapis wyników na dysk: cache Rolling DFA (.parquet + .json) i wyniki MF-DFA (.npz)."""

import datetime as dt
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.naming import data_fingerprint, date_bounds, file_stem, jsonable_params, params_hash
from src.paths import ANALYTICS_DIR
from src.analysis.mfdfa import MFDFAResult
from src.analysis.rolling import run_rolling_mfdfa


def rolling_cache_params(
    symbol: str,
    data_series: pd.Series,
    window_size: int,
    step_size: int,
    deg: int,
    q_values,
    num_scales: int,
    s_min: int | None,
    s_max: int | None,
) -> dict:
    """Komplet parametrów, od których zależy wynik Rolling DFA (klucz cache)."""
    clean = data_series.dropna()
    start, end = date_bounds(clean.index)
    return {
        "analysis": "rolling",
        "instrument": symbol,
        "start": start,
        "end": end,
        "n": len(clean),
        "data": data_fingerprint(clean.values),
        "window": int(window_size),
        "step": int(step_size),
        "deg": int(deg),
        "q_values": [float(q) for q in np.atleast_1d(q_values)],
        "num_scales": int(num_scales),
        "s_min": s_min,
        "s_max": s_max,
    }


def rolling_cache_path(params: dict) -> Path:
    """Czytelna nazwa (instrument, daty, okno, krok, stopień) + skrót kompletu parametrów."""
    stem = file_stem(
        params["instrument"], "rolling", params["start"], params["end"],
        win=params["window"], step=params["step"], deg=params["deg"],
    )
    return ANALYTICS_DIR / f"{stem}_{params_hash(params)}.parquet"


def get_or_compute_rolling_mfdfa(
    symbol: str,
    data_series: pd.Series,
    window_size: int,
    step_size: int = 1,
    deg: int = 1,
    q_values: np.ndarray | list[float] = (2.0,),
    num_scales: int = 30,
    force_recompute: bool = False,
    progress_callback: Callable[[float], None] | None = None,
    s_min: int | None = None,
    s_max: int | None = None,
) -> pd.DataFrame:
    """
    Zwraca wyniki Rolling MF-DFA z cache w analytics/ lub oblicza je i zapisuje.

    Klucz cache obejmuje instrument, zakres dat, odcisk danych i wszystkie parametry,
    więc zmiana któregokolwiek z nich liczy wynik od nowa. Obok pliku .parquet zapisywany
    jest plik .json z pełnymi parametrami.
    """
    ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
    params = rolling_cache_params(
        symbol, data_series, window_size, step_size, deg, q_values, num_scales, s_min, s_max
    )
    cache_path = rolling_cache_path(params)

    if cache_path.exists() and not force_recompute:
        return pd.read_parquet(cache_path)

    df_result = run_rolling_mfdfa(
        data_series=data_series,
        window_size=window_size,
        step_size=step_size,
        deg=deg,
        q_values=q_values,
        num_scales=num_scales,
        progress_callback=progress_callback,
        s_min=s_min,
        s_max=s_max,
    )
    df_result.to_parquet(cache_path, engine="pyarrow")
    meta = {**params, "created_at": dt.datetime.now().isoformat(timespec="seconds")}
    cache_path.with_suffix(".json").write_text(
        json.dumps(jsonable_params(meta), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return df_result


def save_mfdfa_result(result: MFDFAResult, name: str) -> Path:
    """
    Zapisuje obiekt MFDFAResult do skompresowanego pliku .npz w analytics/.
    """
    ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
    path = ANALYTICS_DIR / f"{name}_mfdfa.npz"
    np.savez_compressed(
        path,
        scales=result.scales,
        q_values=result.q_values,
        fluctuations=result.fluctuations,
        hq=result.hq,
        hq_err=result.hq_err,
        r2=result.r2,
        intercepts=result.intercepts,
        tau=result.tau,
        alpha=result.alpha,
        f_alpha=result.f_alpha,
        delta_alpha=np.array(result.delta_alpha),
        asymmetry=np.array(result.asymmetry),
        fit_s_min=np.array(result.fit_s_min),
        fit_s_max=np.array(result.fit_s_max),
    )
    return path


def load_mfdfa_result(name: str) -> MFDFAResult:
    """
    Wczytuje zapisany obiekt MFDFAResult z folderu analytics/.
    """
    path = ANALYTICS_DIR / f"{name}_mfdfa.npz"
    if not path.exists():
        raise FileNotFoundError(f"Brak zapisanej analizy: {path}")

    with np.load(path) as data:
        return MFDFAResult(
            scales=data["scales"],
            q_values=data["q_values"],
            fluctuations=data["fluctuations"],
            hq=data["hq"],
            hq_err=data["hq_err"],
            r2=data["r2"],
            intercepts=data["intercepts"],
            tau=data["tau"],
            alpha=data["alpha"],
            f_alpha=data["f_alpha"],
            delta_alpha=float(data["delta_alpha"]),
            asymmetry=float(data["asymmetry"]),
            # Starsze pliki nie mają zakresu dopasowania
            fit_s_min=float(data["fit_s_min"]) if "fit_s_min" in data.files else float("nan"),
            fit_s_max=float(data["fit_s_max"]) if "fit_s_max" in data.files else float("nan"),
        )