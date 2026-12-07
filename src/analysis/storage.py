from pathlib import Path
from typing import Callable
import numpy as np
import pandas as pd
from src.config import ANALYTICS_DIR
from src.analysis.MFDFA import MFDFAResult, run_rolling_mfdfa


def _rolling_cache_path(symbol: str, window_size: int, step_size: int, deg: int) -> Path:
    return ANALYTICS_DIR / f"{symbol.upper()}_rolling_w{window_size}_s{step_size}_d{deg}.parquet"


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
) -> pd.DataFrame:
    """
    Zwraca wyniki Rolling MF-DFA z cache w analytics/ lub oblicza je i zapisuje.
    """
    ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _rolling_cache_path(symbol, window_size, step_size, deg)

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
    )
    df_result.to_parquet(cache_path, engine="pyarrow")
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
        )