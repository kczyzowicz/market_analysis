"""MF-DFA w oknie przesuwnym (Rolling DFA): kroczący wykładnik Hursta h(2)."""

from typing import Callable

import numpy as np
import pandas as pd

from src.analysis.mfdfa import run_mfdfa


def run_rolling_mfdfa(
    data_series: pd.Series,
    window_size: int,
    step_size: int = 1,
    deg: int = 1,
    q_values: np.ndarray | list[float] = (2.0,),
    num_scales: int = 30,
    progress_callback: Callable[[float], None] | None = None,
    s_min: int | None = None,
    s_max: int | None = None,
) -> pd.DataFrame:
    """
    Wykonuje analizę (MF-)DFA w oknie przesuwnym.
    ``s_min``/``s_max``: zakres skal w każdym oknie (domyślnie jak w ``run_mfdfa``).
    Zwraca DataFrame z kolumnami 'hurst' (h(2)) oraz 'delta_alpha' (jeśli len(q) > 1).
    """
    clean_series = data_series.dropna()
    values = clean_series.values
    index = clean_series.index
    N = len(values)

    if N < window_size:
        raise ValueError(f"Za mało danych ({N}) dla okna o rozmiarze {window_size}.")

    q_arr = np.asarray(q_values, dtype=np.float64)
    if 2.0 not in q_arr:
        q_arr = np.sort(np.append(q_arr, 2.0))
    idx_q2 = int(np.where(np.isclose(q_arr, 2.0))[0][0])

    starts = range(0, N - window_size + 1, step_size)
    total_steps = len(starts)
    results = []

    for step_idx, i in enumerate(starts):
        window_data = values[i : i + window_size]
        end_date = index[i + window_size - 1]

        try:
            res = run_mfdfa(
                window_data, q_values=q_arr, deg=deg, num_scales=num_scales, s_min=s_min, s_max=s_max
            )
            row = {"date": end_date, "hurst": float(res.hq[idx_q2])}
            if len(q_arr) > 1:
                row["delta_alpha"] = res.delta_alpha
            results.append(row)
        except ValueError:
            continue

        if progress_callback:
            progress_callback((step_idx + 1) / total_steps)

    return pd.DataFrame(results).set_index("date")
