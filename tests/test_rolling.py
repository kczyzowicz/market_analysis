import numpy as np
import pandas as pd
import pytest

from src.analysis.rolling import run_rolling_mfdfa
from src.analysis.synthetic import generate_fgn


def test_rolling_mfdfa_output_shape_and_columns():
    """Sprawdza poprawność okna przesuwnego oraz wywoływanie progress_callback."""
    dates = pd.date_range("2020-01-01", periods=300, freq="D")
    series = pd.Series(generate_fgn(300, hurst=0.5, seed=10), index=dates)
    progress_calls = []

    df_res = run_rolling_mfdfa(
        data_series=series,
        window_size=100,
        step_size=50,
        deg=1,
        q_values=[-2.0, 2.0],
        progress_callback=progress_calls.append,
    )

    assert len(df_res) == 5  # okna startujące w 0, 50, 100, 150, 200
    assert {"hurst", "delta_alpha"}.issubset(df_res.columns)
    assert df_res.index.name == "date"
    assert np.isclose(progress_calls[-1], 1.0)


def test_rolling_mfdfa_raises_when_window_exceeds_data():
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    series = pd.Series(np.random.randn(50), index=dates)

    with pytest.raises(ValueError, match="Za mało danych"):
        run_rolling_mfdfa(series, window_size=100)


def test_rolling_respects_scale_range():
    dates = pd.date_range("2022-01-01", periods=400, freq="D")
    series = pd.Series(generate_fgn(400, hurst=0.6, seed=1), index=dates)
    df_auto = run_rolling_mfdfa(series, window_size=200, step_size=100)
    df_custom = run_rolling_mfdfa(series, window_size=200, step_size=100, num_scales=20, s_min=8, s_max=100)
    assert len(df_auto) == len(df_custom) > 0
    assert not np.allclose(df_auto["hurst"].values, df_custom["hurst"].values)
