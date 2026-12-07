import numpy as np
import pandas as pd
import pytest
from src.analysis.MFDFA import run_mfdfa, run_rolling_mfdfa, run_shuffling_test
from src.analysis.synthetic import generate_fbm, generate_fgn


@pytest.mark.parametrize("expected_h", [0.3, 0.5, 0.75])
def test_mfdfa_recovers_hurst_and_high_r2(expected_h):
    """Sprawdza poprawność wyznaczania h(2) oraz R^2 na syntetycznym fGn."""
    data = generate_fgn(n=4096, hurst=expected_h, seed=42)
    res = run_mfdfa(data, q_values=[-2.0, 0.0, 2.0], deg=1)

    idx_q2 = int(np.where(np.isclose(res.q_values, 2.0))[0][0])
    assert np.isclose(res.hq[idx_q2], expected_h, atol=0.05)
    assert np.all(res.r2 > 0.97)
    assert -1.0 <= res.asymmetry <= 1.0


def test_mfdfa_monofractal_has_narrow_spectrum():
    """Dla monofraktalnego szumu fGn szerokość spektrum delta_alpha powinna być mała."""
    data = generate_fgn(n=4096, hurst=0.5, seed=123)
    res = run_mfdfa(data, q_values=np.linspace(-3, 3, 13), deg=1)

    assert res.delta_alpha < 0.25
    assert np.all(np.isfinite(res.fluctuations))


def test_mfdfa_handles_q_zero_and_nans():
    """Weryfikuje obsługę q=0 oraz filtrowanie wartości NaN i inf."""
    data = generate_fgn(n=1024, hurst=0.6, seed=7)
    data[15] = np.nan
    data[500] = np.inf

    res = run_mfdfa(data, q_values=[-1.0, 0.0, 1.0], deg=2)
    assert np.all(np.isfinite(res.hq))
    assert np.all(np.isfinite(res.r2))


def test_mfdfa_raises_on_short_series():
    """Zbyt krótki szereg musi rzucić ValueError."""
    with pytest.raises(ValueError, match="Nieprawidłowy zakres skal"):
        run_mfdfa(np.array([1.0, 2.0, 3.0, 4.0]), deg=1)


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


def test_shuffling_test_destroys_temporal_correlations():
    """Po przetasowaniu skorelowanego fGn (H=0.8), h(2) surogatów powinno spaść w okolice 0.5."""
    data = generate_fgn(n=2048, hurst=0.8, seed=99)
    res = run_shuffling_test(data, n_surrogates=5, seed=42, q_values=[2.0], deg=1)

    assert res.original.hq[0] > 0.72
    assert np.isclose(res.hq_mean[0], 0.5, atol=0.08)


def test_synthetic_fbm_is_cumsum_of_fgn():
    """Weryfikuje poprawność generatora fBm i walidację parametru hurst."""
    fbm = generate_fbm(n=512, hurst=0.7, seed=42)
    fgn = generate_fgn(n=512, hurst=0.7, seed=42)
    assert np.allclose(fbm, np.cumsum(fgn))

    with pytest.raises(ValueError):
        generate_fgn(n=100, hurst=1.2)


def test_mfdfa_handles_constant_series_without_crash():
    """Szereg stały (zerowa wariancja) nie może powodować dzielenia przez zero."""
    constant_data = np.ones(512, dtype=np.float64)
    res = run_mfdfa(constant_data, q_values=[-2.0, 0.0, 2.0], deg=1)

    assert np.all(np.isnan(res.fluctuations))
    assert np.all(np.isnan(res.hq))


def test_shuffling_test_computes_full_spectrum():
    """Weryfikuje uśrednianie pełnego spektrum multifraktalnego dla wielu q."""
    data = generate_fgn(n=1024, hurst=0.7, seed=42)
    res = run_shuffling_test(data, n_surrogates=3, seed=1, q_values=[-2.0, 0.0, 2.0], deg=1)

    assert np.all(np.isfinite(res.alpha_mean))
    assert np.all(np.isfinite(res.f_alpha_mean))
    assert np.isfinite(res.delta_alpha_mean)
    assert np.isfinite(res.asymmetry_mean)


@pytest.mark.parametrize("deg", [2, 3])
def test_mfdfa_higher_degrees_and_custom_scales(deg):
    """Sprawdza działanie wyższych stopni wielomianu oraz ręcznych granic skal."""
    data = generate_fgn(n=2048, hurst=0.6, seed=42)
    res = run_mfdfa(data, q_values=[2.0], deg=deg, s_min=15, s_max=200, num_scales=20)

    assert res.scales[0] >= 15
    assert res.scales[-1] <= 200
    assert np.isclose(res.hq[0], 0.6, atol=0.08)


def test_rolling_mfdfa_raises_when_window_exceeds_data():
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    series = pd.Series(np.random.randn(50), index=dates)

    with pytest.raises(ValueError, match="Za mało danych"):
        run_rolling_mfdfa(series, window_size=100)