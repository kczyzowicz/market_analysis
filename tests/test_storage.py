import numpy as np
import pandas as pd
import pytest
import src.analysis.storage as storage
from src.analysis.MFDFA import run_mfdfa
from src.analysis.synthetic import generate_fgn


def test_save_and_load_mfdfa_result(tmp_path, monkeypatch):
    """Sprawdza, czy zapis i odczyt .npz zachowuje wszystkie pola MFDFAResult."""
    monkeypatch.setattr(storage, "ANALYTICS_DIR", tmp_path)

    data = generate_fgn(n=1024, hurst=0.65, seed=42)
    original = run_mfdfa(data, q_values=[-2.0, 0.0, 2.0], deg=1)

    storage.save_mfdfa_result(original, name="unit_test")
    loaded = storage.load_mfdfa_result(name="unit_test")

    assert np.allclose(original.hq, loaded.hq)
    assert np.allclose(original.r2, loaded.r2)
    assert np.isclose(original.delta_alpha, loaded.delta_alpha)
    assert np.isclose(original.asymmetry, loaded.asymmetry)


def test_rolling_cache_avoids_recomputation(tmp_path, monkeypatch):
    """Sprawdza, czy drugie wywołanie wczytuje wynik z dysku zamiast liczyć od nowa."""
    monkeypatch.setattr(storage, "ANALYTICS_DIR", tmp_path)

    dates = pd.date_range("2022-01-01", periods=200, freq="D")
    series = pd.Series(generate_fgn(200, hurst=0.5, seed=1), index=dates)

    # Pierwsze wywołanie tworzy plik cache
    df1 = storage.get_or_compute_rolling_mfdfa("IBM", series, window_size=100, step_size=50, deg=1)

    # Drugie wywołanie z innymi danymi, ale tym samym kluczem cache -> musi zwrócić df1
    other_series = pd.Series(generate_fgn(200, hurst=0.8, seed=2), index=dates)
    df2 = storage.get_or_compute_rolling_mfdfa("IBM", other_series, window_size=100, step_size=50, deg=1)

    pd.testing.assert_frame_equal(df1, df2)



def test_rolling_cache_force_recompute_overwrites(tmp_path, monkeypatch):
    """Sprawdza, czy force_recompute=True przelicza i nadpisuje stary cache."""
    monkeypatch.setattr(storage, "ANALYTICS_DIR", tmp_path)

    dates = pd.date_range("2022-01-01", periods=200, freq="D")
    s1 = pd.Series(generate_fgn(200, hurst=0.3, seed=1), index=dates)
    s2 = pd.Series(generate_fgn(200, hurst=0.8, seed=2), index=dates)

    df1 = storage.get_or_compute_rolling_mfdfa("IBM", s1, window_size=100, step_size=50, deg=1)
    df2 = storage.get_or_compute_rolling_mfdfa(
        "IBM", s2, window_size=100, step_size=50, deg=1, force_recompute=True
    )

    assert not df1.equals(df2)


def test_load_mfdfa_result_raises_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ANALYTICS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        storage.load_mfdfa_result("nieistniejacy_plik")