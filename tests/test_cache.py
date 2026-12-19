import numpy as np
import pandas as pd
import pytest

import src.analysis.cache as cache
from src.analysis.mfdfa import run_mfdfa
from src.analysis.synthetic import generate_fgn


@pytest.fixture(scope="module")
def fgn():
    return generate_fgn(2048, hurst=0.7, seed=3)


def test_save_and_load_mfdfa_result(tmp_path, monkeypatch):
    """Sprawdza, czy zapis i odczyt .npz zachowuje wszystkie pola MFDFAResult."""
    monkeypatch.setattr(cache, "ANALYTICS_DIR", tmp_path)

    data = generate_fgn(n=1024, hurst=0.65, seed=42)
    original = run_mfdfa(data, q_values=[-2.0, 0.0, 2.0], deg=1)

    cache.save_mfdfa_result(original, name="unit_test")
    loaded = cache.load_mfdfa_result(name="unit_test")

    assert np.allclose(original.hq, loaded.hq)
    assert np.allclose(original.r2, loaded.r2)
    assert np.isclose(original.delta_alpha, loaded.delta_alpha)
    assert np.isclose(original.asymmetry, loaded.asymmetry)


def test_rolling_cache_avoids_recomputation(tmp_path, monkeypatch):
    """Drugie wywołanie z tymi samymi danymi i parametrami wczytuje wynik z dysku."""
    monkeypatch.setattr(cache, "ANALYTICS_DIR", tmp_path)

    dates = pd.date_range("2022-01-01", periods=200, freq="D")
    series = pd.Series(generate_fgn(200, hurst=0.5, seed=1), index=dates)
    df1 = cache.get_or_compute_rolling_mfdfa("IBM", series, window_size=100, step_size=50, deg=1)

    def _fail(*args, **kwargs):
        raise AssertionError("Wynik powinien pochodzić z cache")

    monkeypatch.setattr(cache, "run_rolling_mfdfa", _fail)
    df2 = cache.get_or_compute_rolling_mfdfa("IBM", series, window_size=100, step_size=50, deg=1)
    pd.testing.assert_frame_equal(df1, df2)


def test_rolling_cache_separates_different_data_and_dates(tmp_path, monkeypatch):
    """Inne dane (np. inny seed) albo inny zakres dat nie mogą zwrócić starego wyniku."""
    monkeypatch.setattr(cache, "ANALYTICS_DIR", tmp_path)

    dates = pd.date_range("2022-01-01", periods=200, freq="D")
    s1 = pd.Series(generate_fgn(200, hurst=0.5, seed=1), index=dates)
    s2 = pd.Series(generate_fgn(200, hurst=0.8, seed=2), index=dates)
    df1 = cache.get_or_compute_rolling_mfdfa("IBM", s1, window_size=100, step_size=50, deg=1)
    df2 = cache.get_or_compute_rolling_mfdfa("IBM", s2, window_size=100, step_size=50, deg=1)
    df3 = cache.get_or_compute_rolling_mfdfa("IBM", s1.iloc[20:], window_size=100, step_size=50, deg=1)

    assert not df1.equals(df2)
    assert len(list(tmp_path.glob("*.parquet"))) == 3
    assert df3.index.min() > df1.index.min()


def test_rolling_cache_file_name_and_metadata(tmp_path, monkeypatch):
    """Nazwa pliku jest czytelna, a obok leży .json z pełnymi parametrami."""
    import json

    monkeypatch.setattr(cache, "ANALYTICS_DIR", tmp_path)
    dates = pd.date_range("2022-01-01", periods=200, freq="D")
    series = pd.Series(generate_fgn(200, hurst=0.5, seed=1), index=dates)
    cache.get_or_compute_rolling_mfdfa("IBM", series, window_size=100, step_size=50, deg=1)

    (parquet,) = tmp_path.glob("*.parquet")
    assert parquet.name.startswith("IBM_rolling_2022-01-01_2022-07-19_win-100_step-50_deg-1_")
    meta = json.loads(parquet.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["window"] == 100 and meta["n"] == 200 and meta["start"] == "2022-01-01"
    assert meta["q_values"] == [2.0]


def test_rolling_cache_force_recompute_overwrites(tmp_path, monkeypatch):
    """Sprawdza, czy force_recompute=True przelicza i nadpisuje stary cache."""
    monkeypatch.setattr(cache, "ANALYTICS_DIR", tmp_path)

    dates = pd.date_range("2022-01-01", periods=200, freq="D")
    s1 = pd.Series(generate_fgn(200, hurst=0.3, seed=1), index=dates)
    s2 = pd.Series(generate_fgn(200, hurst=0.8, seed=2), index=dates)

    df1 = cache.get_or_compute_rolling_mfdfa("IBM", s1, window_size=100, step_size=50, deg=1)
    df2 = cache.get_or_compute_rolling_mfdfa(
        "IBM", s2, window_size=100, step_size=50, deg=1, force_recompute=True
    )

    assert not df1.equals(df2)


def test_load_mfdfa_result_raises_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ANALYTICS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        cache.load_mfdfa_result("nieistniejacy_plik")


def test_rolling_cache_key_includes_scales(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ANALYTICS_DIR", tmp_path)
    dates = pd.date_range("2022-01-01", periods=300, freq="D")
    series = pd.Series(generate_fgn(300, hurst=0.6, seed=2), index=dates)
    a = cache.get_or_compute_rolling_mfdfa("X", series, 150, 50, num_scales=20)
    b = cache.get_or_compute_rolling_mfdfa("X", series, 150, 50, num_scales=20, s_min=8, s_max=70)
    assert len(list(tmp_path.glob("*.parquet"))) == 2
    assert not a.equals(b)


def test_saved_result_keeps_fit_range(tmp_path, monkeypatch, fgn):
    monkeypatch.setattr(cache, "ANALYTICS_DIR", tmp_path)
    res = run_mfdfa(fgn, q_values=[-2.0, 2.0], num_scales=30, fit_s_min=20, fit_s_max=300)
    cache.save_mfdfa_result(res, "fit")
    loaded = cache.load_mfdfa_result("fit")
    assert loaded.fit_s_min == res.fit_s_min and loaded.fit_s_max == res.fit_s_max
