import pandas as pd
import pytest

from src.data import source_registry
from src.data.source_registry import get_source, get_sources, normalize_prices, register_source


def test_sources_discovered_automatically():
    keys = {s.key for s in get_sources()}
    assert {"yfinance", "alpha_vantage"} <= keys


def test_unknown_source_raises():
    with pytest.raises(KeyError):
        get_source("nie_ma_takiego")


def test_duplicate_key_from_other_function_raises():
    with pytest.raises(ValueError):
        @register_source("yfinance", "Kolizja")
        def _other(symbol):
            pass


def test_new_source_registration():
    @register_source("_test_src", "Test")
    def _fetch(symbol):
        pass

    try:
        assert get_source("_test_src").name == "Test"
    finally:
        source_registry._REGISTRY.pop("_test_src")


def test_normalize_prices_tz_sort_duplicates_and_bad_rows():
    idx = pd.to_datetime(
        ["2024-01-03 00:00", "2024-01-01 00:00", "2024-01-02 00:00", "2024-01-02 00:00", "2024-01-04 00:00"]
    ).tz_localize("America/New_York")
    df = pd.DataFrame({"Close": [3.0, 1.0, 2.0, 2.5, 0.0], "Open": [1, 1, 1, 1, 1]}, index=idx)
    out = normalize_prices(df)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.tz is None and out.index.is_monotonic_increasing
    assert list(out["close"]) == [1.0, 2.5, 3.0]  # duplikat: ostatni wygrywa; cena 0 usunięta


def test_normalize_prices_requires_close_and_rows():
    with pytest.raises(ValueError):
        normalize_prices(pd.DataFrame({"open": [1.0]}, index=pd.to_datetime(["2024-01-01"])))
    with pytest.raises(ValueError):
        normalize_prices(pd.DataFrame({"close": [float("nan")]}, index=pd.to_datetime(["2024-01-01"])))
