import sys
import types

import pandas as pd
import pytest

from src.data.sources.yahoo_finance import fetch_yfinance


def _fake_yf(monkeypatch, df, calls):
    class Ticker:
        def __init__(self, symbol):
            calls["symbol"] = symbol

        def history(self, **kwargs):
            calls.update(kwargs)
            return df

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=Ticker))


def test_fetch_requests_max_history_adjusted(monkeypatch):
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="America/New_York")
    df = pd.DataFrame({"Open": [1.0, 2, 3], "High": [1.0, 2, 3], "Low": [1.0, 2, 3],
                       "Close": [1.0, 2, 3], "Volume": [10, 20, 30]}, index=idx)
    calls = {}
    _fake_yf(monkeypatch, df, calls)
    data = fetch_yfinance("^GSPC")
    assert calls["symbol"] == "^GSPC" and calls["period"] == "max" and calls["interval"] == "1d"
    assert calls["auto_adjust"] is True
    assert data.adjusted is True and len(data.prices) == 3


def test_unadjusted_option(monkeypatch):
    calls = {}
    _fake_yf(monkeypatch, pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2024-01-01"])), calls)
    assert fetch_yfinance("IBM", adjusted=False).adjusted is False
    assert calls["auto_adjust"] is False


def test_empty_response_raises(monkeypatch):
    _fake_yf(monkeypatch, pd.DataFrame(), {})
    with pytest.raises(ValueError, match="nie zwróciło"):
        fetch_yfinance("XXXX")
