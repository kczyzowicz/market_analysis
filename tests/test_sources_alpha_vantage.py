from unittest.mock import Mock

import numpy as np
import pytest

import src.data.sources.alpha_vantage as av


def _mock_get(payload, captured=None):
    def _get(url, params=None, timeout=None):
        if captured is not None:
            captured.update(params)
        resp = Mock()
        resp.json.return_value = payload
        resp.raise_for_status.return_value = None
        return resp
    return _get


PLAIN = {"Time Series (Daily)": {
    "2026-01-02": {"1. open": "101", "2. high": "111", "3. low": "100", "4. close": "110", "5. volume": "1500"},
    "2026-01-01": {"1. open": "100", "2. high": "105", "3. low": "99", "4. close": "100", "5. volume": "1200"},
}}
ADJ = {"Time Series (Daily)": {
    "2026-01-01": {"1. open": "100", "2. high": "110", "3. low": "90", "4. close": "100",
                   "5. adjusted close": "50", "6. volume": "10", "7. dividend amount": "0",
                   "8. split coefficient": "1"},
}}


def test_fetch_uses_full_history_and_plain_function(monkeypatch):
    monkeypatch.setenv(av.API_KEY_ENV, "k")
    params = {}
    monkeypatch.setattr(av.requests, "get", _mock_get(PLAIN, params))
    data = av.fetch_alpha_vantage("ibm")
    assert params["function"] == "TIME_SERIES_DAILY" and params["outputsize"] == "full"
    assert params["symbol"] == "IBM"
    assert data.adjusted is False and data.raw == PLAIN
    assert list(data.prices.columns) == ["open", "high", "low", "close", "volume"]


def test_adjusted_uses_adjusted_close_and_scales_ohlc(monkeypatch):
    monkeypatch.setenv(av.API_KEY_ENV, "k")
    params = {}
    monkeypatch.setattr(av.requests, "get", _mock_get(ADJ, params))
    data = av.fetch_alpha_vantage("IBM", full_history=False, adjusted=True)
    assert params["function"] == "TIME_SERIES_DAILY_ADJUSTED" and params["outputsize"] == "compact"
    row = data.prices.iloc[0]
    assert np.isclose(row["close"], 50) and np.isclose(row["open"], 50) and np.isclose(row["high"], 55)
    assert data.adjusted is True and data.notes  # notatka o skróconej historii


def test_missing_key(monkeypatch):
    monkeypatch.delenv(av.API_KEY_ENV, raising=False)
    with pytest.raises(ValueError, match="Brak klucza"):
        av.fetch_alpha_vantage("IBM")


@pytest.mark.parametrize("payload, exc", [
    ({"Information": "premium endpoint"}, RuntimeError),
    ({"Note": "rate limit"}, RuntimeError),
    ({"Error Message": "Invalid API call."}, ValueError),
    ({"Meta Data": {}}, KeyError),
])
def test_api_errors(monkeypatch, payload, exc):
    monkeypatch.setenv(av.API_KEY_ENV, "k")
    monkeypatch.setattr(av.requests, "get", _mock_get(payload))
    with pytest.raises(exc):
        av.fetch_alpha_vantage("IBM")
