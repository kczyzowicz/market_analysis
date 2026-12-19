import datetime as dt
import json
import sys
import types

import pytest

from src.data.sources.dukascopy import fetch_dukascopy, resolve_instrument

CATALOG = {
    "EUR-USD": {"name": "EUR/USD", "code": "EUR-USD", "description": "Euro vs US Dollar", "platformGroupId": "FX_MAJOR"},
    "IBM.US-USD": {"name": "IBM.US/USD", "code": "IBM.US-USD", "description": "IBM", "platformGroupId": "STK_CASH"},
    "USA500.IDX-USD": {"name": "USA500.IDX/USD", "code": "USA500.IDX-USD", "description": "S&P 500",
                       "platformGroupId": "IDX_CASH"},
}


@pytest.mark.parametrize("text, code", [
    ("EUR-USD", "EUR-USD"), ("eurusd", "EUR-USD"), ("EUR/USD", "EUR-USD"),
    ("ibm.us-usd", "IBM.US-USD"), ("USA500.IDX/USD", "USA500.IDX-USD"),
])
def test_resolve_instrument(text, code):
    assert resolve_instrument(text, CATALOG)[0] == code


def test_resolve_unknown_gives_hint():
    with pytest.raises(ValueError, match="Podobne: EUR-USD"):
        resolve_instrument("EURXYZ", CATALOG)


def _fake_duka(monkeypatch, calls):
    class Candle:
        def __init__(self, day, close, volume=1.0):
            self.timestamp = dt.datetime(2024, 1, day, tzinfo=dt.timezone.utc)
            self.open = self.high = self.low = self.close = close
            self.volume = volume

    def fetch_candles(**kwargs):
        calls.update(kwargs)
        return [Candle(1, 1.10), Candle(2, 1.11), Candle(6, 1.11, volume=0.0), Candle(3, 1.12)]

    mod = types.SimpleNamespace(
        fetch_candles=fetch_candles,
        TimeUnit=types.SimpleNamespace(DAY="day"),
        OfferSide=types.SimpleNamespace(BID="bid", ASK="ask"),
    )
    monkeypatch.setitem(sys.modules, "dukascopy_python", mod)
    monkeypatch.setitem(sys.modules, "dukascopy_python.instruments",
                        types.SimpleNamespace(INSTRUMENT_CODE_TO_DATA=CATALOG))


def test_fetch_daily_bid_candles_without_empty_days(monkeypatch):
    calls = {}
    _fake_duka(monkeypatch, calls)
    data = fetch_dukascopy("eurusd")
    assert calls["instrument"] == "EUR-USD" and calls["time_unit"] == "day" and calls["offer_side"] == "bid"
    assert calls["interval"] == 1 and calls["start"].year == 2000
    assert len(data.prices) == 3  # świeca z zerowym wolumenem usunięta
    assert data.adjusted is True and any("nie dotyczy" in n for n in data.notes)


def test_stock_cfd_marked_unadjusted_and_ask_side(monkeypatch):
    calls = {}
    _fake_duka(monkeypatch, calls)
    data = fetch_dukascopy("IBM.US-USD", ask_side=True)
    assert calls["offer_side"] == "ask"
    assert data.adjusted is False


def test_drop_non_trading_days_when_no_volume_reported():
    import pandas as pd
    from src.data.sources.dukascopy import drop_non_trading_days

    idx = pd.date_range("2024-01-05", periods=4, freq="D")  # pt, sob, nd, pon
    df = pd.DataFrame({"close": [1.0, 1.0, 1.0, 1.1], "volume": [0.0] * 4}, index=idx)
    assert list(drop_non_trading_days(df).index.day_of_week) == [4, 0]


class _HttpError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}")


def test_falls_back_to_second_server_on_server_errors_and_reports_both():
    from src.data.sources.dukascopy import fetch_with_fallback

    versions = []

    def fetch_candles(version, **kw):
        versions.append(version)
        if version == 2:
            raise _HttpError(403)
        return ["ok"]

    assert fetch_with_fallback(types.SimpleNamespace(fetch_candles=fetch_candles), instrument="X") == ["ok"]
    assert versions == [2, 1]

    def always_fail(version, **kw):
        if version == 2:
            raise _HttpError(429)
        raise json.JSONDecodeError("Expecting value", "<html>blocked</html>", 0)

    with pytest.raises(RuntimeError, match="v2.*429.*v1.*JSONDecodeError"):
        fetch_with_fallback(types.SimpleNamespace(fetch_candles=always_fail), instrument="X")


@pytest.mark.parametrize("error", [ValueError("Unsupported time unit"), TypeError("bad arg"), _HttpError(400)])
def test_other_errors_raise_immediately_without_second_server(error):
    from src.data.sources.dukascopy import fetch_with_fallback

    versions = []

    def fetch_candles(version, **kw):
        versions.append(version)
        raise error

    with pytest.raises(type(error)):
        fetch_with_fallback(types.SimpleNamespace(fetch_candles=fetch_candles), instrument="X")
    assert versions == [2]


def test_network_errors_trigger_fallback():
    import requests

    from src.data.sources.dukascopy import is_server_problem

    assert is_server_problem(requests.exceptions.ConnectTimeout("t"))
    assert is_server_problem(requests.exceptions.ConnectionError("c"))
    assert is_server_problem(_HttpError(503))
    assert not is_server_problem(KeyError("x"))


def test_unknown_symbol_fails_before_any_request():
    from src.data.sources.dukascopy import resolve_instrument

    with pytest.raises(ValueError):
        resolve_instrument("EURUSX", CATALOG)
