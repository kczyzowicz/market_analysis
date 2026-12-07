import json
from unittest.mock import Mock
import pytest
import src.downloaders.fetch_data as fetcher


def _mock_response(payload: dict) -> Mock:
    resp = Mock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_fetch_daily_data_saves_json(tmp_path, monkeypatch):
    """Sprawdza poprawny zapis odpowiedzi API do pliku JSON w raw/."""
    monkeypatch.setenv("ALPHA_VANTAGE_KEY_FREE", "fake_key")
    monkeypatch.setattr(fetcher, "RAW_DIR", tmp_path)

    payload = {"Time Series (Daily)": {"2026-01-01": {"1. open": "100.0"}}}
    monkeypatch.setattr(fetcher.requests, "get", lambda *args, **kwargs: _mock_response(payload))

    saved_path = fetcher.fetch_daily_data("ibm")
    assert saved_path == tmp_path / "IBM_daily.json"
    assert json.loads(saved_path.read_text(encoding="utf-8")) == payload


def test_fetch_daily_data_raises_on_missing_api_key(monkeypatch):
    monkeypatch.delenv("ALPHA_VANTAGE_KEY_FREE", raising=False)
    with pytest.raises(ValueError, match="API key not found"):
        fetcher.fetch_daily_data("IBM")


def test_fetch_daily_data_raises_on_api_limit(monkeypatch):
    monkeypatch.setenv("ALPHA_VANTAGE_KEY_FREE", "fake_key")
    payload = {"Information": "Thank you for using Alpha Vantage! Our standard API rate limit..."}
    monkeypatch.setattr(fetcher.requests, "get", lambda *args, **kwargs: _mock_response(payload))

    with pytest.raises(RuntimeError, match="Limit API"):
        fetcher.fetch_daily_data("IBM")


def test_fetch_daily_data_raises_on_api_error_message(monkeypatch):
    monkeypatch.setenv("ALPHA_VANTAGE_KEY_FREE", "fake_key")
    payload = {"Error Message": "Invalid API call."}
    monkeypatch.setattr(fetcher.requests, "get", lambda *args, **kwargs: _mock_response(payload))

    with pytest.raises(ValueError, match="Error API"):
        fetcher.fetch_daily_data("INVALID_TICKER")