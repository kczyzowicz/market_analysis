import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

import src.data.store as store
from src.data.source_registry import SourceData


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(store, "PROCESSED_DIR", tmp_path / "processed")
    return tmp_path


def _data(start, periods, adjusted=True, raw=None):
    idx = pd.date_range(start, periods=periods, freq="D")
    prices = pd.DataFrame({"close": np.linspace(100, 110, periods)}, index=idx)
    return SourceData(prices=prices, adjusted=adjusted, raw=raw)


T = [dt.datetime(2026, 12, 19, 10, 0, s) for s in range(10)]


def test_first_download_creates_processed_and_archive(dirs):
    out = store.save_download("yfinance", "ibm", _data("2000-01-01", 50, raw={"a": 1}), now=T[0])
    assert out.replaced
    proc = store.processed_path("yfinance", "IBM")
    assert proc.name == "yfinance_IBM_daily.parquet"
    df = pd.read_parquet(proc)
    assert "log_return" in df.columns and np.isnan(df["log_return"].iloc[0])
    meta = store.read_meta(proc)
    assert meta["start"] == "2000-01-01" and meta["rows"] == 50 and meta["adjusted"] is True
    assert out.archive_path.name == "IBM_2026-12-19_100000.parquet"
    assert json.loads(out.archive_path.with_suffix(".json").read_text())["raw_response"] == {"a": 1}


def test_shorter_download_does_not_replace_but_is_archived(dirs):
    store.save_download("yfinance", "IBM", _data("2000-01-01", 500), now=T[0])
    out = store.save_download("yfinance", "IBM", _data("2001-01-01", 100), now=T[1])
    assert not out.replaced and "zaczynają się później" in out.reason
    assert store.read_meta(store.processed_path("yfinance", "IBM"))["rows"] == 500
    assert len(store.list_archive("yfinance", "IBM")) == 2


def test_unadjusted_does_not_replace_adjusted(dirs):
    store.save_download("yfinance", "IBM", _data("2000-01-01", 50, adjusted=True), now=T[0])
    out = store.save_download("yfinance", "IBM", _data("2000-01-01", 60, adjusted=False), now=T[1])
    assert not out.replaced and "nieskorygowane" in out.reason


def test_longer_download_replaces(dirs):
    store.save_download("yfinance", "IBM", _data("2000-01-01", 50), now=T[0])
    out = store.save_download("yfinance", "IBM", _data("2000-01-01", 80), now=T[1])
    assert out.replaced
    assert store.read_meta(store.processed_path("yfinance", "IBM"))["rows"] == 80


def test_promote_archive_overrides_guard(dirs):
    store.save_download("yfinance", "IBM", _data("2000-01-01", 500), now=T[0])
    out = store.save_download("yfinance", "IBM", _data("2001-01-01", 100), now=T[1])
    store.promote_archive(out.archive_path, "yfinance", "IBM")
    meta = store.read_meta(store.processed_path("yfinance", "IBM"))
    assert meta["rows"] == 100 and "raw_response" not in meta


def test_sources_and_symbols_are_separate(dirs):
    store.save_download("yfinance", "IBM", _data("2000-01-01", 50), now=T[0])
    store.save_download("alpha_vantage", "IBM", _data("2010-01-01", 20, adjusted=False), now=T[1])
    store.save_download("yfinance", "^GSPC", _data("1990-01-01", 30), now=T[2])
    assert store.read_meta(store.processed_path("yfinance", "IBM"))["rows"] == 50
    assert store.read_meta(store.processed_path("alpha_vantage", "IBM"))["rows"] == 20
    assert store.processed_path("yfinance", "^GSPC").name == "yfinance_GSPC_daily.parquet"
