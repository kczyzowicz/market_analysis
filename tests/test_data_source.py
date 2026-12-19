import numpy as np
import pandas as pd
import pytest

import src.data.store as store
import src.ui.data_source as ds
from src.data.source_registry import DataSource, SourceData


@pytest.fixture
def fake_source(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(store, "PROCESSED_DIR", tmp_path / "processed")
    calls = {"n": 0, "periods": 50}

    def fetch(symbol, **options):
        calls["n"] += 1
        idx = pd.date_range("2000-01-01", periods=calls["periods"], freq="D")
        return SourceData(prices=pd.DataFrame({"close": np.full(len(idx), 100.0 * calls["n"])}, index=idx),
                          adjusted=True)

    monkeypatch.setattr(store, "get_source", lambda key: DataSource(key, "Fake", fetch))
    # unikalne nazwy archiwum przy szybkich wywołaniach
    times = iter(pd.date_range("2026-12-19 10:00", periods=20, freq="s").to_pydatetime())
    orig = store.save_download
    monkeypatch.setattr(store, "save_download", lambda *a, **k: orig(*a, now=next(times)))
    monkeypatch.setattr(ds, "download", store.download)
    return calls


def test_force_download_returns_fresh_data(fake_source):
    df1, meta1, out1 = ds.load_market_data("fake", "TEST")
    df2, _, out2 = ds.load_market_data("fake", "TEST")
    fake_source["periods"] = 60
    df3, meta3, out3 = ds.load_market_data("fake", "TEST", force_download=True)
    assert out1.replaced and out2 is None and out3.replaced
    assert df1["close"].iloc[0] == 100.0 and df2["close"].iloc[0] == 100.0
    assert df3["close"].iloc[0] == 200.0 and meta3["rows"] == 60
    assert fake_source["n"] == 2


def test_shorter_download_keeps_previous_data(fake_source):
    ds.load_market_data("fake", "TEST")
    fake_source["periods"] = 10
    df, meta, out = ds.load_market_data("fake", "TEST", force_download=True)
    assert not out.replaced and meta["rows"] == 50 and len(df) == 50
