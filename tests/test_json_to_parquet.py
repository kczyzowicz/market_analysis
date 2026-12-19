import json
import numpy as np
import pandas as pd
import pytest
import src.processing.json_to_parquet as proc


def test_process_json_to_parquet_cleans_and_sorts(tmp_path, monkeypatch):
    """Sprawdza czyszczenie nazw kolumn, sortowanie dat i liczenie log_return."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()

    monkeypatch.setattr(proc, "RAW_DIR", raw_dir)
    monkeypatch.setattr(proc, "PROCESSED_DIR", processed_dir)

    sample_json = {
        "Time Series (Daily)": {
            "2026-01-03": {"1. open": "110.0", "2. high": "115.0", "3. low": "109.0", "4. close": "112.0", "5. volume": "1000"},
            "2026-01-01": {"1. open": "100.0", "2. high": "105.0", "3. low": "99.0", "4. close": "100.0", "5. volume": "1200"},
            "2026-01-02": {"1. open": "101.0", "2. high": "111.0", "3. low": "100.0", "4. close": "110.0", "5. volume": "1500"},
        }
    }
    (raw_dir / "TEST_daily.json").write_text(json.dumps(sample_json), encoding="utf-8")

    output_path = proc.process_json_to_parquet("test")
    assert output_path.exists()

    df = pd.read_parquet(output_path)
    assert list(df.columns) == ["open", "high", "low", "close", "volume", "log_return"]
    assert df.index.is_monotonic_increasing
    assert pd.isna(df["log_return"].iloc[0])
    assert np.isclose(df["log_return"].iloc[1], np.log(110.0 / 100.0))


def test_process_json_raises_when_file_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(proc, "RAW_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        proc.process_json_to_parquet("NIEISTNIEJE")


def test_process_json_raises_on_invalid_structure(tmp_path, monkeypatch):
    """Uszkodzony JSON bez klucza 'Time Series (Daily)' musi rzucić ValueError."""
    monkeypatch.setattr(proc, "RAW_DIR", tmp_path)
    (tmp_path / "BAD_daily.json").write_text(json.dumps({"Meta Data": {}}), encoding="utf-8")

    with pytest.raises(ValueError, match="Time Series"):
        proc.process_json_to_parquet("BAD")