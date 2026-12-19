import datetime as dt

import numpy as np
import pandas as pd

from src.naming import (
    clean_part,
    data_fingerprint,
    date_bounds,
    fgn_instrument_name,
    file_stem,
    format_value,
    params_hash,
)


def test_file_stem_follows_convention():
    stem = file_stem("IBM", "rolling", "2015-01-02", "2024-12-31", win=250, step=5, deg=1)
    assert stem == "IBM_rolling_2015-01-02_2024-12-31_win-250_step-5_deg-1"


def test_file_stem_skips_none_and_missing_dates():
    assert file_stem("IBM", "mfdfa", None, None, deg=1, fit=None) == "IBM_mfdfa_deg-1"


def test_format_value():
    assert format_value(0.70) == "0.7"
    assert format_value(250.0) == "250"
    assert format_value((20.0, 200.0)) == "20-200"
    assert format_value(dt.date(2020, 1, 2)) == "2020-01-02"


def test_clean_part_removes_separator_and_unsafe_chars():
    assert clean_part("a_b/c d") == "a-b-c-d"


def test_fgn_instrument_name_is_unique_per_series():
    assert fgn_instrument_name(0.7, 2048, 42) == "fgn-H0.70-N2048-seed42"
    assert fgn_instrument_name(0.7, 2048, 42) != fgn_instrument_name(0.7, 2048, 43)


def test_params_hash_ignores_key_order_and_detects_changes():
    a = params_hash({"x": 1, "y": [1.0, 2.0]})
    assert a == params_hash({"y": [1.0, 2.0], "x": 1})
    assert a != params_hash({"x": 2, "y": [1.0, 2.0]})
    assert len(a) == 6


def test_data_fingerprint():
    x = np.arange(10.0)
    assert data_fingerprint(x) == data_fingerprint(pd.Series(x))
    assert data_fingerprint(x) != data_fingerprint(x + 1e-12)


def test_date_bounds():
    idx = pd.date_range("2020-01-01", periods=3, freq="D")
    assert date_bounds(idx) == ("2020-01-01", "2020-01-03")
    assert date_bounds(pd.RangeIndex(3)) == (None, None)
