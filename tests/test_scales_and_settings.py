import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

import src.analysis.storage as storage
from src.analysis.MFDFA import make_scales, run_mfdfa, run_rolling_mfdfa
from src.analysis.synthetic import generate_fgn
from src.ui.settings import apply_settings, collect_settings, settings_to_json


@pytest.fixture(scope="module")
def fgn():
    return generate_fgn(2048, hurst=0.7, seed=3)


# --- Zakres skal i dopasowania -------------------------------------------------

def test_make_scales_unique_sorted_and_within_bounds():
    s = make_scales(10, 500, 40)
    assert s[0] == 10 and 499 <= s[-1] <= 500  # obcięcie do int, jak dotąd w run_mfdfa
    assert np.all(np.diff(s) > 0)


def test_default_fit_uses_all_scales(fgn):
    res = run_mfdfa(fgn, q_values=[2.0], num_scales=20)
    assert res.fit_mask.all()
    assert res.fit_s_min == res.scales[0] and res.fit_s_max == res.scales[-1]


def test_fit_range_restricts_regression(fgn):
    res = run_mfdfa(fgn, q_values=[2.0], num_scales=40, s_min=10, s_max=512, fit_s_min=20, fit_s_max=200)
    mask = res.fit_mask
    assert 0 < mask.sum() < len(res.scales)
    assert res.scales[mask].min() >= 20 and res.scales[mask].max() <= 200
    # h(2) musi odpowiadać regresji tylko na skalach z zakresu
    slope = np.polyfit(np.log10(res.scales[mask]), np.log10(res.fluctuations[0, mask]), 1)[0]
    assert np.isclose(res.hq[0], slope)


def test_s_min_s_max_define_computed_scales(fgn):
    res = run_mfdfa(fgn, q_values=[2.0], num_scales=15, s_min=16, s_max=256)
    assert res.scales[0] == 16 and res.scales[-1] == 256


@pytest.mark.parametrize("lo, hi", [(200, 100), (100, 101)])
def test_invalid_or_too_narrow_fit_range_raises(fgn, lo, hi):
    with pytest.raises(ValueError):
        run_mfdfa(fgn, q_values=[2.0], num_scales=20, fit_s_min=lo, fit_s_max=hi)


def test_rolling_respects_scale_range():
    dates = pd.date_range("2022-01-01", periods=400, freq="D")
    series = pd.Series(generate_fgn(400, hurst=0.6, seed=1), index=dates)
    df_auto = run_rolling_mfdfa(series, window_size=200, step_size=100)
    df_custom = run_rolling_mfdfa(series, window_size=200, step_size=100, num_scales=20, s_min=8, s_max=100)
    assert len(df_auto) == len(df_custom) > 0
    assert not np.allclose(df_auto["hurst"].values, df_custom["hurst"].values)


def test_rolling_cache_key_includes_scales(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "ANALYTICS_DIR", tmp_path)
    dates = pd.date_range("2022-01-01", periods=300, freq="D")
    series = pd.Series(generate_fgn(300, hurst=0.6, seed=2), index=dates)
    a = storage.get_or_compute_rolling_mfdfa("X", series, 150, 50, num_scales=20)
    b = storage.get_or_compute_rolling_mfdfa("X", series, 150, 50, num_scales=20, s_min=8, s_max=70)
    assert len(list(tmp_path.glob("*.parquet"))) == 2
    assert not a.equals(b)


def test_saved_result_keeps_fit_range(tmp_path, monkeypatch, fgn):
    monkeypatch.setattr(storage, "ANALYTICS_DIR", tmp_path)
    res = run_mfdfa(fgn, q_values=[-2.0, 2.0], num_scales=30, fit_s_min=20, fit_s_max=300)
    storage.save_mfdfa_result(res, "fit")
    loaded = storage.load_mfdfa_result("fit")
    assert loaded.fit_s_min == res.fit_s_min and loaded.fit_s_max == res.fit_s_max


# --- Zapis i wczytanie ustawień --------------------------------------------------

def _example_state():
    return {
        "source_mode": "Syntetyczny fGn (benchmark)",
        "date_range": (dt.date(2020, 1, 1), dt.date(2021, 6, 30)),
        "deg_sld": 2, "deg_num": 2,
        "fit_custom": True, "fit_s_min": 20, "fit_s_max": 300,
        "mfdfa_ncols": 3, "mfdfa_markersize": 7.5,
        "mfdfa_panel_order": ["mfdfa_hq", "mfdfa_fluctuations"],
        "mfdfa_show_mfdfa_r2": True,
        # Nie mogą trafić do pliku: przyciski i wyniki obliczeń
        "mfdfa_up_mfdfa_hq": False, "mfdfa_download": False, "mfdfa_all": False,
        "rolling_result": {"df": object()},
    }


def test_collect_settings_skips_buttons_and_results():
    out = collect_settings(_example_state())
    assert out["deg"] == 2
    assert out["date_range"] == ["2020-01-01", "2021-06-30"]
    assert "mfdfa_up_mfdfa_hq" not in out and "mfdfa_download" not in out and "mfdfa_all" not in out
    assert "rolling_result" not in out and "deg_sld" not in out


def test_settings_roundtrip():
    text = settings_to_json(_example_state())
    state: dict = {}
    applied, skipped = apply_settings(state, text)
    assert skipped == []
    assert state["deg_sld"] == state["deg_num"] == 2
    assert state["date_range"] == (dt.date(2020, 1, 1), dt.date(2021, 6, 30))
    assert state["mfdfa_panel_order"] == ["mfdfa_hq", "mfdfa_fluctuations"]
    assert state["fit_s_min"] == 20 and state["mfdfa_markersize"] == 7.5
    assert applied == len(json.loads(text)["settings"])


def test_apply_settings_ignores_unknown_keys():
    text = json.dumps({"format": "mfdfa-settings", "version": 1,
                       "settings": {"deg": 3, "nieznany": 1, "mfdfa_download": True}})
    state: dict = {}
    applied, skipped = apply_settings(state, text)
    assert applied == 1 and set(skipped) == {"nieznany", "mfdfa_download"}
    assert "mfdfa_download" not in state


@pytest.mark.parametrize("text", ["nie json", json.dumps({"format": "inny"}), json.dumps([1, 2])])
def test_apply_settings_rejects_foreign_files(text):
    with pytest.raises(ValueError):
        apply_settings({}, text)
