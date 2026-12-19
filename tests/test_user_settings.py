import datetime as dt
import json

import pytest

from src.ui.user_settings import apply_settings, collect_settings, settings_to_json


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
