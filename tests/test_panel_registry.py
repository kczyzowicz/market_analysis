import pytest

from src.visualization import panel_registry
from src.visualization.panel_registry import get_panels, register_panel


def test_panels_discovered_automatically():
    keys = {p.key for p in get_panels("mfdfa")}
    assert {"mfdfa_fluctuations", "mfdfa_hq", "mfdfa_tau", "mfdfa_spectrum", "mfdfa_r2"} <= keys


def test_new_panel_registration_appears_in_group():
    @register_panel("_test_dummy", "Dummy", group="_test_group")
    def _draw(ax, data):
        ax.plot([0, 1], [0, 1])

    try:
        assert [p.key for p in get_panels("_test_group")] == ["_test_dummy"]
    finally:
        panel_registry._REGISTRY.pop("_test_dummy")


def test_duplicate_key_from_other_function_raises():
    with pytest.raises(ValueError):
        @register_panel("mfdfa_hq", "Kolizja", group="mfdfa")
        def _other(ax, data):
            pass
