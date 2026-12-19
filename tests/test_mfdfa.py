import numpy as np
import pytest

from src.analysis.mfdfa import make_scales, run_mfdfa
from src.analysis.synthetic import generate_fgn


@pytest.fixture(scope="module")
def fgn():
    return generate_fgn(2048, hurst=0.7, seed=3)


@pytest.mark.parametrize("expected_h", [0.3, 0.5, 0.75])
def test_mfdfa_recovers_hurst_and_high_r2(expected_h):
    """Sprawdza poprawność wyznaczania h(2) oraz R^2 na syntetycznym fGn."""
    data = generate_fgn(n=4096, hurst=expected_h, seed=42)
    res = run_mfdfa(data, q_values=[-2.0, 0.0, 2.0], deg=1)

    idx_q2 = int(np.where(np.isclose(res.q_values, 2.0))[0][0])
    assert np.isclose(res.hq[idx_q2], expected_h, atol=0.05)
    assert np.all(res.r2 > 0.97)
    assert -1.0 <= res.asymmetry <= 1.0


def test_mfdfa_monofractal_has_narrow_spectrum():
    """Dla monofraktalnego szumu fGn szerokość spektrum delta_alpha powinna być mała."""
    data = generate_fgn(n=4096, hurst=0.5, seed=123)
    res = run_mfdfa(data, q_values=np.linspace(-3, 3, 13), deg=1)

    assert res.delta_alpha < 0.25
    assert np.all(np.isfinite(res.fluctuations))


def test_mfdfa_handles_q_zero_and_nans():
    """Weryfikuje obsługę q=0 oraz filtrowanie wartości NaN i inf."""
    data = generate_fgn(n=1024, hurst=0.6, seed=7)
    data[15] = np.nan
    data[500] = np.inf

    res = run_mfdfa(data, q_values=[-1.0, 0.0, 1.0], deg=2)
    assert np.all(np.isfinite(res.hq))
    assert np.all(np.isfinite(res.r2))


def test_mfdfa_raises_on_short_series():
    """Zbyt krótki szereg musi rzucić ValueError."""
    with pytest.raises(ValueError, match="Nieprawidłowy zakres skal"):
        run_mfdfa(np.array([1.0, 2.0, 3.0, 4.0]), deg=1)


def test_mfdfa_handles_constant_series_without_crash():
    """Szereg stały (zerowa wariancja) nie może powodować dzielenia przez zero."""
    constant_data = np.ones(512, dtype=np.float64)
    res = run_mfdfa(constant_data, q_values=[-2.0, 0.0, 2.0], deg=1)

    assert np.all(np.isnan(res.fluctuations))
    assert np.all(np.isnan(res.hq))


@pytest.mark.parametrize("deg", [2, 3])
def test_mfdfa_higher_degrees_and_custom_scales(deg):
    """Sprawdza działanie wyższych stopni wielomianu oraz ręcznych granic skal."""
    data = generate_fgn(n=2048, hurst=0.6, seed=42)
    res = run_mfdfa(data, q_values=[2.0], deg=deg, s_min=15, s_max=200, num_scales=20)

    assert res.scales[0] >= 15
    assert res.scales[-1] <= 200
    assert np.isclose(res.hq[0], 0.6, atol=0.08)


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


def test_reliability_warnings_flag_short_series_and_narrow_fit():
    from src.analysis.mfdfa import reliability_warnings

    short = generate_fgn(300, hurst=0.6, seed=1)
    res = run_mfdfa(short, q_values=[2.0], num_scales=20)
    msgs = reliability_warnings(res, len(short))
    assert any("300 próbek" in m for m in msgs)
    assert any("wąski" in m for m in msgs)  # skale 10..75 to mniej niż dekada


def test_reliability_warnings_empty_for_good_setup():
    from src.analysis.mfdfa import reliability_warnings

    x = generate_fgn(4096, hurst=0.6, seed=1)
    res = run_mfdfa(x, q_values=[2.0], num_scales=40)
    assert reliability_warnings(res, len(x)) == []
