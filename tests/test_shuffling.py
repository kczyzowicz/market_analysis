import numpy as np

from src.analysis.shuffling import run_shuffling_test
from src.analysis.synthetic import generate_fgn


def test_shuffling_test_destroys_temporal_correlations():
    """Po przetasowaniu skorelowanego fGn (H=0.8), h(2) surogatów powinno spaść w okolice 0.5."""
    data = generate_fgn(n=2048, hurst=0.8, seed=99)
    res = run_shuffling_test(data, n_surrogates=5, seed=42, q_values=[2.0], deg=1)

    assert res.original.hq[0] > 0.72
    assert np.isclose(res.hq_mean[0], 0.5, atol=0.08)


def test_shuffling_test_computes_full_spectrum():
    """Weryfikuje uśrednianie pełnego spektrum multifraktalnego dla wielu q."""
    data = generate_fgn(n=1024, hurst=0.7, seed=42)
    res = run_shuffling_test(data, n_surrogates=3, seed=1, q_values=[-2.0, 0.0, 2.0], deg=1)

    assert np.all(np.isfinite(res.alpha_mean))
    assert np.all(np.isfinite(res.f_alpha_mean))
    assert np.isfinite(res.delta_alpha_mean)
    assert np.isfinite(res.asymmetry_mean)


def test_shuffling_p_value_detects_correlations():
    """Silnie skorelowany fGn: Δα oryginału vs surogaty; p w poprawnym zakresie i zgodne z definicją."""
    data = generate_fgn(n=2048, hurst=0.8, seed=5)
    res = run_shuffling_test(data, n_surrogates=30, seed=3, q_values=[-3.0, -1.0, 1.0, 3.0], deg=1)

    assert res.n_surrogates == 30 and res.seed == 3
    assert len(res.delta_alpha_surrogates) == 30
    k = int(np.sum(res.delta_alpha_surrogates >= res.original.delta_alpha))
    assert np.isclose(res.delta_alpha_p_value, (1 + k) / 31)
    assert 1 / 31 <= res.delta_alpha_p_value <= 1.0


def test_shuffling_seed_changes_surrogates():
    data = generate_fgn(n=1024, hurst=0.6, seed=5)
    a = run_shuffling_test(data, n_surrogates=5, seed=1, q_values=[-3.0, -1.0, 1.0, 3.0])
    b = run_shuffling_test(data, n_surrogates=5, seed=2, q_values=[-3.0, -1.0, 1.0, 3.0])
    c = run_shuffling_test(data, n_surrogates=5, seed=1, q_values=[-3.0, -1.0, 1.0, 3.0])
    assert not np.allclose(a.delta_alpha_surrogates, b.delta_alpha_surrogates)
    assert np.allclose(a.delta_alpha_surrogates, c.delta_alpha_surrogates)


def test_p_value_nan_without_spectrum():
    data = generate_fgn(n=1024, hurst=0.6, seed=5)
    res = run_shuffling_test(data, n_surrogates=3, seed=1, q_values=[2.0])
    assert np.isnan(res.delta_alpha_p_value)
