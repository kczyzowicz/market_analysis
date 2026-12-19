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
