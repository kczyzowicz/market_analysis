import numpy as np
import pytest

from src.analysis.synthetic import generate_fbm, generate_fgn


def test_synthetic_fbm_is_cumsum_of_fgn():
    """Weryfikuje poprawność generatora fBm i walidację parametru hurst."""
    fbm = generate_fbm(n=512, hurst=0.7, seed=42)
    fgn = generate_fgn(n=512, hurst=0.7, seed=42)
    assert np.allclose(fbm, np.cumsum(fgn))

    with pytest.raises(ValueError):
        generate_fgn(n=100, hurst=1.2)
