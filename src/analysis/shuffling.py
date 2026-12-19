"""Test surogatowy (Shuffling): MF-DFA oryginału vs. losowo przetasowane surogaty."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.analysis.mfdfa import MFDFAResult, run_mfdfa


@dataclass
class ShufflingTestResult:
    original: MFDFAResult
    hq_mean: np.ndarray
    hq_std: np.ndarray
    alpha_mean: np.ndarray
    f_alpha_mean: np.ndarray
    delta_alpha_mean: float
    delta_alpha_std: float
    asymmetry_mean: float
    n_surrogates: int = 0
    seed: int | None = None
    # Δα każdego surogatu: rozkład zerowy dla testu "czy multifraktalność wynika z korelacji"
    delta_alpha_surrogates: np.ndarray | None = None

    @property
    def delta_alpha_p_value(self) -> float:
        """Empiryczne p: odsetek surogatów z Δα ≥ Δα oryginału, z poprawką (1 + k) / (1 + n).

        Małe p (np. < 0.05) oznacza, że szerokość spektrum oryginału jest istotnie większa niż
        po zniszczeniu korelacji czasowych. Najmniejsze osiągalne p to 1 / (n + 1),
        więc przy 100 surogatach p nie spadnie poniżej ≈ 0.0099.
        """
        surr = self.delta_alpha_surrogates
        if surr is None or not np.isfinite(self.original.delta_alpha):
            return float("nan")
        surr = surr[np.isfinite(surr)]
        if len(surr) == 0:
            return float("nan")
        k = int(np.sum(surr >= self.original.delta_alpha))
        return (1 + k) / (1 + len(surr))


MIN_RECOMMENDED_SURROGATES = 100


def run_shuffling_test(
    data: np.ndarray,
    n_surrogates: int = 20,
    seed: int = 42,
    progress_callback: Callable[[float], None] | None = None,
    **mfdfa_kwargs,
) -> ShufflingTestResult:
    """
    Przeprowadza test surogatowy (losowe tasowanie danych) w celu oddzielenia
    multifraktalności wynikającej z korelacji czasowych od efektu grubych ogonów.
    """
    clean_data = np.asarray(data, dtype=np.float64)
    clean_data = clean_data[np.isfinite(clean_data)]

    original = run_mfdfa(clean_data, **mfdfa_kwargs)
    rng = np.random.default_rng(seed)

    hq_list = []
    alpha_list = []
    f_alpha_list = []
    delta_alpha_list = []
    asymmetry_list = []

    for i in range(n_surrogates):
        shuffled = rng.permutation(clean_data)
        res = run_mfdfa(shuffled, **mfdfa_kwargs)

        hq_list.append(res.hq)
        alpha_list.append(res.alpha)
        f_alpha_list.append(res.f_alpha)
        delta_alpha_list.append(res.delta_alpha)
        asymmetry_list.append(res.asymmetry)

        if progress_callback:
            progress_callback((i + 1) / n_surrogates)

    has_spectrum = len(original.q_values) >= 2

    return ShufflingTestResult(
        original=original,
        hq_mean=np.nanmean(hq_list, axis=0),
        hq_std=np.nanstd(hq_list, axis=0),
        alpha_mean=np.nanmean(alpha_list, axis=0) if has_spectrum else np.full_like(original.q_values, np.nan),
        f_alpha_mean=np.nanmean(f_alpha_list, axis=0) if has_spectrum else np.full_like(original.q_values, np.nan),
        delta_alpha_mean=float(np.nanmean(delta_alpha_list)) if has_spectrum else np.nan,
        delta_alpha_std=float(np.nanstd(delta_alpha_list)) if has_spectrum else np.nan,
        asymmetry_mean=float(np.nanmean(asymmetry_list)) if has_spectrum else np.nan,
        n_surrogates=n_surrogates,
        seed=seed,
        delta_alpha_surrogates=np.asarray(delta_alpha_list, dtype=np.float64) if has_spectrum else None,
    )
