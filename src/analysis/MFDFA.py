from dataclasses import dataclass
import numpy as np
from typing import Callable
import pandas as pd


@dataclass
class MFDFAResult:
    scales: np.ndarray          # Skale s
    q_values: np.ndarray        # Rzędy q
    fluctuations: np.ndarray    # Macierz F_q(s) o wymiarach (len(q), len(scales))
    hq: np.ndarray              # Uogólniony wykładnik Hursta h(q)
    hq_err: np.ndarray          # Błędy dopasowania liniowego dla h(q)
    r2: np.ndarray              # Współczynnik determinacji R^2 dla regresji log-log
    intercepts: np.ndarray      # Wyrazy wolne regresji log-log
    tau: np.ndarray             # Wykładnik masowy tau(q)
    alpha: np.ndarray           # Wykładnik osobliwości alpha
    f_alpha: np.ndarray         # Spektrum multifraktalne f(alpha)
    delta_alpha: float          # Szerokość spektrum
    asymmetry: float            # Asymetria spektrum A_alpha w zakresie [-1, 1]
    # Zakres skal użyty w regresji log-log (domyślnie wszystkie policzone skale)
    fit_s_min: float = float("nan")
    fit_s_max: float = float("nan")

    @property
    def fit_mask(self) -> np.ndarray:
        """Maska skal, które weszły do dopasowania h(q)."""
        lo = self.fit_s_min if np.isfinite(self.fit_s_min) else -np.inf
        hi = self.fit_s_max if np.isfinite(self.fit_s_max) else np.inf
        return (self.scales >= lo) & (self.scales <= hi)


def make_scales(s_min: int, s_max: int, num_scales: int) -> np.ndarray:
    """Skale rozłożone logarytmicznie od s_min do s_max (unikalne liczby całkowite)."""
    return np.unique(np.logspace(np.log10(s_min), np.log10(s_max), num=num_scales).astype(int))


def run_mfdfa(
    data: np.ndarray,
    q_values: np.ndarray | list[float] = None,
    deg: int = 1,
    num_scales: int = 50,
    s_min: int | None = None,
    s_max: int | None = None,
    fit_s_min: int | None = None,
    fit_s_max: int | None = None,
) -> MFDFAResult:
    """
    Przeprowadza pełną analizę MF-DFA dla jednowymiarowego szeregu czasowego.

    ``s_min``/``s_max`` określają zakres skal, dla których liczone jest F_q(s).
    ``fit_s_min``/``fit_s_max`` zawężają zakres skal użyty w regresji log-log
    (h(q) i dalsze wielkości); domyślnie dopasowanie obejmuje wszystkie skale.
    """
    data = np.asarray(data, dtype=np.float64)
    data = data[np.isfinite(data)]
    N = len(data)

    if q_values is None:
        q_values = np.linspace(-5, 5, 21)
    q_arr = np.asarray(q_values, dtype=np.float64)

    # Krok 1: Profil (całkowanie szumu po odjęciu średniej)
    profile = np.cumsum(data - np.mean(data))

    # Krok 2: Generowanie skal logarytmicznych
    min_scale = max(deg + 2, 10) if s_min is None else max(s_min, deg + 2)
    max_scale = N // 4 if s_max is None else min(s_max, N // 2)

    if min_scale >= max_scale:
        raise ValueError(f"Nieprawidłowy zakres skal: s_min={min_scale}, s_max={max_scale} dla N={N}")

    scales = make_scales(min_scale, max_scale, num_scales)

    # Krok 3 i 4: Detrending (QR) i funkcja fluktuacji F_q(s)
    fluctuations = np.zeros((len(q_arr), len(scales)), dtype=np.float64)
    zero_q_mask = np.isclose(q_arr, 0.0)
    nonzero_q = q_arr[~zero_q_mask]

    for idx, s in enumerate(scales):
        Ns = N // s
        length = Ns * s

        segments_fwd = profile[:length].reshape(Ns, s)
        segments_bwd = profile[-length:].reshape(Ns, s)
        # Transpozycja raz: wymiar (s, 2*Ns)
        Y = np.vstack((segments_fwd, segments_bwd)).T

        # Skalowanie x do [-1, 1] eliminuje błędy numeryczne dla wyższych stopni wielomianu
        x = np.linspace(-1.0, 1.0, s)
        V = np.vander(x, deg + 1)
        Q, _ = np.linalg.qr(V)

        # Rzutowanie ortogonalne na podprzestrzeń wielomianów (szybsze niż lstsq)
        residuals = Y - Q @ (Q.T @ Y)
        variances = np.mean(residuals**2, axis=0)

        # Zabezpieczenie przed dzieleniem przez 0 (dla q < 0) i log(0) (dla q = 0)
        valid_var = variances[variances > 1e-15]
        if len(valid_var) == 0:
            fluctuations[:, idx] = np.nan
            continue

        # Dla q != 0: wektoryzacja po wszystkich q jednocześnie
        if len(nonzero_q) > 0:
            fluctuations[~zero_q_mask, idx] = (
                np.mean(valid_var[None, :] ** (nonzero_q[:, None] / 2.0), axis=1)
                ** (1.0 / nonzero_q)
            )

        # Dla q == 0: granica logarytmiczna
        if np.any(zero_q_mask):
            fluctuations[zero_q_mask, idx] = np.exp(0.5 * np.mean(np.log(valid_var)))

    # Krok 5: Wyznaczenie h(q) oraz R^2 z regresji log-log (tylko skale z zakresu dopasowania)
    log_s = np.log10(scales)
    fit_lo = float(scales[0]) if fit_s_min is None else float(fit_s_min)
    fit_hi = float(scales[-1]) if fit_s_max is None else float(fit_s_max)
    if fit_lo >= fit_hi:
        raise ValueError(f"Nieprawidłowy zakres dopasowania: od {fit_lo:g} do {fit_hi:g}")
    in_fit = (scales >= fit_lo) & (scales <= fit_hi)
    if np.sum(in_fit) < 3:
        raise ValueError(
            f"Za mało skal w zakresie dopasowania [{fit_lo:g}, {fit_hi:g}] "
            f"({int(np.sum(in_fit))}, potrzeba co najmniej 3). Poszerz zakres lub zwiększ liczbę skal."
        )
    hq = np.zeros(len(q_arr))
    hq_err = np.zeros(len(q_arr))
    r2 = np.zeros(len(q_arr))
    intercepts = np.zeros(len(q_arr))

    for i in range(len(q_arr)):
        valid = in_fit & np.isfinite(fluctuations[i]) & (fluctuations[i] > 0)
        if np.sum(valid) < 3:
            hq[i], hq_err[i], r2[i], intercepts[i] = np.nan, np.nan, np.nan, np.nan
            continue

        x_val = log_s[valid]
        y_val = np.log10(fluctuations[i, valid])
        (slope, intercept), cov = np.polyfit(x_val, y_val, 1, cov=True)

        y_pred = slope * x_val + intercept
        ss_res = np.sum((y_val - y_pred) ** 2)
        ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)

        hq[i] = slope
        intercepts[i] = intercept
        hq_err[i] = np.sqrt(cov[0, 0])
        r2[i] = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

    # Krok 6: Transformata Legendre'a, spektrum multifraktalne i asymetria
    tau = q_arr * hq - 1.0

    if len(q_arr) >= 2:
        alpha = np.gradient(tau, q_arr)
        f_alpha = q_arr * alpha - tau

        if np.any(np.isfinite(alpha)):
            alpha_min = float(np.nanmin(alpha))
            alpha_max = float(np.nanmax(alpha))
            delta_alpha = alpha_max - alpha_min
        else:
            delta_alpha = np.nan

        if np.any(np.isfinite(f_alpha)) and np.isfinite(delta_alpha) and delta_alpha > 0:
            alpha_0 = float(alpha[np.nanargmax(f_alpha)])
            delta_left = alpha_0 - alpha_min
            delta_right = alpha_max - alpha_0
            asymmetry = (delta_left - delta_right) / (delta_left + delta_right)
        else:
            asymmetry = np.nan
    else:
        alpha = np.full_like(q_arr, np.nan)
        f_alpha = np.full_like(q_arr, np.nan)
        delta_alpha = np.nan
        asymmetry = np.nan

    return MFDFAResult(
        scales=scales,
        q_values=q_arr,
        fluctuations=fluctuations,
        hq=hq,
        hq_err=hq_err,
        r2=r2,
        intercepts=intercepts,
        tau=tau,
        alpha=alpha,
        f_alpha=f_alpha,
        delta_alpha=delta_alpha,
        asymmetry=float(asymmetry),
        fit_s_min=fit_lo,
        fit_s_max=fit_hi,
    )






def run_rolling_mfdfa(
    data_series: pd.Series,
    window_size: int,
    step_size: int = 1,
    deg: int = 1,
    q_values: np.ndarray | list[float] = (2.0,),
    num_scales: int = 30,
    progress_callback: Callable[[float], None] | None = None,
    s_min: int | None = None,
    s_max: int | None = None,
) -> pd.DataFrame:
    """
    Wykonuje analizę (MF-)DFA w oknie przesuwnym.
    ``s_min``/``s_max``: zakres skal w każdym oknie (domyślnie jak w ``run_mfdfa``).
    Zwraca DataFrame z kolumnami 'hurst' (h(2)) oraz 'delta_alpha' (jeśli len(q) > 1).
    """
    clean_series = data_series.dropna()
    values = clean_series.values
    index = clean_series.index
    N = len(values)

    if N < window_size:
        raise ValueError(f"Za mało danych ({N}) dla okna o rozmiarze {window_size}.")

    q_arr = np.asarray(q_values, dtype=np.float64)
    if 2.0 not in q_arr:
        q_arr = np.sort(np.append(q_arr, 2.0))
    idx_q2 = int(np.where(np.isclose(q_arr, 2.0))[0][0])

    starts = range(0, N - window_size + 1, step_size)
    total_steps = len(starts)
    results = []

    for step_idx, i in enumerate(starts):
        window_data = values[i : i + window_size]
        end_date = index[i + window_size - 1]

        try:
            res = run_mfdfa(
                window_data, q_values=q_arr, deg=deg, num_scales=num_scales, s_min=s_min, s_max=s_max
            )
            row = {"date": end_date, "hurst": float(res.hq[idx_q2])}
            if len(q_arr) > 1:
                row["delta_alpha"] = res.delta_alpha
            results.append(row)
        except ValueError:
            continue

        if progress_callback:
            progress_callback((step_idx + 1) / total_steps)

    return pd.DataFrame(results).set_index("date")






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
    )