import numpy as np


def generate_fgn(n: int, hurst: float, seed: int | None = None) -> np.ndarray:
    """
    Generuje fraktalny szum Gaussa (fGn) metodą Daviesa-Harte'a.
    Zwraca stacjonarny szereg o długości n (bezpośrednie wejście dla MF-DFA).
    """
    if not (0.0 < hurst < 1.0):
        raise ValueError("Wykładnik Hursta musi należeć do przedziału (0, 1).")

    rng = np.random.default_rng(seed)

    # Dla H = 0.5 to zwykły biały szum Gaussa
    if np.isclose(hurst, 0.5):
        return rng.standard_normal(n)

    # Najbliższa potęga dwójki >= n dla szybkiego FFT
    m = 1 << (n - 1).bit_length()
    k = np.arange(m + 1, dtype=np.float64)

    # Funkcja autokowariancji fGn
    gamma = 0.5 * (np.abs(k + 1) ** (2 * hurst) - 2 * np.abs(k) ** (2 * hurst) + np.abs(k - 1) ** (2 * hurst))

    # Pierwszy wiersz macierzy cyklicznej o rozmiarze 2m
    first_row = np.concatenate([gamma, gamma[-2:0:-1]])

    # Wartości własne przez FFT (obcięcie drobnych błędów numerycznych < 0)
    eigenvalues = np.fft.rfft(first_row).real
    eigenvalues = np.maximum(eigenvalues, 0.0)

    # Generowanie skorelowanego szumu w dziedzinie częstotliwości
    scale = np.sqrt(eigenvalues / (2.0 * m))
    w = np.zeros(m + 1, dtype=np.complex128)
    w[0] = rng.standard_normal() * scale[0] * np.sqrt(2.0 * m)
    w[-1] = rng.standard_normal() * scale[-1] * np.sqrt(2.0 * m)

    if m > 1:
        re = rng.standard_normal(m - 1)
        im = rng.standard_normal(m - 1)
        w[1:-1] = (re + 1j * im) * scale[1:-1] * np.sqrt(m)

    # Odwrotna transformata FFT i przycięcie do długości n
    fgn = np.fft.irfft(w, n=2 * m) * (2.0 * m)
    return fgn[:n]


def generate_fbm(n: int, hurst: float, seed: int | None = None) -> np.ndarray:
    """
    Generuje fraktalny ruch Browna (fBm) jako skumulowaną sumę fGn.
    """
    return np.cumsum(generate_fgn(n, hurst, seed=seed))