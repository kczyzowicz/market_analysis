from dataclasses import dataclass
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis.synthetic import generate_fgn
from src.naming import fgn_instrument_name
from src.paths import PROCESSED_DIR
from src.data.alpha_vantage import fetch_daily_data
from src.processing.json_to_parquet import process_json_to_parquet
from src.analysis.mfdfa import make_scales
from src.ui.components import clamp_state, synced_slider

SOURCE_MARKET = "Dane rynkowe (API / cache)"
SOURCE_FGN = "Syntetyczny fGn (benchmark)"


@dataclass
class AppContext:
    series: pd.Series
    price_series: pd.Series
    instrument_name: str
    deg: int
    q_values: np.ndarray
    num_scales: int
    # Zakres skal, dla których liczone jest F_q(s) (None = domyślny w run_mfdfa)
    s_min: int | None = None
    s_max: int | None = None
    # Zakres skal użyty w dopasowaniu h(q) (None = wszystkie policzone skale)
    fit_s_min: int | None = None
    fit_s_max: int | None = None

    @property
    def mfdfa_kwargs(self) -> dict:
        """Wspólne parametry run_mfdfa dla zakładek Pełne MF-DFA i Shuffling."""
        return dict(
            q_values=self.q_values, deg=self.deg, num_scales=self.num_scales,
            s_min=self.s_min, s_max=self.s_max, fit_s_min=self.fit_s_min, fit_s_max=self.fit_s_max,
        )


@st.cache_data
def load_market_data(symbol: str, force_download: bool = False) -> pd.DataFrame:
    parquet_path = PROCESSED_DIR / f"{symbol.upper()}_daily.parquet"
    if not parquet_path.exists() or force_download:
        fetch_daily_data(symbol)
        process_json_to_parquet(symbol)
    return pd.read_parquet(parquet_path)


def _render_market_source() -> tuple[pd.Series, pd.Series, str]:
    col_t, col_b = st.sidebar.columns([3, 2], vertical_alignment="bottom")
    st.session_state.setdefault("ticker", "IBM")
    symbol = col_t.text_input("Ticker", key="ticker", help="Np. IBM, AAPL, MSFT").strip().upper()
    force_dl = col_b.button(
        "Pobierz",
        icon=":material/cloud_download:",
        help="Pobierz świeże dane z API Alpha Vantage i nadpisz cache",
        width="stretch",
    )

    if not symbol:
        st.sidebar.warning("Podaj ticker instrumentu.")
        st.info("Wpisz ticker w panelu bocznym, aby wczytać dane.")
        st.stop()

    try:
        with st.spinner(f"Wczytywanie danych {symbol}…"):
            df = load_market_data(symbol, force_download=force_dl)
    except Exception as e:
        st.sidebar.error("Nie udało się wczytać danych.")
        st.error(f"Błąd pobierania/wczytywania danych dla **{symbol}**: {e}")
        st.stop()

    min_date, max_date = df.index.min().date(), df.index.max().date()
    # Zakres dat przycięty do dostępnych danych (zmiana tickera lub wczytane ustawienia)
    saved = st.session_state.get("date_range")
    if not saved:
        st.session_state["date_range"] = (min_date, max_date)
    elif len(saved) == 2:  # przy 1 dacie użytkownik jest w trakcie wybierania zakresu
        start = min(max(saved[0], min_date), max_date)
        end = max(min(saved[1], max_date), start)
        st.session_state["date_range"] = (start, end)
    date_range = st.sidebar.date_input(
        "Zakres dat",
        min_value=min_date,
        max_value=max_date,
        key="date_range",
    )
    if len(date_range) == 2:
        df = df.loc[str(date_range[0]) : str(date_range[1])]

    return df["log_return"].dropna(), df["close"], symbol


def _render_fgn_source() -> tuple[pd.Series, pd.Series, str]:
    box = st.sidebar.container(border=True)
    n_samples = synced_slider("Liczba próbek (N)", 512, 8192, 2048, step=256, key="n_samples", container=box)
    hurst_true = synced_slider("Teoretyczny Hurst (H)", 0.1, 0.9, 0.7, step=0.05, key="hurst_true", container=box)
    st.session_state.setdefault("fgn_seed", 42)
    seed = box.number_input("Seed", step=1, key="fgn_seed")

    fgn = generate_fgn(n=int(n_samples), hurst=float(hurst_true), seed=int(seed))
    dates = pd.date_range("2020-01-01", periods=int(n_samples), freq="D")
    series = pd.Series(fgn, index=dates, name="log_return")
    price_series = pd.Series(np.cumsum(fgn), index=dates, name="close")
    return series, price_series, fgn_instrument_name(float(hurst_true), int(n_samples), int(seed))


def _render_fit_range(n: int, deg: int, num_scales: int) -> dict:
    """Pola zakresu dopasowania h(q). Zwraca parametry skal dla run_mfdfa."""
    auto_lo, auto_hi = max(deg + 2, 10), n // 4
    lo_bound, hi_bound = deg + 2, max(deg + 3, n // 2)

    custom = st.checkbox(
        "Własny zakres dopasowania skal", key="fit_custom",
        help="Domyślnie h(q) dopasowuje się do wszystkich skal od 10 do N/4. Zawężenie zakresu pozwala "
             "pominąć skale, na których F_q(s) się załamuje (crossover). Zakres jest zaznaczony na wykresie F_q(s).",
    )
    if not custom:
        st.caption(f"Skale i dopasowanie: od {auto_lo} do {auto_hi} (automatycznie)")
        return {}

    clamp_state("fit_s_min", lo_bound, hi_bound - 1, auto_lo)
    clamp_state("fit_s_max", lo_bound + 1, hi_bound, auto_hi)
    c1, c2 = st.columns(2)
    fit_lo = int(c1.number_input("s_min dopasowania", min_value=lo_bound, max_value=hi_bound - 1, step=1,
                                 key="fit_s_min"))
    fit_hi = int(c2.number_input("s_max dopasowania", min_value=lo_bound + 1, max_value=hi_bound, step=1,
                                 key="fit_s_max"))
    if fit_lo >= fit_hi:
        st.error("s_min musi być mniejsze niż s_max. Używam zakresu automatycznego.")
        return {}

    # F_q(s) liczone szerzej niż dopasowanie, żeby było widać zachowanie poza zakresem
    s_min, s_max = min(auto_lo, fit_lo), max(auto_hi, fit_hi)
    preview = make_scales(s_min, s_max, num_scales)
    n_fit = int(np.sum((preview >= fit_lo) & (preview <= fit_hi)))
    st.caption(f"F_q(s) liczone dla s od {s_min} do {s_max}; w dopasowaniu {n_fit} skal.")
    if n_fit < 3:
        st.warning("W zakresie dopasowania są mniej niż 3 skale. Poszerz zakres albo zwiększ liczbę skal.")
    return dict(s_min=s_min, s_max=s_max, fit_s_min=fit_lo, fit_s_max=fit_hi)


def render_sidebar() -> AppContext:
    st.sidebar.header("Źródło danych", divider="gray")
    source_mode = st.sidebar.radio(
        "Typ danych",
        [SOURCE_MARKET, SOURCE_FGN],
        key="source_mode",
        label_visibility="collapsed",
    )

    if source_mode == SOURCE_MARKET:
        series, price_series, instrument_name = _render_market_source()
    else:
        series, price_series, instrument_name = _render_fgn_source()

    st.sidebar.caption(f"Załadowano próbek: **{len(series)}**")

    st.sidebar.header("Parametry MF-DFA", divider="gray")
    with st.sidebar.expander("Detrending i skale", expanded=True, icon=":material/tune:"):
        deg = int(synced_slider(
            "Stopień wielomianu (deg)", 1, 5, 1, step=1, key="deg", container=st,
            help="Stopień wielomianu usuwanego w każdym segmencie (DFA-deg)",
        ))
        num_scales = int(synced_slider(
            "Liczba skal s", 15, 100, 40, step=1, key="num_scales", container=st,
            help="Liczba skal rozłożonych logarytmicznie",
        ))
        scale_range = _render_fit_range(len(series), deg, num_scales)

    with st.sidebar.expander("Rzędy q", expanded=True, icon=":material/functions:"):
        q_min = float(synced_slider("Minimalne q", -10.0, -0.5, -5.0, step=0.5, key="q_min", container=st))
        q_max = float(synced_slider("Maksymalne q", 0.5, 10.0, 5.0, step=0.5, key="q_max", container=st))
        q_steps = int(synced_slider("Liczba punktów q", 5, 41, 21, step=2, key="q_steps", container=st))
        st.caption(f"Siatka q: {q_steps} punktów od {q_min:g} do {q_max:g}")

    return AppContext(
        series=series,
        price_series=price_series,
        instrument_name=instrument_name,
        deg=deg,
        q_values=np.linspace(q_min, q_max, q_steps),
        num_scales=num_scales,
        **scale_range,
    )
