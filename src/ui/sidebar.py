from dataclasses import dataclass
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis.synthetic import generate_fgn
from src.config import PROCESSED_DIR
from src.downloaders.fetch_data import fetch_daily_data
from src.processing.json_to_parquet import process_json_to_parquet
from src.ui.components import synced_slider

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


@st.cache_data
def load_market_data(symbol: str, force_download: bool = False) -> pd.DataFrame:
    parquet_path = PROCESSED_DIR / f"{symbol.upper()}_daily.parquet"
    if not parquet_path.exists() or force_download:
        fetch_daily_data(symbol)
        process_json_to_parquet(symbol)
    return pd.read_parquet(parquet_path)


def _render_market_source() -> tuple[pd.Series, pd.Series, str]:
    col_t, col_b = st.sidebar.columns([3, 2], vertical_alignment="bottom")
    symbol = col_t.text_input("Ticker", value="IBM", help="Np. IBM, AAPL, MSFT").strip().upper()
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
    date_range = st.sidebar.date_input(
        "Zakres dat",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if len(date_range) == 2:
        df = df.loc[str(date_range[0]) : str(date_range[1])]

    return df["log_return"].dropna(), df["close"], symbol


def _render_fgn_source() -> tuple[pd.Series, pd.Series, str]:
    box = st.sidebar.container(border=True)
    n_samples = synced_slider("Liczba próbek (N)", 512, 8192, 2048, step=256, key="n_samples", container=box)
    hurst_true = synced_slider("Teoretyczny Hurst (H)", 0.1, 0.9, 0.7, step=0.05, key="hurst_true", container=box)
    seed = box.number_input("Seed", value=42, step=1)

    fgn = generate_fgn(n=int(n_samples), hurst=float(hurst_true), seed=int(seed))
    dates = pd.date_range("2020-01-01", periods=int(n_samples), freq="D")
    series = pd.Series(fgn, index=dates, name="log_return")
    price_series = pd.Series(np.cumsum(fgn), index=dates, name="close")
    return series, price_series, f"fGn_H{hurst_true}"


def render_sidebar() -> AppContext:
    st.sidebar.header("Źródło danych", divider="gray")
    source_mode = st.sidebar.radio(
        "Typ danych",
        [SOURCE_MARKET, SOURCE_FGN],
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
    )
