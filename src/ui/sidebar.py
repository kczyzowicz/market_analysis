from dataclasses import dataclass
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis.synthetic import generate_fgn
from src.config import PROCESSED_DIR
from src.downloaders.fetch_data import fetch_daily_data
from src.processing.json_to_parquet import process_json_to_parquet
from src.ui.components import synced_slider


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


def render_sidebar() -> AppContext:
    st.sidebar.header("1. Źródło danych")
    source_mode = st.sidebar.radio(
        "Wybierz typ danych",
        ["Dane rynkowe (API / Cache)", "Syntetyczny fGn (Benchmark)"],
    )

    if source_mode == "Dane rynkowe (API / Cache)":
        symbol = st.sidebar.text_input("Ticker (np. IBM, AAPL, MSFT)", value="IBM").strip().upper()
        force_dl = st.sidebar.button("Pobierz świeże dane z API")

        try:
            df = load_market_data(symbol, force_download=force_dl)
            instrument_name = symbol
        except Exception as e:
            st.error(f"Błąd pobierania/wczytywania danych: {e}")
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

        series = df["log_return"].dropna()
        price_series = df["close"]
    else:
        n_samples = synced_slider("Liczba próbek (N)", 512, 8192, 2048, step=256, key="n_samples")
        hurst_true = synced_slider("Teoretyczny Hurst (H)", 0.1, 0.9, 0.7, step=0.05, key="hurst_true")
        seed = st.sidebar.number_input("Seed", value=42, step=1)

        fgn = generate_fgn(n=int(n_samples), hurst=float(hurst_true), seed=int(seed))
        dates = pd.date_range("2020-01-01", periods=int(n_samples), freq="D")
        series = pd.Series(fgn, index=dates, name="log_return")
        price_series = pd.Series(np.cumsum(fgn), index=dates, name="close")
        instrument_name = f"fGn_H{hurst_true}"

    st.sidebar.caption(f"Załadowano próbek: **{len(series)}**")

    st.sidebar.header("2. Parametry MF-DFA")
    deg = int(synced_slider("Stopień wielomianu (deg)", 1, 5, 1, step=1, key="deg"))
    q_min = float(synced_slider("Minimalne q", -10.0, -0.5, -5.0, step=0.5, key="q_min"))
    q_max = float(synced_slider("Maksymalne q", 0.5, 10.0, 5.0, step=0.5, key="q_max"))
    q_steps = int(synced_slider("Liczba punktów q", 5, 41, 21, step=2, key="q_steps"))
    num_scales = int(synced_slider("Liczba skal s", 15, 100, 40, step=1, key="num_scales"))

    return AppContext(
        series=series,
        price_series=price_series,
        instrument_name=instrument_name,
        deg=deg,
        q_values=np.linspace(q_min, q_max, q_steps),
        num_scales=num_scales,
    )