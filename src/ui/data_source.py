"""Panel boczny: wybór źródła danych rynkowych, pobieranie, opis danych i bezpiecznik nadpisania."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data.source_registry import DataSource, get_source, get_sources
from src.data.store import SaveOutcome, download, processed_path, promote_archive, read_meta

_PENDING_KEY = "pending_replace"


@st.cache_data(show_spinner=False)
def _read_parquet_cached(path: str, mtime_ns: int) -> pd.DataFrame:
    """Odczyt z pamięcią podręczną. Czas modyfikacji pliku jest częścią klucza,
    więc po nadpisaniu pliku (nowe pobranie) dane są wczytywane od nowa."""
    return pd.read_parquet(path)


def load_market_data(
    source: str, symbol: str, force_download: bool = False, options: dict | None = None
) -> tuple[pd.DataFrame, dict | None, SaveOutcome | None]:
    """Dane do analizy z processed/. Pobiera je, gdy pliku brak albo gdy force_download=True.

    Pobieranie jest poza cache Streamlit: każde „Pobierz” naprawdę odpytuje źródło.
    Zwraca (dane, opis danych, wynik zapisu pobrania albo None, gdy nie pobierano).
    """
    path = processed_path(source, symbol)
    outcome = None
    if force_download or not path.exists():
        outcome = download(source, symbol, **(options or {}))
    if not path.exists():  # pierwsze pobranie zablokowane nie może być, ale na wszelki wypadek
        raise FileNotFoundError(f"Brak danych do analizy: {path}")
    return _read_parquet_cached(str(path), path.stat().st_mtime_ns), read_meta(path), outcome


def _option_key(source: DataSource, opt_key: str) -> str:
    return f"src_{source.key}_{opt_key}"


def _render_options(source: DataSource) -> dict:
    values = {}
    for opt in source.options:
        key = _option_key(source, opt.key)
        st.session_state.setdefault(key, opt.default)
        values[opt.key] = st.sidebar.checkbox(opt.label, key=key, help=opt.help or None)
    return values


def _describe_meta(meta: dict | None) -> None:
    if not meta:
        return
    adj = "ceny skorygowane" if meta.get("adjusted") else "ceny **nieskorygowane**"
    st.sidebar.caption(
        f"{meta.get('start')} – {meta.get('end')} · {meta.get('rows')} sesji · {adj} · "
        f"pobrano {str(meta.get('downloaded_at', '?')).replace('T', ' ')}"
    )
    if not meta.get("adjusted"):
        st.sidebar.warning(
            "Ceny nie są skorygowane o splity i dywidendy. Split daje sztuczny skok log-zwrotu, "
            "który zawyża grube ogony i Δα. Do akcji użyj cen skorygowanych.",
            icon=":material/warning:",
        )
    for note in meta.get("notes") or []:
        st.sidebar.info(note, icon=":material/info:")


def _promote(pending: dict) -> None:
    promote_archive(Path(pending["archive"]), pending["source"], pending["symbol"])
    st.session_state.pop(_PENDING_KEY, None)


def _render_pending(source_key: str, symbol: str) -> None:
    pending = st.session_state.get(_PENDING_KEY)
    if not pending or pending["source"] != source_key or pending["symbol"] != symbol:
        return
    st.sidebar.warning(pending["reason"], icon=":material/shield:")
    c1, c2 = st.sidebar.columns(2)
    c1.button("Zastąp mimo to", key="pending_promote", on_click=_promote, args=(pending,),
              help=f"Użyj pobrania {Path(pending['archive']).name} jako danych do analizy", width="stretch")
    c2.button("Zostaw obecne", key="pending_dismiss", width="stretch",
              on_click=lambda: st.session_state.pop(_PENDING_KEY, None))
    st.sidebar.caption(f"Pobranie jest zachowane w archiwum: `{pending['archive']}`")


def render_market_source() -> tuple[pd.Series, pd.Series, str]:
    sources = get_sources()
    keys = [s.key for s in sources]
    if st.session_state.get("data_source") not in keys:
        st.session_state["data_source"] = keys[0]
    source_key = st.sidebar.selectbox(
        "Źródło", keys, key="data_source", format_func=lambda k: get_source(k).name,
    )
    source = get_source(source_key)
    if source.description:
        st.sidebar.caption(source.description)

    col_t, col_b = st.sidebar.columns([3, 2], vertical_alignment="bottom")
    st.session_state.setdefault("ticker", source.default_symbol or "IBM")
    symbol = col_t.text_input("Symbol", key="ticker", help=source.symbol_help or None).strip().upper()
    force_dl = col_b.button(
        "Pobierz", icon=":material/cloud_download:", width="stretch",
        help="Pobierz świeże dane. Każde pobranie trafia do archiwum w raw/; dane do analizy "
             "nie zostaną zastąpione krótszą historią bez Twojej zgody.",
    )
    options = _render_options(source)

    if not symbol:
        st.sidebar.warning("Podaj symbol instrumentu.")
        st.info("Wpisz symbol w panelu bocznym, aby wczytać dane.")
        st.stop()

    try:
        with st.spinner(f"Wczytywanie danych {symbol} ({source.name})…"):
            df, meta, outcome = load_market_data(source_key, symbol, force_download=force_dl, options=options)
    except Exception as e:
        st.sidebar.error("Nie udało się wczytać danych.")
        st.error(f"Błąd pobierania/wczytywania danych **{symbol}** ze źródła {source.name}: {e}")
        st.stop()

    if outcome is not None and not outcome.replaced:
        st.session_state[_PENDING_KEY] = {
            "archive": str(outcome.archive_path), "source": source_key, "symbol": symbol,
            "reason": outcome.reason,
        }
    elif outcome is not None:
        st.session_state.pop(_PENDING_KEY, None)
    _render_pending(source_key, symbol)
    _describe_meta(meta)

    min_date, max_date = df.index.min().date(), df.index.max().date()
    # Zakres dat przycięty do dostępnych danych (zmiana symbolu lub wczytane ustawienia)
    saved = st.session_state.get("date_range")
    if not saved:
        st.session_state["date_range"] = (min_date, max_date)
    elif len(saved) == 2:  # przy 1 dacie użytkownik jest w trakcie wybierania zakresu
        start = min(max(saved[0], min_date), max_date)
        end = max(min(saved[1], max_date), start)
        st.session_state["date_range"] = (start, end)
    date_range = st.sidebar.date_input("Zakres dat", min_value=min_date, max_value=max_date, key="date_range")
    if len(date_range) == 2:
        df = df.loc[str(date_range[0]) : str(date_range[1])]

    return df["log_return"].dropna(), df["close"], f"{symbol} ({source_key})"
