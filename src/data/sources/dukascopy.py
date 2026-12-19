"""Dukascopy Bank SA przez bibliotekę ``dukascopy-python`` (świece dzienne).

Uwagi:
- głównie forex, metale, surowce, indeksy i kryptowaluty (CFD), są też akcje/ETF jako CFD;
- świeca dzienna liczona w UTC; forex notowany 5 dni × 24 h, więc kalendarz różni się
  od giełdy akcji;
- cena to strona BID (domyślnie) albo ASK; wolumen to wolumen tickowy, nie giełdowy;
- korekta o splity/dywidendy nie dotyczy walut, surowców i indeksów; dla akcji i ETF
  nie wiemy, czy ceny są skorygowane, więc oznaczamy je jako nieskorygowane.
"""

import datetime as dt
import re

import pandas as pd

from src.data.source_registry import SourceData, SourceOption, register_source

HISTORY_START = dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc)  # wcześniejsze lata zwykle puste
UNADJUSTED_GROUPS = {"STK_CASH", "ETF", "MUTUAL_FUNDS"}


def _norm(text: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", text.upper())


def resolve_instrument(symbol: str, catalog: dict) -> tuple[str, dict]:
    """Zamienia wpis użytkownika (EURUSD, EUR/USD, EUR-USD, IBM.US-USD…) na kod Dukascopy."""
    s = symbol.strip()
    if s in catalog:
        return s, catalog[s]
    by_norm = {}
    for code, meta in catalog.items():
        by_norm.setdefault(_norm(code), (code, meta))
        by_norm.setdefault(_norm(meta.get("name", "")), (code, meta))
    hit = by_norm.get(_norm(s))
    if hit:
        return hit
    hints = [c for c in catalog if _norm(s)[:3] and _norm(s)[:3] in _norm(c)][:8]
    raise ValueError(
        f"Nieznany instrument Dukascopy '{symbol}'. Format: EUR-USD, XAU-USD, USA500.IDX-USD, IBM.US-USD."
        + (f" Podobne: {', '.join(hints)}" if hints else "")
    )


def drop_non_trading_days(df: pd.DataFrame) -> pd.DataFrame:
    """Usuwa dni bez notowań (weekendy, święta), żeby nie wstawiać sztucznych zerowych zwrotów.

    Dzień bez notowań = świeca z zerowym wolumenem. Gdy instrument w ogóle nie raportuje
    wolumenu (same zera), usuwamy tylko soboty i niedziele.
    """
    if (df["volume"] > 0).any():
        return df[df["volume"] > 0]
    return df[pd.DatetimeIndex(df.index).day_of_week < 5]


FEED_VERSIONS = (2, 1)  # v2: jetta.dukascopy.com, v1: freeserv.dukascopy.com
RETRYABLE_STATUS = {403, 408, 425, 429}  # plus wszystkie 5xx


def is_server_problem(e: Exception) -> bool:
    """Czy błąd pochodzi z sieci/serwera (wtedy warto spróbować innego serwera)."""
    import json

    import requests

    status = getattr(e, "status_code", None)  # ApiV2Error z biblioteki
    if status is not None:
        return status in RETRYABLE_STATUS or status >= 500
    if isinstance(e, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
        return True
    # serwer v1 nie sprawdza kodu HTTP: strona blokady (HTML) kończy się błędem parsowania JSON
    return isinstance(e, json.JSONDecodeError)


def fetch_with_fallback(duka, **kwargs) -> list:
    """Próbuje kolejnych serwerów Dukascopy, ale tylko przy błędach sieci/serwera.

    Inne błędy (np. zły parametr, błąd w naszym kodzie) są zgłaszane od razu, bez zmiany serwera.
    """
    errors = []
    for version in FEED_VERSIONS:
        try:
            return list(duka.fetch_candles(version=version, **kwargs))
        except Exception as e:
            if not is_server_problem(e):
                raise
            errors.append(f"serwer v{version}: {type(e).__name__}: {e}")
    raise RuntimeError(
        "Serwery Dukascopy odrzuciły zapytania lub nie odpowiedziały (" + "; ".join(errors) + "). "
        "Przy HTTP 403/429 to zwykle czasowa blokada albo limit zapytań; spróbuj później lub z innej sieci."
    )


@register_source(
    "dukascopy", "Dukascopy", order=30,
    symbol_help="Kod Dukascopy, np. EUR-USD (albo EURUSD), XAU-USD, USA500.IDX-USD, BTC-USD, IBM.US-USD",
    default_symbol="EUR-USD",
    options=[
        SourceOption("ask_side", "Cena ASK zamiast BID", default=False,
                     help="Dukascopy podaje osobno ceny kupna (ASK) i sprzedaży (BID)"),
    ],
    description="Forex, metale, indeksy, krypto (CFD). Świece dzienne w UTC, od 2000 r. "
                "Wolumen tickowy. Pobieranie pełnej historii trwa dłużej (rok po roku).",
)
def fetch_dukascopy(symbol: str, ask_side: bool = False) -> SourceData:
    try:
        import dukascopy_python as duka
        from dukascopy_python.instruments import INSTRUMENT_CODE_TO_DATA
    except ImportError as e:  # pragma: no cover - zależy od środowiska
        raise ImportError("Brak biblioteki dukascopy-python: pip install -r requirements.txt") from e

    code, meta = resolve_instrument(symbol, INSTRUMENT_CODE_TO_DATA)
    candles = fetch_with_fallback(
        duka,
        instrument=code,
        interval=1,
        time_unit=duka.TimeUnit.DAY,
        offer_side=duka.OfferSide.ASK if ask_side else duka.OfferSide.BID,
        start=HISTORY_START,
        end=dt.datetime.now(dt.timezone.utc),
    )
    rows = [
        {"date": c.timestamp, "open": c.open, "high": c.high, "low": c.low, "close": c.close, "volume": c.volume}
        for c in candles
    ]
    if not rows:
        raise ValueError(f"Dukascopy nie zwróciło danych dla '{code}'.")
    df = pd.DataFrame(rows).set_index("date")
    df = drop_non_trading_days(df)

    group = meta.get("platformGroupId")
    adjusted = group not in UNADJUSTED_GROUPS
    side = "ASK" if ask_side else "BID"
    notes = [f"Dukascopy {code} ({meta.get('description', '')}), cena {side}, świece dzienne UTC."]
    if adjusted:
        notes.append("Korekta o splity i dywidendy nie dotyczy tego instrumentu.")
    else:
        notes.append("Akcje/ETF jako CFD: nie wiadomo, czy ceny są skorygowane o splity i dywidendy.")
    return SourceData(prices=df, adjusted=adjusted, notes=notes)
