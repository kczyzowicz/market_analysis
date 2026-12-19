"""Alpha Vantage (wymaga klucza ALPHA_VANTAGE_KEY_FREE w pliku .env).

Darmowe ``TIME_SERIES_DAILY`` zwraca ceny bez korekty o splity i dywidendy.
Ceny skorygowane (``TIME_SERIES_DAILY_ADJUSTED``) i pełna historia (``outputsize=full``)
mogą wymagać płatnego planu — wtedy API zwraca komunikat, który pokazujemy użytkownikowi.
"""

import os

import pandas as pd
import requests
from dotenv import load_dotenv

from src.data.source_registry import SourceData, SourceOption, register_source

load_dotenv()

API_URL = "https://www.alphavantage.co/query"
API_KEY_ENV = "ALPHA_VANTAGE_KEY_FREE"
SERIES_KEY = "Time Series (Daily)"


def request_daily(symbol: str, adjusted: bool, full_history: bool) -> dict:
    api_key = os.getenv(API_KEY_ENV)
    if not api_key:
        raise ValueError(f"Brak klucza API: ustaw {API_KEY_ENV} w pliku .env")
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED" if adjusted else "TIME_SERIES_DAILY",
        "symbol": symbol.upper(),
        "outputsize": "full" if full_history else "compact",
        "apikey": api_key,
    }
    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    if "Error Message" in data:
        raise ValueError(f"Błąd API Alpha Vantage: {data['Error Message']}")
    if "Information" in data or "Note" in data:
        msg = data.get("Information") or data.get("Note")
        raise RuntimeError(
            f"Alpha Vantage odmówiło (limit zapytań albo funkcja tylko w planie premium): {msg}"
        )
    if SERIES_KEY not in data:
        raise KeyError("Nieoczekiwana struktura odpowiedzi Alpha Vantage.")
    return data


def parse_daily(data: dict, adjusted: bool) -> pd.DataFrame:
    """Odpowiedź JSON -> DataFrame (open, high, low, close, volume).

    Dla odpowiedzi skorygowanej close = "adjusted close", a open/high/low są przeskalowane
    tym samym współczynnikiem, żeby świece były spójne.
    """
    series = data.get(SERIES_KEY)
    if not series:
        raise ValueError(f"Brak '{SERIES_KEY}' w odpowiedzi.")
    df = pd.DataFrame.from_dict(series, orient="index")
    df.columns = [col.split(". ", 1)[-1] for col in df.columns]
    df = df.apply(pd.to_numeric, errors="coerce")
    if adjusted:
        if "adjusted close" not in df.columns:
            raise ValueError("Odpowiedź nie zawiera 'adjusted close'.")
        factor = df["adjusted close"] / df["close"]
        for col in ("open", "high", "low"):
            df[col] = df[col] * factor
        df["close"] = df["adjusted close"]
    return df[[c for c in ("open", "high", "low", "close", "volume") if c in df.columns]]


@register_source(
    "alpha_vantage", "Alpha Vantage", order=20,
    symbol_help="Ticker giełdowy, np. IBM, AAPL, MSFT",
    default_symbol="IBM",
    options=[
        SourceOption("full_history", "Pełna historia", default=True,
                     help="outputsize=full; bez tego tylko ok. 100 ostatnich sesji"),
        SourceOption("adjusted", "Ceny skorygowane (może wymagać planu premium)", default=False,
                     help="TIME_SERIES_DAILY_ADJUSTED: korekta o splity i dywidendy"),
    ],
    description="Wymaga klucza API. Darmowy plan: niski limit zapytań i ceny nieskorygowane.",
)
def fetch_alpha_vantage(symbol: str, full_history: bool = True, adjusted: bool = False) -> SourceData:
    data = request_daily(symbol, adjusted=adjusted, full_history=full_history)
    notes = [] if full_history else ["Pobrano tylko ok. 100 ostatnich sesji (bez pełnej historii)."]
    return SourceData(prices=parse_daily(data, adjusted), adjusted=adjusted, raw=data, notes=notes)
