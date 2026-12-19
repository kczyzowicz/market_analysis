"""Yahoo Finance przez nieoficjalną bibliotekę ``yfinance``.

Daje długą historię za darmo; ``auto_adjust=True`` koryguje ceny o splity i dywidendy.
Biblioteka nie jest oficjalnym API Yahoo: bywa zawodna (blokady, zmiany po stronie Yahoo),
a regulamin Yahoo dopuszcza użytek osobisty / badawczy.
"""

from src.data.source_registry import SourceData, SourceOption, register_source


@register_source(
    "yfinance", "Yahoo Finance (yfinance)", order=10,
    symbol_help="Symbol jak na finance.yahoo.com, np. IBM, ^GSPC, EURUSD=X, CDR.WA",
    default_symbol="IBM",
    options=[
        SourceOption("adjusted", "Ceny skorygowane", default=True,
                     help="auto_adjust=True: korekta o splity i dywidendy"),
    ],
    description="Darmowe, długa historia. Nieoficjalne API: pobieranie bywa zawodne.",
)
def fetch_yfinance(symbol: str, adjusted: bool = True) -> SourceData:
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover - zależy od środowiska
        raise ImportError("Brak biblioteki yfinance: pip install -r requirements.txt") from e

    df = yf.Ticker(symbol).history(
        period="max", interval="1d", auto_adjust=adjusted, actions=False, raise_errors=True
    )
    if df is None or df.empty:
        raise ValueError(f"Yahoo Finance nie zwróciło danych dla symbolu '{symbol}'.")
    return SourceData(prices=df, adjusted=adjusted)
