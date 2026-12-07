import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import PROCESSED_DIR, RAW_DIR


def process_json_to_parquet(symbol: str) -> Path:
    """
    Wczytuje surowy JSON z raw/, czyści dane, liczy log-zwroty
    i zapisuje wynik jako plik .parquet w processed/.
    """
    raw_path = RAW_DIR / f"{symbol.upper()}_daily.json"
    if not raw_path.exists():
        raise FileNotFoundError(f"File not found: {raw_path}")

    with open(raw_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    time_series = raw_data.get("Time Series (Daily)")
    if not time_series:
        raise ValueError("Not found 'Time Series (Daily)' in JSON File.")

    df = pd.DataFrame.from_dict(time_series, orient="index")

    # Usunięcie numeracji z nazw kolumn (np. "1. open" -> "open")
    df.columns = [col.split(". ")[-1] for col in df.columns]

    # Konwersja typów i indeksu czasowego
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df.astype(float)

    # Sortowanie rosnąco (kluczowe dla szeregów czasowych i MF-DFA)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")].dropna()

    # Logarytmiczne stopy zwrotu do analizy
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / f"{symbol.upper()}_daily.parquet"
    df.to_parquet(output_path, engine="pyarrow")

    return output_path


if __name__ == "__main__":
    parquet_path = process_json_to_parquet("IBM")
    print(f"Zapisano przetworzone dane: {parquet_path}")