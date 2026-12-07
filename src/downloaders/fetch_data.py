import json
import os
import requests
from dotenv import load_dotenv
from pathlib import Path
from src.config import RAW_DIR

load_dotenv()

def fetch_daily_data(symbol: str, outputsize: str = "compact") -> Path:
    api_key = os.getenv("ALPHA_VANTAGE_KEY_FREE")
    if not api_key:
        raise ValueError("API key not found at .env")

    url_base = 'https://www.alphavantage.co/query'
    params= {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol.upper(),
        "outputsize": outputsize,
        "apikey": api_key
    }

    response = requests.get(url_base, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()

    if "Error Message" in data:
        raise ValueError(f"Error API: {data['Error Message']}")
    if "Information" in data:
        raise RuntimeError(f"Limit API: {data['Information']}")
    if "Time Series (Daily)" not in data:
        raise KeyError("Not expected API structure.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    file_path = RAW_DIR / f"{symbol.upper()}_daily.json"

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return file_path


if __name__ == "__main__":
    saved_path = fetch_daily_data("IBM")
    print(f"Zapisano surowe dane: {saved_path}")