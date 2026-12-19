"""Pobieranie danych z wiersza poleceń.

    python -m src.data.download --source yfinance --symbol IBM
    python -m src.data.download --source alpha_vantage --symbol IBM --no-full-history
"""

import argparse

from src.data.source_registry import get_source, get_sources
from src.data.store import download, processed_path


def main(argv: list[str] | None = None) -> None:
    keys = [s.key for s in get_sources()]
    parser = argparse.ArgumentParser(description="Pobierz dzienne notowania do processed/ (z archiwum w raw/).")
    parser.add_argument("--source", choices=keys, default="yfinance")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--no-full-history", action="store_true", help="Alpha Vantage: tylko ok. 100 sesji")
    parser.add_argument("--unadjusted", action="store_true", help="Ceny bez korekty o splity i dywidendy")
    args = parser.parse_args(argv)

    option_keys = {o.key for o in get_source(args.source).options}
    options = {}
    if "adjusted" in option_keys:
        options["adjusted"] = not args.unadjusted
    if "full_history" in option_keys:
        options["full_history"] = not args.no_full_history

    outcome = download(args.source, args.symbol, **options)
    print(f"Archiwum: {outcome.archive_path}")
    if outcome.replaced:
        print(f"Dane do analizy: {processed_path(args.source, args.symbol)}")
    else:
        print(f"UWAGA: {outcome.reason}")


if __name__ == "__main__":
    main()
