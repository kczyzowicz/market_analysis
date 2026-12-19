"""Archiwum pobrań i dane do analizy, z bezpiecznikiem przed nadpisaniem dłuższej historii.

- Każde pobranie trafia do ``raw/{źródło}/{SYMBOL}_{RRRR-MM-DD_GGMMSS}.parquet`` (+ ``.json``
  z surową odpowiedzią, jeśli jest) i nigdy nie jest kasowane.
- Dane do analizy: ``processed/{źródło}_{SYMBOL}_daily.parquet`` + ``.json`` z opisem
  (źródło, korekta cen, zakres dat, data pobrania, plik w archiwum).
- Nowe pobranie nie zastępuje danych do analizy, jeśli obejmuje krótszy okres albo ma
  gorszą jakość (nieskorygowane zamiast skorygowanych). Wtedy trzeba to zrobić świadomie
  (``promote_archive``).
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.source_registry import SourceData, get_source, normalize_prices
from src.naming import clean_part
from src.paths import PROCESSED_DIR, RAW_DIR


@dataclass
class SaveOutcome:
    archive_path: Path
    replaced: bool
    reason: str | None = None  # dlaczego NIE zastąpiono danych do analizy


def symbol_part(symbol: str) -> str:
    return clean_part(symbol.strip().upper())


def processed_path(source: str, symbol: str) -> Path:
    return PROCESSED_DIR / f"{clean_part(source)}_{symbol_part(symbol)}_daily.parquet"


def meta_path(path: Path) -> Path:
    return path.with_suffix(".json")


def add_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    out = prices.copy()
    out["log_return"] = np.log(out["close"] / out["close"].shift(1))
    return out


def _describe(df: pd.DataFrame, source: str, symbol: str, adjusted: bool, archive: Path,
              downloaded_at: str, notes: list[str]) -> dict:
    return {
        "source": source,
        "symbol": symbol.strip().upper(),
        "adjusted": bool(adjusted),
        "start": f"{df.index.min():%Y-%m-%d}",
        "end": f"{df.index.max():%Y-%m-%d}",
        "rows": int(len(df)),
        "downloaded_at": downloaded_at,
        "archive": str(archive.name),
        "notes": notes,
    }


def read_meta(path: Path) -> dict | None:
    mp = meta_path(path)
    if not mp.exists():
        return None
    return json.loads(mp.read_text(encoding="utf-8"))


def replacement_problem(old: dict | None, new: dict) -> str | None:
    """Zwraca powód, dla którego nowe dane nie powinny zastąpić starych (None = można)."""
    if old is None:
        return None
    problems = []
    if new["start"] > old["start"]:
        problems.append(f"zaczynają się później ({new['start']} zamiast {old['start']})")
    if new["end"] < old["end"]:
        problems.append(f"kończą się wcześniej ({new['end']} zamiast {old['end']})")
    if old.get("adjusted") and not new["adjusted"]:
        problems.append("są nieskorygowane, a obecne są skorygowane")
    if not problems:
        return None
    return "Nowe dane " + " i ".join(problems) + ". Obecne dane zostały bez zmian."


def _write_processed(df: pd.DataFrame, meta: dict, source: str, symbol: str) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = processed_path(source, symbol)
    add_log_returns(df).to_parquet(path, engine="pyarrow")
    meta_path(path).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def save_download(source: str, symbol: str, data: SourceData, now: dt.datetime | None = None) -> SaveOutcome:
    """Archiwizuje pobranie i — jeśli bezpiecznie — ustawia je jako dane do analizy."""
    now = now or dt.datetime.now()
    prices = normalize_prices(data.prices)

    archive_dir = RAW_DIR / clean_part(source)
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / f"{symbol_part(symbol)}_{now:%Y-%m-%d_%H%M%S}.parquet"
    n = 2
    while archive.exists():  # dwa pobrania w tej samej sekundzie nie mogą się nadpisać
        archive = archive_dir / f"{symbol_part(symbol)}_{now:%Y-%m-%d_%H%M%S}_{n}.parquet"
        n += 1
    downloaded_at = now.isoformat(timespec="seconds")
    meta = _describe(prices, source, symbol, data.adjusted, archive, downloaded_at, list(data.notes))

    prices.to_parquet(archive, engine="pyarrow")
    archive_meta = dict(meta)
    if data.raw is not None:
        archive_meta["raw_response"] = data.raw
    meta_path(archive).write_text(json.dumps(archive_meta, ensure_ascii=False), encoding="utf-8")

    reason = replacement_problem(read_meta(processed_path(source, symbol)), meta)
    if reason is not None:
        return SaveOutcome(archive_path=archive, replaced=False, reason=reason)
    _write_processed(prices, meta, source, symbol)
    return SaveOutcome(archive_path=archive, replaced=True)


def promote_archive(archive: Path, source: str, symbol: str) -> Path:
    """Świadomie ustawia wybrane pobranie z archiwum jako dane do analizy."""
    prices = pd.read_parquet(archive)
    meta = json.loads(meta_path(archive).read_text(encoding="utf-8"))
    meta.pop("raw_response", None)
    return _write_processed(prices, meta, source, symbol)


def download(source: str, symbol: str, **options) -> SaveOutcome:
    """Pobiera dane z wybranego źródła i zapisuje je (archiwum + ewentualnie dane do analizy)."""
    data = get_source(source).fetch(symbol.strip(), **options)
    return save_download(source, symbol, data)


def list_archive(source: str, symbol: str) -> list[Path]:
    folder = RAW_DIR / clean_part(source)
    return sorted(folder.glob(f"{symbol_part(symbol)}_*.parquet"))
