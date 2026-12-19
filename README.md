# Finance Analysis — MF-DFA

Aplikacja do multifraktalnej analizy szeregów czasowych (**MF-DFA**, **Rolling DFA**, testy surogatowe **Shuffling**) dla danych rynkowych oraz syntetycznych procesów fGn/fBm, wyposażona w interaktywny interfejs webowy (Streamlit).

## Wymagania i instalacja

1. Utwórz i aktywuj środowisko wirtualne:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Linux / macOS
   # .venv\Scripts\activate       # Windows

```

2. Zainstaluj zależności:
```bash
pip install -r requirements.txt

```


*(Wymagane główne paczki: `numpy`, `pandas`, `pyarrow`, `matplotlib`, `requests`, `python-dotenv`, `streamlit`, `pytest`)*

## Konfiguracja API

Utwórz plik `.env` w głównym katalogu projektu i dodaj swój klucz Alpha Vantage:

```env
ALPHA_VANTAGE_KEY_FREE=twoj_klucz_api

```

## Uruchomienie aplikacji (GUI)

Z głównego katalogu projektu:

```bash
streamlit run app.py

```

## Uruchamianie pojedynczych modułów (CLI)

Skrypty uruchamiaj z katalogu głównego z flagą `-m`:

```bash
# Pobranie dziennych notowań (archiwum w raw/, dane do analizy w processed/)
python -m src.data.download --source yfinance --symbol IBM
python -m src.data.download --source alpha_vantage --symbol IBM
python -m src.data.download --source dukascopy --symbol EUR-USD
```

## Źródła danych

| Źródło | Klucz | Ceny skorygowane | Uwagi |
|---|---|---|---|
| Yahoo Finance (`yfinance`) | — | tak (domyślnie) | darmowe, długa historia; nieoficjalne API, bywa zawodne |
| Alpha Vantage | `ALPHA_VANTAGE_KEY_FREE` w `.env` | opcja (może wymagać planu premium) | darmowy plan: niski limit, ceny nieskorygowane |
| Dukascopy (`dukascopy-python`) | — | nie dotyczy (forex, metale, indeksy, krypto); akcje/ETF: nieznane | świece dzienne UTC od 2000 r., cena BID lub ASK, wolumen tickowy; forex 5×24 h |

- Każde pobranie trafia do archiwum `raw/{źródło}/{SYMBOL}_{RRRR-MM-DD_GGMMSS}.parquet` (+ `.json` z surową odpowiedzią) i nie jest kasowane.
- Dane do analizy: `processed/{źródło}_{SYMBOL}_daily.parquet` + `.json` z opisem (źródło, korekta cen, zakres dat, data pobrania).
- **Bezpiecznik:** nowe pobranie nie zastąpi danych do analizy, jeśli obejmuje krótszy okres albo jest nieskorygowane zamiast skorygowanego. W panelu bocznym pojawia się wtedy „Zastąp mimo to” / „Zostaw obecne”.
- **Nowe źródło** = nowy plik w `src/data/sources/` z funkcją `@register_source` (przykład w `src/data/source_registry.py`).
- Stare pliki `raw/{SYMBOL}_daily.json` i `processed/{SYMBOL}_daily.parquet` nie są już używane.

## Zakres skal i zapis ustawień

- **Zakres dopasowania (Pełne MF-DFA i Shuffling):** w panelu bocznym, sekcja „Detrending i skale”, opcja „Własny zakres dopasowania skal” (s_min, s_max). F_q(s) liczy się szerzej, a h(q) dopasowuje tylko w wybranym zakresie. Na wykresie F_q(s) zakres jest zaznaczony szarym tłem, a dopasowane proste liniami przerywanymi.
- **Rolling DFA:** liczba skal w oknie i opcjonalny własny zakres skal. Aplikacja pokazuje liczbę unikalnych skal i ostrzega, gdy jest ich mniej niż 8. Klucz cache obejmuje instrument, zakres dat, odcisk danych i wszystkie parametry (patrz „Nazewnictwo”).
- **Zapis i wczytanie ustawień:** sekcja „Zapis i wczytanie ustawień” na górze panelu bocznego. Plik JSON zawiera parametry danych i analizy oraz wybór i układ wykresów (bez wyników obliczeń). Nowy parametr GUI trafi do pliku po dopisaniu jego klucza w `src/ui/user_settings.py`.

## Dodawanie nowych wykresów (panele)

Zakładka **Pełne MF-DFA** ma menu z checkboxami: wybierasz wykresy, ich kolejność (strzałki), liczbę kolumn, szerokość figury w cm, proporcje, czcionkę, etykiety (a), (b)… oraz format pobrania (PNG/PDF/SVG, jedna figura albo ZIP z osobnymi plikami). Pobierane są dokładnie wyświetlone wykresy w wybranym układzie.

Nowy wykres = nowy plik w `src/visualization/panels/` (pliki zaczynające się od `_` są pomijane). Aplikacja wykrywa go sama, bez zmian w innych plikach:

```python
# src/visualization/panels/moja_analiza.py
from src.visualization.panel_registry import MFDFAPanelData, register_panel

@register_panel("moj_wykres", "Mój wykres", group="mfdfa", order=200, default=False)
def draw_moj_wykres(ax, data: MFDFAPanelData) -> None:
    # data.result – wynik MF-DFA, data.series – szereg log-zwrotów, data.instrument – nazwa
    ax.plot(data.result.q_values, data.result.hq)
    ax.set_xlabel("$q$")
```

Funkcja rysuje na jednej osi `ax` i nie ustawia tytułu (tytuł i etykietę dodaje aplikacja). Nie wpisuj na sztywno `markersize=...`: rozmiar punktów ustawia GUI (globalnie w „Układ i eksport” albo osobno dla wykresu przyciskiem ustawień obok jego nazwy). Klucz musi być unikalny. Cięższe obliczenia warto opakować w `@st.cache_data` albo funkcję w `src/analysis/`.

## Wiarygodność wyników

- **Ostrzeżenia MF-DFA** (`reliability_warnings` w `src/analysis/mfdfa.py`): szereg krótszy niż 1000 próbek, zakres dopasowania węższy niż jedna dekada (s_max/s_min < 10), mniej niż 10 skal w dopasowaniu. Progi są orientacyjne.
- **Test Shuffling:** domyślnie 100 surogatów (do 1000), wybór seeda, empiryczna p-wartość dla Δα: `(1 + k) / (1 + n)`, gdzie k to liczba surogatów z Δα ≥ Δα oryginału. Najmniejsze osiągalne p to 1/(n+1).
- **„Pobierz”** zawsze odpytuje API; dane z pliku są zapamiętywane tylko do czasu jego nadpisania.

## Nazewnictwo

**Kod:** małe litery z podkreślnikami, jeden plik = jeden temat, nazwa to rzeczownik od tematu (nie czasownik). Testy odpowiadają modułom: `src/.../x.py` → `tests/test_x.py`.

**Pliki wynikowe** (funkcja `file_stem` w `src/naming.py`):

```text
{instrument}_{analiza}_{od}_{do}_{parametr-wartość}..._{skrót}.{rozszerzenie}
```

- części rozdziela `_`, nazwę parametru od wartości `-`; daty w formacie `RRRR-MM-DD`; pełne nazwy parametrów (`win`, `step`, `deg`, `fit`, `surr`),
- `skrót` to 6 znaków liczonych z kompletu parametrów i odcisku danych (tylko w cache); pełne parametry leżą obok w pliku `.json`,
- syntetyczny szereg ma nazwę z wszystkim, co go wyznacza: `fgn-H0.70-N2048-seed42`.

| Co | Przykład |
|---|---|
| Cache Rolling DFA | `analytics/IBM_rolling_2015-01-02_2024-12-31_win-250_step-5_deg-1_3f9a2c.parquet` (+ `.json`) |
| Eksport MF-DFA | `IBM_mfdfa_2015-01-02_2024-12-31_deg-1_fit-20-200.png` (ZIP: `…_panels.zip`) |
| Eksport Rolling | `IBM_rolling_…_win-250_step-5_deg-1.png`, `IBM_rolling-hist_….png` |
| Eksport Shuffling | `IBM_shuffling_…_deg-1_surr-15.png` |
| Ustawienia | `settings_2026-12-19_1840.json` |
| Dane | `raw/IBM_daily.json`, `processed/IBM_daily.parquet` |

## Struktura projektu

```text
finance_analysis/
├── app.py                     # Punkt startowy aplikacji Streamlit
├── raw/                       # Surowe pliki JSON z API
├── processed/                 # Oczyszczone szeregi czasowe (.parquet)
├── analytics/                 # Cache wyników Rolling DFA (.parquet + .json) i wyniki MF-DFA (.npz)
├── src/
│   ├── paths.py               # Ścieżki katalogów projektu
│   ├── naming.py              # Konwencja nazw plików wynikowych
│   ├── data/                  # Rejestr źródeł (source_registry.py), archiwum i bezpiecznik (store.py),
│   │   │                      # pobieranie z wiersza poleceń (download.py)
│   │   └── sources/           # Źródła danych wykrywane automatycznie (yahoo_finance.py, alpha_vantage.py, dukascopy.py)
│   ├── analysis/              # mfdfa.py, rolling.py, shuffling.py, synthetic.py (fGn/fBm), cache.py
│   ├── visualization/         # figures_mfdfa.py, figures_rolling.py, figures_shuffling.py,
│   │   │                      # rejestr paneli (panel_registry.py), układ i eksport (compose.py)
│   │   └── panels/            # Panele wykresów wykrywane automatycznie
│   └── ui/                    # Zakładki (tab_*.py), panel boczny (sidebar.py, data_source.py), menu wykresów
│                              # (panel_board.py), ustawienia użytkownika (user_settings.py)
└── tests/                     # Testy automatyczne (pytest), test_<moduł>.py
```

## Wizualizacja struktury projektu

[![Architecture diagram of kczyzowicz/market_analysis](https://gitdiagram.com/kczyzowicz/market_analysis/diagram.png)](https://gitdiagram.com/kczyzowicz/market_analysis?utm_source=readme&utm_medium=picture)
