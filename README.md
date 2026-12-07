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
# Pobranie surowych danych JSON do folderu raw/
python -m src.downloaders.fetch_data

# Czyszczenie danych, obliczenie log_return i zapis do processed/ (.parquet)
python -m src.processing.json_to_parquet

```

## Struktura projektu

```text
finance_analysis/
├── app.py                     # Punkt startowy aplikacji Streamlit
├── pytest.ini                 # Konfiguracja ścieżek dla pytest
├── raw/                       # Surowe pliki JSON z API
├── processed/                 # Oczyszczone szeregi czasowe (.parquet)
├── analytics/                 # Cache wyników Rolling DFA i analiz (.parquet / .npz)
├── src/
│   ├── config.py              # Centralne ścieżki projektu
│   ├── downloaders/           # Pobieranie danych rynkowych (fetch_data.py)
│   ├── processing/            # Konwersja JSON -> Parquet (json_to_parquet.py)
│   ├── analysis/              # Algorytm MF-DFA, generator fGn/fBm, cache (MFDFA.py, synthetic.py, storage.py)
│   ├── visualization/         # Generowanie obiektów Figure (get_figure.py)
│   └── ui/                    # Komponenty i zakładki interfejsu Streamlit
└── tests/                     # Testy automatyczne (pytest)

```