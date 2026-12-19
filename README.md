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

## Zakres skal i zapis ustawień

- **Zakres dopasowania (Pełne MF-DFA i Shuffling):** w panelu bocznym, sekcja „Detrending i skale”, opcja „Własny zakres dopasowania skal” (s_min, s_max). F_q(s) liczy się szerzej, a h(q) dopasowuje tylko w wybranym zakresie. Na wykresie F_q(s) zakres jest zaznaczony szarym tłem, a dopasowane proste liniami przerywanymi.
- **Rolling DFA:** liczba skal w oknie i opcjonalny własny zakres skal. Aplikacja pokazuje liczbę unikalnych skal i ostrzega, gdy jest ich mniej niż 8. Parametry skal są częścią nazwy pliku cache w `analytics/`.
- **Zapis i wczytanie ustawień:** sekcja „Zapis i wczytanie ustawień” na górze panelu bocznego. Plik JSON zawiera parametry danych i analizy oraz wybór i układ wykresów (bez wyników obliczeń). Nowy parametr GUI trafi do pliku po dopisaniu jego klucza w `src/ui/settings.py`.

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
│   ├── visualization/         # Figury (get_figure.py), rejestr paneli (panel_registry.py),
│   │   │                      # składanie układu i eksport (compose.py)
│   │   └── panels/            # Panele wykresów wykrywane automatycznie
│   └── ui/                    # Komponenty i zakładki interfejsu Streamlit
└── tests/                     # Testy automatyczne (pytest)

```