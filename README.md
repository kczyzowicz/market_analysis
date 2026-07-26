# Finance Analysis – DFA (Detrended Fluctuation Analysis) Pipeline

Opis wkrótce
---

## Architektura Projektu


```text
FINANCE_ANALYSIS/
├── .env
├── .gitignore
├── check_project.py        # [in future], sprawdza strukture projektu
├── requirements.txt        # Zależności projektu
├── README.md               # Dokumentacja
├── raw/                    # [RAW] Nieprzetworzone pliki
├── processed/              # [PROCESSED] Wyczyszczone dane w formacie Parquet
├── analytics/              # [ANALYTICS] Wyniki obliczeń DFA
└── src/
    ├── downloaders/        # Skrypty pobierające
    ├── processing/         # Profilowanie, czyszczenie i agregacja danych
    ├── analysis/           # Skrypty wyliczające np. wykładnik Hursta
    └── visualization/      # Generowanie wykresów