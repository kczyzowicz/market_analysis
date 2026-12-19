"""Zapis i wczytanie ustawień aplikacji (parametry analizy, wybór i układ wykresów) w pliku JSON.

Ustawienia to wartości widżetów w ``st.session_state``. Zapisywane są tylko klucze z listy
poniżej oraz ustawienia menu wykresów (prefiks grupy paneli, np. ``mfdfa_``). Nowy parametr
w GUI trafi do pliku po dopisaniu jego klucza do ``PERSISTED_KEYS`` albo ``SYNCED_SLIDERS``.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any, MutableMapping

SETTINGS_FORMAT = "mfdfa-settings"
SETTINGS_VERSION = 1

# Suwaki z polem liczbowym (synced_slider): w stanie są dwa klucze <nazwa>_sld i <nazwa>_num
SYNCED_SLIDERS = (
    "n_samples", "hurst_true",                     # fGn
    "deg", "num_scales", "q_min", "q_max", "q_steps",  # MF-DFA
    "win", "step", "roll_num_scales",              # Rolling DFA
    "n_surr",                                      # Shuffling
)

PERSISTED_KEYS = (
    "source_mode", "data_source", "ticker", "date_range", "fgn_seed",
    "fit_custom", "fit_s_min", "fit_s_max",
    "roll_scale_custom", "roll_s_min", "roll_s_max",
    "shuff_seed",
)

# Grupy menu wykresów (panel_board) — zapisywane są wszystkie ich ustawienia oprócz przycisków
PANEL_GROUPS = ("mfdfa",)
_PANEL_BUTTON_PARTS = ("_up_", "_down_")
_PANEL_BUTTON_SUFFIXES = ("_all", "_none", "_download")

_DATE_KEYS = ("date_range",)


# Opcje źródeł danych (checkboxy src_<źródło>_<opcja>)
SOURCE_OPTION_PREFIX = "src_"


def _is_prefixed_setting(key: str) -> bool:
    if key.startswith(SOURCE_OPTION_PREFIX):
        return True
    if not any(key.startswith(f"{g}_") for g in PANEL_GROUPS):
        return False
    if any(part in key for part in _PANEL_BUTTON_PARTS):
        return False
    return not key.endswith(_PANEL_BUTTON_SUFFIXES)


def _to_json_value(key: str, value: Any) -> Any:
    if key in _DATE_KEYS:
        return [d.isoformat() for d in value]
    if isinstance(value, tuple):
        return list(value)
    return value


def _from_json_value(key: str, value: Any) -> Any:
    if key in _DATE_KEYS:
        return tuple(dt.date.fromisoformat(v) for v in value)
    return value


def collect_settings(state: MutableMapping[str, Any]) -> dict[str, Any]:
    """Zbiera bieżące ustawienia ze stanu aplikacji (tylko klucze, które istnieją)."""
    out: dict[str, Any] = {}
    for name in SYNCED_SLIDERS:
        if f"{name}_sld" in state:
            out[name] = state[f"{name}_sld"]
    for key in PERSISTED_KEYS:
        if key in state and state[key] is not None:
            out[key] = _to_json_value(key, state[key])
    for key in sorted(k for k in state.keys() if isinstance(k, str) and _is_prefixed_setting(k)):
        value = state[key]
        if isinstance(value, (bool, int, float, str, list)) or value is None:
            out[key] = value
    return out


def settings_to_json(state: MutableMapping[str, Any]) -> str:
    payload = {
        "format": SETTINGS_FORMAT,
        "version": SETTINGS_VERSION,
        "saved_at": dt.datetime.now().isoformat(timespec="seconds"),
        "settings": collect_settings(state),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def apply_settings(state: MutableMapping[str, Any], text: str | bytes) -> tuple[int, list[str]]:
    """Wpisuje ustawienia z JSON do stanu. Zwraca (liczba wczytanych, pominięte klucze).

    Rzuca ValueError, gdy plik nie jest plikiem ustawień tej aplikacji.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"To nie jest poprawny plik JSON: {e}") from e
    if not isinstance(payload, dict) or payload.get("format") != SETTINGS_FORMAT:
        raise ValueError("To nie jest plik ustawień tej aplikacji.")
    settings = payload.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("Plik ustawień jest uszkodzony (brak sekcji 'settings').")

    applied, skipped = 0, []
    for key, value in settings.items():
        if key in SYNCED_SLIDERS:
            state[f"{key}_sld"] = value
            state[f"{key}_num"] = value
        elif key in PERSISTED_KEYS or _is_prefixed_setting(key):
            try:
                state[key] = _from_json_value(key, value)
            except (TypeError, ValueError):
                skipped.append(key)
                continue
        else:
            skipped.append(key)
            continue
        applied += 1
    return applied, skipped


# --- Streamlit ---------------------------------------------------------------

_UPLOAD_KEY = "settings_file"
_APPLIED_KEY = "_settings_applied_file_id"
_MESSAGE_KEY = "_settings_message"


def apply_uploaded_settings() -> None:
    """Wczytuje ustawienia z przesłanego pliku. Wywołać na początku skryptu, przed widżetami."""
    import streamlit as st

    uploaded = st.session_state.get(_UPLOAD_KEY)
    if uploaded is None or st.session_state.get(_APPLIED_KEY) == uploaded.file_id:
        return
    st.session_state[_APPLIED_KEY] = uploaded.file_id
    try:
        applied, skipped = apply_settings(st.session_state, uploaded.getvalue())
    except ValueError as e:
        st.session_state[_MESSAGE_KEY] = ("error", str(e))
        return
    msg = f"Wczytano {applied} ustawień z pliku {uploaded.name}."
    if skipped:
        msg += f" Pominięto nieznane: {', '.join(skipped)}."
    st.session_state[_MESSAGE_KEY] = ("success", msg)


def render_settings_box():
    """Zwijana sekcja ustawień na górze panelu bocznego z polem wczytania pliku.

    Pole wczytania jest tworzone od razu, żeby działało nawet wtedy, gdy dalsza część aplikacji
    się zatrzyma (np. brak danych). Przycisk zapisu dodaje później ``render_settings_download``.
    """
    import streamlit as st

    box = st.sidebar.expander("Zapis i wczytanie ustawień", icon=":material/settings:")
    with box:
        st.file_uploader(
            "Wczytaj ustawienia (JSON)", type=["json"], key=_UPLOAD_KEY,
            help="Po wczytaniu wyniki Rolling DFA i Shuffling trzeba uruchomić ponownie.",
        )
        message = st.session_state.get(_MESSAGE_KEY)
        if message:
            kind, text = message
            (st.success if kind == "success" else st.error)(text)
        download_slot = st.empty()
    return download_slot


def render_settings_download(slot) -> None:
    """Przycisk zapisu. Wywołać na końcu skryptu, żeby objął ustawienia ze wszystkich zakładek."""
    import streamlit as st

    slot.download_button(
        "Zapisz ustawienia (JSON)",
        data=settings_to_json(st.session_state),
        file_name=f"settings_{dt.datetime.now():%Y-%m-%d_%H%M}.json",
        mime="application/json",
        icon=":material/save:",
        on_click="ignore",
        width="stretch",
        help="Parametry danych i analizy oraz wybór i układ wykresów. Wyniki obliczeń nie są zapisywane.",
    )
