import io
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import streamlit as st


def synced_slider(
    label: str,
    min_val: int | float,
    max_val: int | float,
    default: int | float,
    step: int | float,
    key: str,
    container=st.sidebar,
    help: str | None = None,
) -> int | float:
    """Zsynchronizowany suwak oraz pole liczbowe do wpisywania wartości z klawiatury."""
    sld_key = f"{key}_sld"
    num_key = f"{key}_num"

    if sld_key not in st.session_state:
        st.session_state[sld_key] = default
    if num_key not in st.session_state:
        st.session_state[num_key] = default

    # Zabezpieczenie przy dynamicznej zmianie granic (np. zmiana długości szeregu)
    clamped = max(min_val, min(max_val, st.session_state[sld_key]))
    st.session_state[sld_key] = clamped
    st.session_state[num_key] = clamped

    def _sync_from_slider():
        st.session_state[num_key] = st.session_state[sld_key]

    def _sync_from_num():
        st.session_state[sld_key] = st.session_state[num_key]

    col_s, col_n = container.columns([2, 1], vertical_alignment="bottom")
    col_s.slider(
        label, min_val, max_val, step=step, key=sld_key, on_change=_sync_from_slider, help=help
    )
    col_n.number_input(
        label,
        min_value=min_val,
        max_value=max_val,
        step=step,
        key=num_key,
        on_change=_sync_from_num,
        label_visibility="collapsed",
    )
    return st.session_state[sld_key]


def clamp_state(key: str, lo: int | float, hi: int | float, default: int | float) -> None:
    """Przycina wartość pola w session_state do bieżących granic.

    Potrzebne, gdy granice zależą od danych (N, okno, deg) albo wartość pochodzi z wczytanych
    ustawień — Streamlit zgłasza błąd, gdy wartość widżetu wychodzi poza min/max.
    """
    val = st.session_state.get(key, default)
    st.session_state[key] = type(default)(max(lo, min(hi, val)))


def section_header(title: str, description: str) -> None:
    """Spójny nagłówek zakładki: tytuł i krótki opis."""
    st.subheader(title)
    st.caption(description)


def show_plot_with_download(fig: Figure, filename: str, key: str) -> None:
    """Wyświetla wykres na pełną szerokość, dodaje przycisk pobrania PNG (300 DPI) i zwalnia pamięć."""
    st.pyplot(fig, width="stretch")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    st.download_button(
        label=f"Pobierz PNG ({filename})",
        data=buf.getvalue(),
        file_name=filename,
        mime="image/png",
        key=key,
        icon=":material/download:",
        # Pobranie nie przeładowuje aplikacji, więc wyniki na ekranie nie znikają
        on_click="ignore",
    )
