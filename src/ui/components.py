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

    col_s, col_n = container.columns([2, 1])
    col_s.slider(label, min_val, max_val, step=step, key=sld_key, on_change=_sync_from_slider)
    col_n.number_input(
        label,
        min_value=min_val,
        max_value=max_val,
        step=step,
        key=num_key,
        on_change=_sync_from_num,
        label_visibility="hidden",
    )
    return st.session_state[sld_key]


def show_plot_with_download(fig: Figure, filename: str, key: str) -> None:
    """Wyświetla wykres, dodaje przycisk pobrania PNG (300 DPI) i zwalnia pamięć."""
    st.pyplot(fig)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    st.download_button(
        label=f"Zapisz wykres ({filename})",
        data=buf.getvalue(),
        file_name=filename,
        mime="image/png",
        key=key,
    )