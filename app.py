import streamlit as st

from src.ui.user_settings import apply_uploaded_settings, render_settings_box, render_settings_download
from src.ui.sidebar import render_sidebar
from src.ui.tab_mfdfa import render_mfdfa_tab
from src.ui.tab_rolling import render_rolling_tab
from src.ui.tab_shuffling import render_shuffling_tab

st.set_page_config(
    page_title="Analiza MF-DFA",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Analiza multifraktalna (MF-DFA) danych rynkowych")

# Wczytanie ustawień z pliku musi nastąpić przed utworzeniem widżetów
apply_uploaded_settings()
settings_slot = render_settings_box()

ctx = render_sidebar()

if len(ctx.series) > 0:
    start, end = ctx.series.index.min(), ctx.series.index.max()
    st.caption(
        f"Instrument: **{ctx.instrument_name}** · próbek: **{len(ctx.series)}** · "
        f"zakres: **{start:%Y-%m-%d} – {end:%Y-%m-%d}** · deg = **{ctx.deg}** · "
        f"skal: **{ctx.num_scales}** · q ∈ [{ctx.q_values.min():g}, {ctx.q_values.max():g}]"
    )
else:
    st.error("Brak danych w wybranym zakresie. Zmień zakres dat w panelu bocznym.")
    render_settings_download(settings_slot)
    st.stop()

tab1, tab2, tab3 = st.tabs([
    "Pełne MF-DFA",
    "Okno przesuwne (Rolling DFA)",
    "Test surogatowy (Shuffling)",
])

with tab1:
    render_mfdfa_tab(ctx)

with tab2:
    render_rolling_tab(ctx)

with tab3:
    render_shuffling_tab(ctx)

render_settings_download(settings_slot)
