import streamlit as st

from src.ui.sidebar import render_sidebar
from src.ui.tab_mfdfa import render_mfdfa_tab
from src.ui.tab_rolling import render_rolling_tab
from src.ui.tab_shuffling import render_shuffling_tab

st.set_page_config(page_title="Analiza MF-DFA", layout="wide")
st.title("Analiza Multifraktalna (MF-DFA) Danych Rynkowych")

ctx = render_sidebar()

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