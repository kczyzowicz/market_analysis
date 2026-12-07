import streamlit as st

from src.analysis.storage import get_or_compute_rolling_mfdfa
from src.ui.components import show_plot_with_download, synced_slider
from src.ui.sidebar import AppContext
from src.visualization.get_figure import plot_alpha_histogram, plot_rolling_dfa


def render_rolling_tab(ctx: AppContext) -> None:
    min_win = 50
    max_win = len(ctx.series) // 2

    if max_win <= min_win:
        st.warning(
            f"Za mało danych ({len(ctx.series)} próbek) do analizy Rolling DFA. "
            f"Wymagane jest ponad {min_win * 2} próbek — rozszerz zakres dat lub pobierz pełną historię (outputsize='full')."
        )
        return

    col_w, col_s, col_f = st.columns([2, 2, 1])

    window_size = int(
        synced_slider("Rozmiar okna", min_win, max_win, min(250, max_win), step=10, key="win", container=col_w)
    )
    step_size = int(
        synced_slider("Krok przesunięcia", 1, 50, 5, step=1, key="step", container=col_s)
    )
    force_recompute = col_f.checkbox("Przelicz na nowo", value=False)

    if st.button("Uruchom Rolling DFA"):
        progress_bar = st.progress(0.0)
        rolling_df = get_or_compute_rolling_mfdfa(
            symbol=ctx.instrument_name,
            data_series=ctx.series,
            window_size=window_size,
            step_size=step_size,
            deg=ctx.deg,
            q_values=[2.0],
            force_recompute=force_recompute,
            progress_callback=progress_bar.progress,
        )
        progress_bar.empty()

        fig_roll = plot_rolling_dfa(
            price_series=ctx.price_series.loc[rolling_df.index.min() : rolling_df.index.max()],
            alpha_series=rolling_df["hurst"],
            window=window_size,
            step=step_size,
            deg=ctx.deg,
            instrument=ctx.instrument_name,
        )
        show_plot_with_download(
            fig_roll,
            filename=f"{ctx.instrument_name}_rolling_w{window_size}.png",
            key="dl_roll",
        )

        fig_hist = plot_alpha_histogram(
            alpha_series=rolling_df["hurst"],
            window=window_size,
            step=step_size,
            deg=ctx.deg,
            instrument=ctx.instrument_name,
        )
        show_plot_with_download(
            fig_hist,
            filename=f"{ctx.instrument_name}_hist_w{window_size}.png",
            key="dl_hist",
        )