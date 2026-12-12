import streamlit as st

from src.analysis.storage import get_or_compute_rolling_mfdfa
from src.ui.components import section_header, show_plot_with_download, synced_slider
from src.ui.sidebar import AppContext
from src.visualization.get_figure import plot_alpha_histogram, plot_rolling_dfa

_STATE_KEY = "rolling_result"


def render_rolling_tab(ctx: AppContext) -> None:
    section_header(
        "Okno przesuwne (Rolling DFA)",
        "Kroczący wykładnik Hursta h(2) liczony w oknie przesuwnym; pozwala śledzić zmiany "
        "efektywności rynku w czasie. Wyniki są zapisywane w cache (analytics/).",
    )

    min_win = 50
    max_win = len(ctx.series) // 2

    if max_win <= min_win:
        st.warning(
            f"Za mało danych ({len(ctx.series)} próbek) do analizy Rolling DFA. "
            f"Wymagane jest ponad {min_win * 2} próbek — rozszerz zakres dat lub pobierz pełną historię (outputsize='full')."
        )
        return

    with st.container(border=True):
        col_w, col_s = st.columns(2, gap="large")
        window_size = int(
            synced_slider("Rozmiar okna", min_win, max_win, min(250, max_win), step=10, key="win", container=col_w)
        )
        step_size = int(
            synced_slider("Krok przesunięcia", 1, 50, 5, step=1, key="step", container=col_s)
        )

        col_btn, col_f = st.columns([1, 3], vertical_alignment="center")
        run = col_btn.button("Uruchom Rolling DFA", type="primary", icon=":material/play_arrow:")
        force_recompute = col_f.checkbox(
            "Przelicz na nowo (pomiń cache)", value=False,
            help="Ignoruje zapisany wynik w analytics/ i nadpisuje go nowym",
        )

    if run:
        progress_bar = st.progress(0.0, text="Obliczanie Rolling DFA…")
        try:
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
        except (ValueError, KeyError) as e:
            st.error(f"Nie udało się policzyć Rolling DFA: {e}")
            return
        finally:
            progress_bar.empty()

        if rolling_df.empty:
            st.warning("Rolling DFA nie zwrócił żadnych wyników dla tych parametrów.")
            return

        st.session_state[_STATE_KEY] = {
            "df": rolling_df,
            "price": ctx.price_series.loc[rolling_df.index.min() : rolling_df.index.max()],
            "instrument": ctx.instrument_name,
            "window": window_size,
            "step": step_size,
            "deg": ctx.deg,
        }

    result = st.session_state.get(_STATE_KEY)
    if result is None:
        st.info("Ustaw parametry okna i kliknij **Uruchom Rolling DFA**.", icon=":material/info:")
        return

    st.caption(
        f"Wynik dla: **{result['instrument']}** · okno = {result['window']} · "
        f"krok = {result['step']} · deg = {result['deg']} · punktów: {len(result['df'])}"
    )

    fig_roll = plot_rolling_dfa(
        price_series=result["price"],
        alpha_series=result["df"]["hurst"],
        window=result["window"],
        step=result["step"],
        deg=result["deg"],
        instrument=result["instrument"],
    )
    show_plot_with_download(
        fig_roll,
        filename=f"{result['instrument']}_rolling_w{result['window']}.png",
        key="dl_roll",
    )

    fig_hist = plot_alpha_histogram(
        alpha_series=result["df"]["hurst"],
        window=result["window"],
        step=result["step"],
        deg=result["deg"],
        instrument=result["instrument"],
    )
    show_plot_with_download(
        fig_hist,
        filename=f"{result['instrument']}_hist_w{result['window']}.png",
        key="dl_hist",
    )
