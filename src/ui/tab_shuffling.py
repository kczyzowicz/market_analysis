import streamlit as st

from src.analysis.shuffling import run_shuffling_test
from src.ui.components import section_header, show_plot_with_download, synced_slider
from src.naming import date_bounds, file_stem
from src.ui.sidebar import AppContext
from src.visualization.figures_shuffling import plot_shuffling_comparison

_STATE_KEY = "shuffling_result"


def render_shuffling_tab(ctx: AppContext) -> None:
    section_header(
        "Test surogatowy (Shuffling)",
        "Porównanie oryginału z losowo przetasowanymi surogatami: tasowanie niszczy korelacje "
        "czasowe, a zachowuje rozkład zwrotów (grube ogony).",
    )

    with st.container(border=True):
        col_n, _ = st.columns(2, gap="large")
        n_surr = int(
            synced_slider("Liczba surogatów", 5, 50, 15, step=1, key="n_surr", container=col_n)
        )
        run = st.button("Uruchom test Shuffling", type="primary", icon=":material/play_arrow:")

    if run:
        progress_bar = st.progress(0.0, text="Obliczanie surogatów…")
        try:
            shuff = run_shuffling_test(
                ctx.series.values,
                n_surrogates=n_surr,
                progress_callback=progress_bar.progress,
                **ctx.mfdfa_kwargs,
            )
        except ValueError as e:
            st.error(f"Nie udało się przeprowadzić testu Shuffling: {e}")
            return
        finally:
            progress_bar.empty()

        st.session_state[_STATE_KEY] = {
            "result": shuff,
            "instrument": ctx.instrument_name,
            "n_surr": n_surr,
            "deg": ctx.deg,
            "dates": date_bounds(ctx.series.index),
        }

    saved = st.session_state.get(_STATE_KEY)
    if saved is None:
        st.info("Wybierz liczbę surogatów i kliknij **Uruchom test Shuffling**.", icon=":material/info:")
        return

    shuff = saved["result"]
    st.caption(
        f"Wynik dla: **{saved['instrument']}** · surogatów: {saved['n_surr']} · deg = {saved['deg']}"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Δα (oryginał)", f"{shuff.original.delta_alpha:.3f}", border=True)
    c2.metric("Δα (shuffled, średnia ± std)", f"{shuff.delta_alpha_mean:.3f} ± {shuff.delta_alpha_std:.3f}", border=True)
    c3.metric("A_α (oryginał)", f"{shuff.original.asymmetry:.3f}", border=True)
    c4.metric("A_α (shuffled, średnia)", f"{shuff.asymmetry_mean:.3f}", border=True)

    fig_s = plot_shuffling_comparison(shuff, instrument=saved["instrument"])
    show_plot_with_download(
        fig_s,
        filename=file_stem(
            saved["instrument"], "shuffling", *saved.get("dates", (None, None)),
            deg=saved["deg"], surr=saved["n_surr"],
        ) + ".png",
        key="dl_shuff",
    )
