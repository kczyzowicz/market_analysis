import streamlit as st

from src.analysis.MFDFA import run_shuffling_test
from src.ui.components import show_plot_with_download, synced_slider
from src.ui.sidebar import AppContext
from src.visualization.get_figure import plot_shuffling_comparison


def render_shuffling_tab(ctx: AppContext) -> None:
    n_surr = int(
        synced_slider("Liczba surogatów", 5, 50, 15, step=1, key="n_surr", container=st)
    )

    if st.button("Uruchom test Shuffling"):
        progress_bar = st.progress(0.0)
        shuff = run_shuffling_test(
            ctx.series.values,
            n_surrogates=n_surr,
            q_values=ctx.q_values,
            deg=ctx.deg,
            num_scales=ctx.num_scales,
            progress_callback=progress_bar.progress,
        )
        progress_bar.empty()

        c1, c2 = st.columns(2)
        c1.metric("Δα (Oryginał)", f"{shuff.original.delta_alpha:.3f}")
        c2.metric("Δα (Shuffled ± std)", f"{shuff.delta_alpha_mean:.3f} ± {shuff.delta_alpha_std:.3f}")

        fig_s = plot_shuffling_comparison(shuff, instrument=ctx.instrument_name)
        show_plot_with_download(
            fig_s,
            filename=f"{ctx.instrument_name}_shuffling.png",
            key="dl_shuff",
        )