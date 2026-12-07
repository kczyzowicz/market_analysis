import numpy as np
import streamlit as st

from src.analysis.MFDFA import run_mfdfa
from src.ui.components import show_plot_with_download
from src.ui.sidebar import AppContext
from src.visualization.get_figure import plot_mfdfa_summary


def render_mfdfa_tab(ctx: AppContext) -> None:
    try:
        res = run_mfdfa(
            ctx.series.values,
            q_values=ctx.q_values,
            deg=ctx.deg,
            num_scales=ctx.num_scales,
        )

        idx_q2 = int(np.argmin(np.abs(res.q_values - 2.0)))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Wykładnik Hursta h(2)", f"{res.hq[idx_q2]:.3f}")
        c2.metric("Szerokość spektrum Δα", f"{res.delta_alpha:.3f}")
        c3.metric("Asymetria A_α", f"{res.asymmetry:.3f}")
        c4.metric("Średnie R²", f"{np.nanmean(res.r2):.4f}")

        fig = plot_mfdfa_summary(res, instrument=ctx.instrument_name)
        show_plot_with_download(fig, filename=f"{ctx.instrument_name}_mfdfa.png", key="dl_mfdfa")
    except ValueError as e:
        st.warning(f"Nie można policzyć MF-DFA dla obecnych parametrów: {e}")