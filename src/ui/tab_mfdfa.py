import numpy as np
import pandas as pd
import streamlit as st

from src.analysis.MFDFA import run_mfdfa
from src.ui.components import section_header, show_plot_with_download
from src.ui.sidebar import AppContext
from src.visualization.get_figure import plot_mfdfa_summary


def render_mfdfa_tab(ctx: AppContext) -> None:
    section_header(
        "Pełna analiza MF-DFA",
        "Funkcje fluktuacji F_q(s), uogólniony wykładnik Hursta h(q), wykładnik masowy τ(q) "
        "oraz spektrum multifraktalne f(α) dla całego wybranego szeregu.",
    )

    try:
        with st.spinner("Obliczanie MF-DFA…"):
            res = run_mfdfa(
                ctx.series.values,
                q_values=ctx.q_values,
                deg=ctx.deg,
                num_scales=ctx.num_scales,
            )
    except ValueError as e:
        st.warning(f"Nie można policzyć MF-DFA dla obecnych parametrów: {e}")
        return

    # Etykieta z faktycznym q najbliższym 2 (siatka q nie musi zawierać dokładnie 2)
    idx_q2 = int(np.argmin(np.abs(res.q_values - 2.0)))
    q_near_2 = res.q_values[idx_q2]
    h_label = "h(2)" if np.isclose(q_near_2, 2.0) else f"h(q={q_near_2:.2f})"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"Wykładnik Hursta {h_label}", f"{res.hq[idx_q2]:.3f}", border=True,
        help="0.5 – brak pamięci, > 0.5 – persystencja, < 0.5 – antypersystencja",
    )
    c2.metric(
        "Szerokość spektrum Δα", f"{res.delta_alpha:.3f}", border=True,
        help="Δα = α_max − α_min; większa wartość oznacza silniejszą multifraktalność",
    )
    c3.metric(
        "Asymetria A_α", f"{res.asymmetry:.3f}", border=True,
        help="Asymetria spektrum f(α) w zakresie [-1, 1]",
    )
    c4.metric(
        "Średnie R²", f"{np.nanmean(res.r2):.4f}", border=True,
        help="Średnia jakość dopasowania regresji log-log po wszystkich q",
    )

    fig = plot_mfdfa_summary(res, instrument=ctx.instrument_name)
    show_plot_with_download(fig, filename=f"{ctx.instrument_name}_mfdfa.png", key="dl_mfdfa")

    with st.expander("Tabela wyników dla poszczególnych q", icon=":material/table:"):
        st.dataframe(
            pd.DataFrame({
                "q": res.q_values,
                "h(q)": res.hq,
                "błąd h(q)": res.hq_err,
                "R²": res.r2,
                "τ(q)": res.tau,
                "α": res.alpha,
                "f(α)": res.f_alpha,
            }),
            hide_index=True,
            width="stretch",
        )
