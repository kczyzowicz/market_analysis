import numpy as np
import pandas as pd
import streamlit as st

from src.analysis.mfdfa import MFDFAResult, reliability_warnings, run_mfdfa
from src.naming import date_bounds, file_stem
from src.ui.components import section_header
from src.ui.panel_board import render_panel_board
from src.ui.sidebar import AppContext
from src.visualization.panel_registry import MFDFAPanelData


@st.cache_data(show_spinner=False)
def _cached_mfdfa(values: np.ndarray, **mfdfa_kwargs) -> MFDFAResult:
    """Cache wyniku: zmiana wyboru/układu wykresów nie przelicza MF-DFA od nowa."""
    return run_mfdfa(values, **mfdfa_kwargs)


def render_mfdfa_tab(ctx: AppContext) -> None:
    section_header(
        "Pełna analiza MF-DFA",
        "Funkcje fluktuacji F_q(s), uogólniony wykładnik Hursta h(q), wykładnik masowy τ(q) "
        "oraz spektrum multifraktalne f(α) dla całego wybranego szeregu.",
    )

    try:
        with st.spinner("Obliczanie MF-DFA…"):
            res = _cached_mfdfa(ctx.series.values, **ctx.mfdfa_kwargs)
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

    for msg in reliability_warnings(res, int(np.isfinite(ctx.series.values).sum())):
        st.warning(msg, icon=":material/warning:")

    n_fit = int(np.sum(res.fit_mask))
    st.caption(
        f"Dopasowanie h(q): s od **{res.fit_s_min:g}** do **{res.fit_s_max:g}** · "
        f"skal w dopasowaniu: **{n_fit}** z {len(res.scales)}"
    )

    render_panel_board(
        "mfdfa",
        MFDFAPanelData(result=res, instrument=ctx.instrument_name, series=ctx.series),
        file_stem=file_stem(
            ctx.instrument_name, "mfdfa", *date_bounds(ctx.series.index),
            deg=ctx.deg, fit=(res.fit_s_min, res.fit_s_max),
        ),
        default_title=f"Analiza MF-DFA: {ctx.instrument_name}",
    )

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
