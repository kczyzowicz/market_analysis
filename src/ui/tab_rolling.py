import streamlit as st

from src.analysis.cache import get_or_compute_rolling_mfdfa
from src.ui.components import clamp_state, section_header, show_plot_with_download, synced_slider
from src.analysis.mfdfa import make_scales
from src.naming import date_bounds, file_stem
from src.ui.sidebar import AppContext
from src.visualization.figures_rolling import plot_alpha_histogram, plot_rolling_dfa

_STATE_KEY = "rolling_result"
_MIN_UNIQUE_SCALES = 8


def _render_window_scales(window_size: int, deg: int) -> dict:
    """Liczba i zakres skal w pojedynczym oknie. Zwraca parametry dla Rolling DFA."""
    auto_lo, auto_hi = max(deg + 2, 10), window_size // 4
    lo_bound, hi_bound = deg + 2, max(deg + 3, window_size // 2)

    c_n, c_lo, c_hi = st.columns(3, gap="large")
    num_scales = int(synced_slider(
        "Liczba skal w oknie", 5, 60, 30, step=1, key="roll_num_scales", container=c_n,
        help="Skale są liczbami całkowitymi, więc przy małym oknie wiele z nich się powtarza",
    ))
    custom = c_lo.checkbox("Własny zakres skal w oknie", key="roll_scale_custom",
                           help=f"Domyślnie od {auto_lo} do okno/4 = {auto_hi}")
    if custom:
        clamp_state("roll_s_min", lo_bound, hi_bound - 1, auto_lo)
        clamp_state("roll_s_max", lo_bound + 1, hi_bound, auto_hi)
        s_min = int(c_lo.number_input("s_min w oknie", min_value=lo_bound, max_value=hi_bound - 1, step=1,
                                      key="roll_s_min"))
        s_max = int(c_hi.number_input("s_max w oknie", min_value=lo_bound + 1, max_value=hi_bound, step=1,
                                      key="roll_s_max"))
    else:
        s_min, s_max = auto_lo, auto_hi

    if s_min >= s_max:
        c_hi.error(f"Nieprawidłowy zakres skal: od {s_min} do {s_max}. Zwiększ okno albo zmień zakres.")
        n_unique = 0
    else:
        n_unique = len(make_scales(s_min, s_max, num_scales))
        c_hi.caption(f"Skale od {s_min} do {s_max} · unikalnych: **{n_unique}**")
    if 0 < n_unique < _MIN_UNIQUE_SCALES:
        st.warning(
            f"Tylko {n_unique} unikalnych skal w oknie: h(2) będzie niestabilne. "
            "Zwiększ okno albo poszerz zakres skal.", icon=":material/warning:",
        )
    return {"num_scales": num_scales, "s_min": s_min if custom else None,
            "s_max": s_max if custom else None, "n_unique": n_unique,
            "range": (s_min, s_max)}


def _scales_caption(scales: dict | None) -> str:
    if not scales:
        return ""
    lo, hi = scales["range"]
    return f" · skale {lo}–{hi} ({scales['n_unique']} unikalnych)"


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
        roll_scales = _render_window_scales(window_size, ctx.deg)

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
                num_scales=roll_scales["num_scales"],
                s_min=roll_scales["s_min"],
                s_max=roll_scales["s_max"],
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
            "scales": roll_scales,
            "dates": date_bounds(ctx.series.index),
        }

    result = st.session_state.get(_STATE_KEY)
    if result is None:
        st.info("Ustaw parametry okna i kliknij **Uruchom Rolling DFA**.", icon=":material/info:")
        return

    st.caption(
        f"Wynik dla: **{result['instrument']}** · okno = {result['window']} · "
        f"krok = {result['step']} · deg = {result['deg']} · punktów: {len(result['df'])}"
        + _scales_caption(result.get("scales"))
    )

    stem_params = dict(win=result["window"], step=result["step"], deg=result["deg"])
    dates = result.get("dates", (None, None))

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
        filename=file_stem(result["instrument"], "rolling", *dates, **stem_params) + ".png",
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
        filename=file_stem(result["instrument"], "rolling-hist", *dates, **stem_params) + ".png",
        key="dl_hist",
    )
