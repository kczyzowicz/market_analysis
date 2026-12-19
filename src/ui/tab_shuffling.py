import numpy as np
import streamlit as st

from src.analysis.mfdfa import reliability_warnings
from src.analysis.shuffling import MIN_RECOMMENDED_SURROGATES, run_shuffling_test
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
        col_n, col_seed = st.columns(2, gap="large")
        n_surr = int(synced_slider(
            "Liczba surogatów", 10, 1000, MIN_RECOMMENDED_SURROGATES, step=10, key="n_surr", container=col_n,
            help=f"Do wniosków zalecane co najmniej {MIN_RECOMMENDED_SURROGATES}. "
                 "Najmniejsze osiągalne p to 1/(n+1).",
        ))
        st.session_state.setdefault("shuff_seed", 42)
        seed = int(col_seed.number_input(
            "Seed losowania", step=1, key="shuff_seed",
            help="Zmień, żeby sprawdzić, czy wynik nie zależy od konkretnego losowania",
        ))
        if n_surr < MIN_RECOMMENDED_SURROGATES:
            st.warning(
                f"{n_surr} surogatów to za mało do wniosków (zalecane co najmniej {MIN_RECOMMENDED_SURROGATES}). "
                "Pasmo ±2σ i p-wartość będą niestabilne.", icon=":material/warning:",
            )
        run = st.button("Uruchom test Shuffling", type="primary", icon=":material/play_arrow:")

    if run:
        progress_bar = st.progress(0.0, text="Obliczanie surogatów…")
        try:
            shuff = run_shuffling_test(
                ctx.series.values,
                n_surrogates=n_surr,
                seed=seed,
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
            "seed": seed,
            "n": int((~ctx.series.isna()).sum()),
            "deg": ctx.deg,
            "dates": date_bounds(ctx.series.index),
        }

    saved = st.session_state.get(_STATE_KEY)
    if saved is None:
        st.info("Wybierz liczbę surogatów i kliknij **Uruchom test Shuffling**.", icon=":material/info:")
        return

    shuff = saved["result"]
    st.caption(
        f"Wynik dla: **{saved['instrument']}** · surogatów: {saved['n_surr']} · "
        f"seed = {saved.get('seed', '?')} · deg = {saved['deg']}"
    )
    for msg in reliability_warnings(shuff.original, saved.get("n", 0)):
        st.warning(msg, icon=":material/warning:")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Δα (oryginał)", f"{shuff.original.delta_alpha:.3f}", border=True)
    c2.metric("Δα (shuffled, średnia ± std)", f"{shuff.delta_alpha_mean:.3f} ± {shuff.delta_alpha_std:.3f}", border=True)
    c3.metric("A_α (oryginał)", f"{shuff.original.asymmetry:.3f}", border=True)
    c4.metric("A_α (shuffled, średnia)", f"{shuff.asymmetry_mean:.3f}", border=True)

    p = shuff.delta_alpha_p_value
    if np.isfinite(p):
        verdict = (
            "Δα oryginału jest istotnie większe niż surogatów (p < 0.05): istotna część multifraktalności "
            "pochodzi z korelacji czasowych (tasowanie ją niszczy)."
            if p < 0.05 else
            "Δα oryginału nie odstaje istotnie od surogatów (p ≥ 0.05): multifraktalności nie da się "
            "przypisać korelacjom czasowym; może wynikać z rozkładu (grube ogony)."
        )
        st.metric(
            "p-wartość dla Δα (test jednostronny)", f"{p:.4f}", border=True,
            help="Odsetek surogatów z Δα ≥ Δα oryginału, (1 + k) / (1 + n). "
                 f"Najmniejsze możliwe p przy {shuff.n_surrogates} surogatach: {1 / (shuff.n_surrogates + 1):.4f}.",
        )
        st.caption(verdict)

    fig_s = plot_shuffling_comparison(shuff, instrument=saved["instrument"])
    show_plot_with_download(
        fig_s,
        filename=file_stem(
            saved["instrument"], "shuffling", *saved.get("dates", (None, None)),
            deg=saved["deg"], surr=saved["n_surr"],
        ) + ".png",
        key="dl_shuff",
    )
