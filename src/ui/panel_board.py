"""Uniwersalne menu wyboru i układu wykresów (panele z rejestru) wraz z pobieraniem.

Użycie w zakładce::

    render_panel_board("mfdfa", data, file_stem="IBM_mfdfa_2015-01-02_2024-12-31_deg-1", default_title="Analiza MF-DFA: IBM")

Lista wykresów pochodzi z ``src/visualization/panels/`` — nowe pliki pojawiają się tu same.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

from src.visualization.compose import (
    EXPORT_FORMATS,
    LayoutOptions,
    compose_figure,
    figure_to_bytes,
    layout_problem,
    panels_to_zip,
)
from src.visualization.panel_registry import Panel, get_panels


def _order_key(group: str) -> str:
    return f"{group}_panel_order"


def _check_key(group: str, panel_key: str) -> str:
    return f"{group}_show_{panel_key}"


def _custom_ms_key(group: str, panel_key: str) -> str:
    return f"{group}_ms_custom_{panel_key}"


def _ms_key(group: str, panel_key: str) -> str:
    return f"{group}_ms_{panel_key}"


def _markersize_overrides(group: str, keys: list[str]) -> dict[str, float]:
    """Własne rozmiary punktów tylko dla wykresów z zaznaczoną opcją."""
    return {
        k: float(st.session_state.get(_ms_key(group, k), 5.0))
        for k in keys
        if st.session_state.get(_custom_ms_key(group, k), False)
    }


def _sync_order(group: str, panels: list[Panel]) -> list[str]:
    """Utrzymuje kolejność użytkownika; nowe panele dopisuje na końcu, usunięte pomija."""
    known = [p.key for p in panels]
    order = [k for k in st.session_state.get(_order_key(group), []) if k in known]
    order += [k for k in known if k not in order]
    st.session_state[_order_key(group)] = order
    for p in panels:
        st.session_state.setdefault(_check_key(group, p.key), p.default)
    return order


def _move(group: str, key: str, delta: int) -> None:
    order = st.session_state[_order_key(group)]
    i = order.index(key)
    j = i + delta
    if 0 <= j < len(order):
        order[i], order[j] = order[j], order[i]


def _set_all(group: str, keys: list[str], value: bool) -> None:
    for k in keys:
        st.session_state[_check_key(group, k)] = value


def _render_panel_picker(group: str, panels_by_key: dict[str, Panel], order: list[str]) -> None:
    b1, b2 = st.columns(2)
    b1.button("Zaznacz wszystkie", key=f"{group}_all", on_click=_set_all, args=(group, order, True),
              width="stretch")
    b2.button("Odznacz wszystkie", key=f"{group}_none", on_click=_set_all, args=(group, order, False),
              width="stretch")

    for i, key in enumerate(order):
        panel = panels_by_key[key]
        c_chk, c_opt, c_up, c_down = st.columns([7, 1, 1, 1], vertical_alignment="center")
        c_chk.checkbox(panel.title, key=_check_key(group, key), help=panel.description or None)
        custom = st.session_state.get(_custom_ms_key(group, key), False)
        with c_opt.popover(
            "", icon=":material/tune:" if not custom else ":material/edit_note:",
            help="Ustawienia tego wykresu" + (" (własny rozmiar punktów)" if custom else ""),
        ):
            st.markdown(f"**{panel.title}**")
            st.checkbox("Własny rozmiar punktów", key=_custom_ms_key(group, key),
                        help="Zaznacz, aby ten wykres nie używał globalnego rozmiaru punktów")
            st.number_input(
                "Rozmiar punktów [pt]", min_value=0.0, max_value=20.0, value=3.0, step=0.5,
                key=_ms_key(group, key), disabled=not st.session_state.get(_custom_ms_key(group, key), False),
            )
        c_up.button(
            "", icon=":material/arrow_upward:", key=f"{group}_up_{key}", disabled=i == 0,
            on_click=_move, args=(group, key, -1), help="Przesuń wyżej (wcześniej w układzie)",
        )
        c_down.button(
            "", icon=":material/arrow_downward:", key=f"{group}_down_{key}", disabled=i == len(order) - 1,
            on_click=_move, args=(group, key, 1), help="Przesuń niżej (później w układzie)",
        )


def _render_layout_controls(group: str, default_title: str) -> LayoutOptions:
    c1, c2 = st.columns(2)
    ncols = c1.number_input(
        "Kolumny", min_value=1, max_value=4, value=2, step=1, key=f"{group}_ncols",
        help="Liczba kolumn siatki; panele wypełniają ją wiersz po wierszu "
             "(przy mniejszej liczbie paneli kolumn jest tyle, ile paneli)",
    )
    width_cm = c2.number_input(
        "Szerokość figury [cm]", min_value=6.0, max_value=50.0, value=17.0, step=0.5, key=f"{group}_width",
        help="Np. 8.5 cm – jedna kolumna czasopisma, 17 cm – pełna szerokość strony",
    )
    c3, c4 = st.columns(2)
    aspect = c3.number_input(
        "Proporcje panelu (wys./szer.)", min_value=0.3, max_value=2.0, value=0.75, step=0.05,
        key=f"{group}_aspect",
    )
    font_size = c4.number_input(
        "Czcionka [pt]", min_value=6.0, max_value=20.0, value=9.0, step=0.5, key=f"{group}_font",
    )
    markersize = st.number_input(
        "Rozmiar punktów [pt]", min_value=0.0, max_value=20.0, value=3.0, step=0.5, key=f"{group}_markersize",
        help="Wspólny dla wszystkich wykresów. Dla pojedynczego wykresu można go nadpisać "
             "przyciskiem ustawień obok jego nazwy. 0 ukrywa punkty.",
    )
    c5, c6, c7 = st.columns(3)
    labels = c5.checkbox("Etykiety (a), (b)…", value=True, key=f"{group}_labels")
    titles = c6.checkbox("Tytuły paneli", value=True, key=f"{group}_titles")
    use_title = c7.checkbox("Tytuł figury", value=False, key=f"{group}_use_suptitle")
    suptitle = None
    if use_title:
        suptitle = st.text_input("Tytuł figury", value=default_title, key=f"{group}_suptitle") or None

    return LayoutOptions(
        ncols=int(ncols),
        width_cm=float(width_cm),
        aspect=float(aspect),
        font_size=float(font_size),
        panel_labels=labels,
        panel_titles=titles,
        suptitle=suptitle,
        markersize=float(markersize),
    )


def render_panel_board(group: str, data: Any, file_stem: str, default_title: str = "") -> None:
    """Menu z checkboxami i układem, figura z wybranych paneli oraz przycisk pobrania."""
    panels = get_panels(group)
    if not panels:
        st.info(f"Brak zarejestrowanych wykresów dla grupy „{group}”.")
        return
    panels_by_key = {p.key: p for p in panels}
    order = _sync_order(group, panels)
    selected_keys = [k for k in order if st.session_state[_check_key(group, k)]]

    with st.expander(
        f"Wybór i układ wykresów ({len(selected_keys)}/{len(order)})", expanded=True, icon=":material/dashboard:"
    ):
        col_pick, col_layout = st.columns([1, 1], gap="large")
        with col_pick:
            st.markdown("**Wykresy** · kolejność = kolejność w układzie")
            _render_panel_picker(group, panels_by_key, order)
        with col_layout:
            st.markdown("**Układ i eksport**")
            layout = _render_layout_controls(group, default_title)
            e1, e2, e3 = st.columns(3)
            fmt = e1.selectbox("Format", list(EXPORT_FORMATS), key=f"{group}_fmt")
            dpi = e2.number_input("DPI", min_value=72, max_value=1200, value=300, step=50, key=f"{group}_dpi",
                                  disabled=fmt != "PNG", help="Dotyczy tylko PNG (PDF i SVG są wektorowe)")
            mode = e3.selectbox("Pobierz jako", ["Jedna figura", "Osobne pliki (ZIP)"], key=f"{group}_mode")

    # Kolejność mogła się zmienić w callbackach przycisków — czytamy stan na nowo
    order = st.session_state[_order_key(group)]
    selected = [panels_by_key[k] for k in order if st.session_state[_check_key(group, k)]]
    layout = replace(layout, markersize_overrides=_markersize_overrides(group, order))
    if not selected:
        st.info("Zaznacz co najmniej jeden wykres w menu powyżej.", icon=":material/info:")
        return

    fig = compose_figure(selected, data, layout)
    try:
        if problem := layout_problem(fig):
            st.warning(problem, icon=":material/aspect_ratio:")
        st.pyplot(fig, width="stretch")
        if mode == "Jedna figura":
            payload = figure_to_bytes(fig, fmt, int(dpi))
            file_name, mime = f"{file_stem}.{fmt.lower()}", EXPORT_FORMATS[fmt]
        else:
            payload = panels_to_zip(selected, data, layout, fmt, int(dpi), prefix=f"{file_stem}_")
            file_name, mime = f"{file_stem}_panels.zip", "application/zip"
    finally:
        plt.close(fig)

    st.download_button(
        label=f"Pobierz wyświetlone wykresy ({file_name})",
        data=payload,
        file_name=file_name,
        mime=mime,
        key=f"{group}_download",
        icon=":material/download:",
        on_click="ignore",
    )
