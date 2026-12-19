import matplotlib
matplotlib.use("Agg")


import io
import zipfile

import matplotlib.pyplot as plt
import pytest

from src.analysis.mfdfa import run_mfdfa
from src.analysis.synthetic import generate_fgn
from src.visualization.compose import (
    LayoutOptions,
    compose_figure,
    figure_to_bytes,
    panel_label,
    panels_to_zip,
)
from src.visualization.panel_registry import MFDFAPanelData, get_panels


@pytest.fixture(scope="module")
def mfdfa_data():
    x = generate_fgn(1024, hurst=0.6, seed=1)
    res = run_mfdfa(x, q_values=[-3.0, -1.0, 0.0, 1.0, 2.0, 3.0], deg=1, num_scales=15)
    return MFDFAPanelData(result=res, instrument="TEST")


@pytest.mark.parametrize("ncols, expected_shape", [(1, (5, 1)), (2, (3, 2)), (3, (2, 3)), (4, (2, 4))])
def test_compose_grid_layout(mfdfa_data, ncols, expected_shape):
    panels = get_panels("mfdfa")[:5]
    fig = compose_figure(panels, mfdfa_data, LayoutOptions(ncols=ncols))
    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible) == 5
    rows, cols = expected_shape
    assert len(fig.axes) == rows * cols
    plt.close(fig)


def test_compose_respects_order_and_labels(mfdfa_data):
    by_key = {p.key: p for p in get_panels("mfdfa")}
    panels = [by_key["mfdfa_spectrum"], by_key["mfdfa_hq"]]
    fig = compose_figure(panels, mfdfa_data, LayoutOptions(ncols=2, panel_labels=True, panel_titles=False))
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles == ["(a)", "(b)"]
    assert fig.axes[0].get_xlabel() == r"$\alpha$"  # spektrum jako pierwsze
    plt.close(fig)


def test_compose_without_panels_raises(mfdfa_data):
    with pytest.raises(ValueError):
        compose_figure([], mfdfa_data)


def test_panel_label_sequence():
    assert panel_label(0) == "(a)"
    assert panel_label(25) == "(z)"
    assert panel_label(26) == "(aa)"


@pytest.mark.parametrize("fmt, magic", [("PNG", b"\x89PNG"), ("PDF", b"%PDF"), ("SVG", b"<?xml")])
def test_export_formats(mfdfa_data, fmt, magic):
    fig = compose_figure(get_panels("mfdfa")[:2], mfdfa_data)
    assert figure_to_bytes(fig, fmt, dpi=72).startswith(magic)
    plt.close(fig)


def test_panels_to_zip(mfdfa_data):
    panels = get_panels("mfdfa")[:3]
    data = panels_to_zip(panels, mfdfa_data, LayoutOptions(ncols=3), "PNG", dpi=72, prefix="X_")
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert names == [f"X_{i + 1:02d}_{p.key}.png" for i, p in enumerate(panels)]


def test_series_panel_without_series_does_not_fail(mfdfa_data):
    by_key = {p.key: p for p in get_panels("mfdfa")}
    fig = compose_figure([by_key["mfdfa_series"]], mfdfa_data)
    plt.close(fig)


def _marker_sizes(ax):
    return {line.get_markersize() for line in ax.get_lines() if line.get_marker() not in (None, "None", "")}


def test_global_markersize_applies_to_all_panels(mfdfa_data):
    by_key = {p.key: p for p in get_panels("mfdfa")}
    panels = [by_key["mfdfa_fluctuations"], by_key["mfdfa_tau"], by_key["mfdfa_spectrum"]]
    fig = compose_figure(panels, mfdfa_data, LayoutOptions(ncols=3, markersize=7.5))
    for ax in fig.axes:
        assert _marker_sizes(ax) == {7.5}
    plt.close(fig)


def test_markersize_override_only_for_selected_panel(mfdfa_data):
    by_key = {p.key: p for p in get_panels("mfdfa")}
    panels = [by_key["mfdfa_tau"], by_key["mfdfa_spectrum"]]
    layout = LayoutOptions(ncols=2, markersize=4.0, markersize_overrides={"mfdfa_spectrum": 9.0})
    fig = compose_figure(panels, mfdfa_data, layout)
    assert _marker_sizes(fig.axes[0]) == {4.0}
    assert _marker_sizes(fig.axes[1]) == {9.0}
    plt.close(fig)


def test_too_small_panels_report_problem_and_do_not_warn_on_save(mfdfa_data, recwarn):
    from src.visualization.compose import layout_problem

    panels = get_panels("mfdfa")
    fig = compose_figure(panels, mfdfa_data, LayoutOptions(ncols=4, width_cm=6.0, font_size=20.0))
    try:
        assert "za małe" in layout_problem(fig)
        figure_to_bytes(fig, "PNG", dpi=72)
        assert not [w for w in recwarn if "collapsed" in str(w.message)]
    finally:
        plt.close(fig)


def test_default_layout_has_no_problem(mfdfa_data):
    from src.visualization.compose import layout_problem

    fig = compose_figure(get_panels("mfdfa")[:4], mfdfa_data, LayoutOptions())
    try:
        assert layout_problem(fig) is None
    finally:
        plt.close(fig)
