import matplotlib
matplotlib.use("Agg")


import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.analysis.mfdfa import run_mfdfa
from src.analysis.synthetic import generate_fgn
from src.visualization.figures_mfdfa import plot_mfdfa_summary


def test_plot_mfdfa_summary_returns_figure():
    data = generate_fgn(1024, hurst=0.6, seed=42)
    res = run_mfdfa(data, q_values=[-3.0, -1.0, 0.0, 1.0, 3.0], deg=1)

    fig = plot_mfdfa_summary(res, instrument="IBM")
    assert isinstance(fig, Figure)
    plt.close(fig)
