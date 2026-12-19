# Ciężkie obliczenia umieszczamy w src/analysis/ następnie importujemy to narzędzie tutaj aby stworzyć wykres
# Poniżej gotowy szablon jak powinno się dodawać pliki w src/visualization/panels



# Tutaj ewentualny import jakiegoś narzędzia z src/analysis
from src.visualization.panel_registry import MFDFAPanelData, register_panel
from matplotlib.axes import Axes

@register_panel(
    "moj_wykres",        # unikalny identyfikator, bez spacji
    "Mój wykres",        # nazwa w menu i tytuł wykresu
    group="mfdfa",       # zakładka „Pełne MF-DFA”
    order=100,           # pozycja na liście (mniejsza liczba = wyżej)
    default=False,       # czy wykres jest zaznaczony na starcie
    description="Krótki opis",
)
def draw_moj_wykres(ax: Axes, data: MFDFAPanelData) -> None:
    # data.result = wynik MF-DFA (q_values, hq, alpha, f_alpha, scales…)
    # data.series = log-zwroty, data.instrument = nazwa instrumentu
    ax.plot(data.result.q_values, data.result.hq, "o-")
    ax.set_xlabel("$q$"); ax.set_ylabel("$h(q)$")


