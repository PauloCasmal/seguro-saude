"""Padrão visual dos gráficos do projeto (matplotlib + seaborn).

Uso:
    from plot_style import set_style, COLORS
    set_style()
"""
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.ticker import FuncFormatter

PATH_PLOTS = Path("reports/plots")

# Cores principais do projeto (troque pelos tons que preferir)
COLORS = {
    "primary": "#A100FF",       # destaque
    "dark": "#460073",          # segundo grupo de destaque
    "ink": "#1F1F1F",           # texto, linhas de referência
    "muted": "#6B6B6B",         # rótulos de eixos
    "neutral": "#BDBDBD",       # grupo de comparação
}

PALETTE = list(COLORS.values())


def set_style():
    """Aplica o padrão a todos os gráficos criados depois da chamada."""
    plt.rcParams.update({
        # Fonte
        "font.family": "DM Sans",
        "font.size": 15,
        "axes.titlesize": 17,
        "axes.labelsize": 15,

        # Cores de texto e eixos
        "axes.labelcolor": COLORS["muted"],
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "axes.edgecolor": COLORS["neutral"],
        "axes.linewidth": 0.8,

        # Bordas, grid e legenda
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,

        # Figura e salvamento
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.format": "svg",
        "svg.fonttype": "path",
    })


def thousands(ax, axis="y"):
    """Formata o eixo com separador de milhar (1,000)."""
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save_fig(fig, name):
    """Salva a figura em reports/plots/<name>.svg e fecha."""
    PATH_PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PATH_PLOTS / f"{name}.svg")
    plt.close(fig)
