"""Padrão visual dos gráficos do projeto (matplotlib + seaborn).

Uso:
    from plot_style import set_style, COLORS
    set_style()
"""
import matplotlib.pyplot as plt
import seaborn as sns

# Cores principais do projeto (troque pelos tons que preferir)
COLORS = {
    "primary": "#2E86AB",
    "secondary": "#F18F01",
    "positive": "#3B9B6D",
    "accent": "#C73E1D",
    "neutral": "#6C757D",
}
PALETTE = list(COLORS.values())


def set_style(figsize=(10, 6), font_size=12):
    """Aplica o padrão a todos os gráficos criados depois da chamada."""
    # O seaborn primeiro, porque o set_theme reseta as configurações do
    # matplotlib
    sns.set_theme(style="ticks", palette=PALETTE)

    plt.rcParams.update({
        # Figura
        "figure.figsize": figsize,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",

        # Fontes
        "font.size": font_size,
        "axes.titlesize": font_size + 4,
        "axes.labelsize": font_size + 1,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,

        # Legenda
        "legend.fontsize": font_size - 1,
        "legend.title_fontsize": font_size,
        "legend.frameon": False,

        # Bordas e ticks
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,

        # Grid
        "axes.grid": False,
    })
