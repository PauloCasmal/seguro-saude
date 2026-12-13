"""
Estágio `featsel`: seleciona as features pela correlação com o target
(filtro univariado, calculado só no treino) e salva treino e teste
apenas com as colunas escolhidas.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import COLORS, save_fig, set_style

TARGET = "VALOR"
THRESHOLD = 0.1  # |correlação| mínima para a feature entrar no modelo

IN_DIR = Path("data/interim")
OUT_DIR_TRAIN = Path("data/prepared/train")
OUT_DIR_TEST = Path("data/prepared/test")

LABELS = {"FUMANTE": "Smoker", "IDADE": "Age", "IMC": "BMI",
          "FACEBOOK": "Has Facebook", "FILHOS": "Children",
          "REGIÃO": "Region", "CLASSE": "Class", "SEXO_M": "Sex (M)"}


def plot_correlation(corr: pd.Series) -> None:
    """Barras com |correlação| de cada feature com o target e o limiar."""
    corr = corr.sort_values()
    names = [LABELS.get(c, c.replace("SIGNO_", "Sign: ")) for c in corr.index]
    colors = [COLORS["primary"] if v >= THRESHOLD else COLORS["neutral"]
              for v in corr.values]

    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    ax.barh(names, corr.values, color=colors, height=0.7)
    ax.axvline(THRESHOLD, color=COLORS["ink"], linestyle="--", linewidth=1.2)
    ax.text(THRESHOLD + 0.005, 0.3, f"threshold |r| = {THRESHOLD:.2f}",
            color=COLORS["ink"], fontsize=12)
    for i, v in enumerate(corr.values):
        if v >= THRESHOLD:
            ax.text(v + 0.01, i, f"{v:.2f}", va="center",
                    color=COLORS["ink"], fontsize=13)
    ax.set_xlabel("|Pearson correlation| with annual cost")
    ax.tick_params(axis="y", labelsize=12)
    save_fig(fig, "04_feature_correlation")


def main() -> None:
    """Seleciona as features pela correlação e salva treino e teste
    em data/prepared."""
    train = pd.read_parquet(IN_DIR / "train.parquet")
    test = pd.read_parquet(IN_DIR / "test.parquet")

    corr = (
        train.corr()[TARGET]
        .drop(TARGET)
        .abs()
        .sort_values(ascending=False)
    )
    features = corr[corr >= THRESHOLD].index.tolist()

    OUT_DIR_TRAIN.mkdir(parents=True, exist_ok=True)
    train[[*features, TARGET]].to_parquet(OUT_DIR_TRAIN / "train.parquet", index=False)

    # Teste com as mesmas colunas do treino (categoria ausente no teste vira 0)
    test_cols = [*features, TARGET] if TARGET in test.columns else features
    test = test.reindex(columns=test_cols, fill_value=0)
    OUT_DIR_TEST.mkdir(parents=True, exist_ok=True)
    test.to_parquet(OUT_DIR_TEST / "test.parquet", index=False)

    set_style()
    plot_correlation(corr)

    print(corr.round(3).to_string())
    print(
        f"featsel: {len(features)} de {len(corr)} features "
        f"(|corr| >= {THRESHOLD}) -> "
        f"{OUT_DIR_TRAIN / 'train.parquet'} e "
        f"{OUT_DIR_TEST / 'test.parquet'}"
    )


if __name__ == "__main__":
    main()
