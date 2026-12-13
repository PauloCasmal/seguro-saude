"""Estágio `evaluate`: avalia o modelo treinado nos dados de teste,
tratados como dados de produção, e salva métricas e gráficos.

Este estágio roda UMA vez por modelo final; o resultado aqui não deve
ser usado para voltar e escolher outro modelo.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (mean_absolute_error,
                             mean_squared_error,
                             r2_score)

from plot_style import COLORS, save_fig, set_style, thousands

TARGET = "VALOR"
PATH_MODEL = Path("models/model.joblib")
PATH_TEST = Path("data/prepared/test/test.parquet")
PATH_METRICS = Path("reports/metrics.json")
LABELS = {"FUMANTE": "Smoker", "IDADE": "Age", "IMC": "BMI",
          "FACEBOOK": "Has Facebook"}


def plot_pred_vs_actual(y_test, y_pred, smoker) -> None:
    """Predito x real, fumantes em destaque: perto da diagonal é melhor."""
    y_true, smoker = y_test.to_numpy(), smoker.to_numpy()
    lim = [0, max(y_true.max(), y_pred.max()) * 1.05]

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.plot(lim, lim, linestyle="--", color=COLORS["muted"], linewidth=1.2)
    ax.scatter(y_true[~smoker], y_pred[~smoker], s=40, color=COLORS["neutral"],
               edgecolor="white", linewidth=0.6, label="Non-smokers")
    ax.scatter(y_true[smoker], y_pred[smoker], s=40, color=COLORS["primary"],
               edgecolor="white", linewidth=0.6, label="Smokers")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Actual annual cost")
    ax.set_ylabel("Predicted annual cost")
    ax.legend(loc="upper left")
    thousands(ax)
    thousands(ax, "x")
    save_fig(fig, "08_pred_vs_actual")


def plot_sorted(y_test, y_pred) -> None:
    """Clientes ordenados pelo custo real: linha real, pontos preditos."""
    order = np.argsort(y_test.to_numpy())
    pos = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.scatter(pos, y_pred[order], s=22, color=COLORS["primary"], alpha=0.8,
               label="Predicted", zorder=2)
    ax.plot(pos, y_test.to_numpy()[order], color=COLORS["ink"], linewidth=2,
            label="Actual", zorder=3)
    ax.set_xlabel("Test clients (sorted by actual cost)")
    ax.set_ylabel("Annual cost")
    ax.legend(loc="upper left")
    thousands(ax)
    save_fig(fig, "09_sorted_actual_vs_pred")


def plot_residuals(residuos) -> None:
    """Distribuição dos resíduos: centrada em zero e sem caudas longas."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.hist(residuos, bins=35, color=COLORS["primary"], edgecolor="white",
            linewidth=1)
    ax.axvline(0, color=COLORS["ink"], linestyle="--", linewidth=1.3)
    ax.set_xlabel("Residual (actual − predicted)")
    ax.set_ylabel("Clients")
    ax.text(residuos.max(), ax.get_ylim()[1] * 0.85,
            "under-predicted\nhigh-cost\nnon-smokers", ha="right",
            color=COLORS["ink"], fontsize=12)
    thousands(ax, "x")
    save_fig(fig, "10_residuals")


def plot_importance(model, columns) -> None:
    """Importância das features no modelo final (modelos de árvore)."""
    if not hasattr(model, "feature_importances_"):
        return
    imp = pd.Series(model.feature_importances_, index=columns).sort_values()

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh([LABELS.get(c, c) for c in imp.index], imp.values, height=0.6,
            color=[COLORS["primary"] if v > 0.05 else COLORS["neutral"]
                   for v in imp.values])
    for i, v in enumerate(imp.values):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", color=COLORS["ink"],
                fontsize=14)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Random Forest importance")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    save_fig(fig, "11_feature_importance")


def main() -> None:
    """Avalia o modelo nos dados de teste e salva as métricas em
    reports/metrics.json e os gráficos de diagnóstico em reports/plots."""
    set_style()

    model = joblib.load(PATH_MODEL)
    test = pd.read_parquet(PATH_TEST)

    x_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    y_pred = model.predict(x_test)
    residuos = y_test - y_pred

    # Métricas
    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
        "bias": float(np.mean(residuos)),
    }

    PATH_METRICS.parent.mkdir(parents=True, exist_ok=True)
    with open(PATH_METRICS, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"MAE: {metrics['mae']:.2f} | RMSE: {metrics['rmse']:.2f} | "
          f"R²: {metrics['r2']:.3f}")

    # Gráficos
    plot_pred_vs_actual(y_test, y_pred, test["FUMANTE"] == 1)
    plot_sorted(y_test, y_pred)
    plot_residuals(residuos)
    plot_importance(model, x_test.columns)


if __name__ == "__main__":
    main()
