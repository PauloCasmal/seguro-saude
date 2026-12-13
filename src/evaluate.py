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
from sklearn.metrics import (mean_absolute_error,
                             mean_squared_error,
                             r2_score)

from scripts.plot_style import set_style, COLORS

TARGET = "VALOR"
PATH_MODEL = Path("models/model.joblib")
PATH_TEST = Path("data/prepared/test/test.parquet")
PATH_METRICS = Path("reports/metrics.json")
PATH_PLOTS = Path("reports/plots")


def main() -> None:
    """Avalia o modelo nos dados de teste e salva as métricas em
    reports/metrics.json e os gráficos de diagnóstico em reports/plots."""
    set_style()

    model = joblib.load(PATH_MODEL)
    test = pd.read_parquet(PATH_TEST)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    y_pred = model.predict(X_test)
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
    PATH_PLOTS.mkdir(parents=True, exist_ok=True)

    # 1. Predito x real
    fig, ax = plt.subplots()

    ax.scatter(y_test, y_pred, alpha=0.5)
    lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lim, lim, linestyle="--", color="gray")
    ax.set_xlabel("VALOR real")
    ax.set_ylabel("VALOR predito")
    ax.set_title("Predito x real")

    fig.savefig(PATH_PLOTS / "predito_vs_real.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # 2. Resíduo x predito
    fig, ax = plt.subplots()

    ax.scatter(y_pred, residuos, alpha=0.5)
    ax.axhline(0, linestyle="--", color="gray")
    ax.set_xlabel("VALOR predito")
    ax.set_ylabel("Resíduo (real - predito)")
    ax.set_title("Resíduo x predito")

    fig.savefig(PATH_PLOTS / "residuo_vs_predito.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # 3. Resíduo x IDADE por FUMANTE
    fig, ax = plt.subplots()

    for fumante, grupo in test.groupby("FUMANTE"):
        ax.scatter(grupo["IDADE"], residuos[grupo.index], alpha=0.5,
                   label=f"FUMANTE = {fumante}")

    ax.axhline(0, linestyle="--", color="gray")
    ax.set_xlabel("IDADE")
    ax.set_ylabel("Resíduo (real - predito)")
    ax.set_title("Resíduo x idade, por fumante")
    ax.legend()

    fig.savefig(PATH_PLOTS / "residuo_vs_idade.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # 4. Distribuição dos resíduos
    fig, ax = plt.subplots()

    ax.hist(residuos, bins=40, alpha=0.7)
    ax.axvline(0, linestyle="--", color="gray", label="Zero")
    ax.axvline(metrics["bias"], linestyle="-", color="black",
               label=f"Viés = {metrics['bias']:.0f}")
    ax.set_xlabel("Resíduo (real - predito)")
    ax.set_ylabel("Frequência")
    ax.set_title("Distribuição dos resíduos")
    ax.legend()

    fig.savefig(PATH_PLOTS / "residuos_hist.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
