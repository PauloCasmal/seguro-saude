"""
Estágio `train`. Avalia por validação cruzada e escolhe o melhor entre:
    - Random Forest,
    - XGBoost e
    - Multilayer Perceptron.

O melhor (menor MAE de validação) é treinado com todo o treino e salvo.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from plot_style import COLORS, save_fig, set_style, thousands

TARGET = "VALOR"
PATH_TRAIN = Path("data/prepared/train/train.parquet")
PATH_MODEL = Path("models/model.joblib")
PATH_CV = Path("models/cv_results.json")

NICE_NAMES = {"RandomForestRegressor": "Random Forest",
              "XGBRegressor": "XGBoost", "MLPRegressor": "MLP"}
BAR_WIDTH = 0.36


def cv_mae(model, x, y, cv) -> tuple[float, float]:
    """MAE médio de treino e de validação na CV."""
    scores = cross_validate(model, x, y, cv=cv,
                            scoring="neg_mean_absolute_error",
                            return_train_score=True)
    return (float(-scores["train_score"].mean()),
            float(-scores["test_score"].mean()))


def plot_cv_comparison(results: dict) -> None:
    """MAE de treino e validação de cada modelo, do melhor para o pior."""
    cv = pd.DataFrame(results).T.sort_values("mae_val")
    cv.index = [NICE_NAMES[i] for i in cv.index]
    pos = np.arange(len(cv))

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.bar(pos - BAR_WIDTH / 2, cv["mae_train"], BAR_WIDTH,
           color=COLORS["neutral"], label="Train (CV)")
    ax.bar(pos + BAR_WIDTH / 2, cv["mae_val"], BAR_WIDTH,
           color=COLORS["primary"], label="Validation (CV)",
           yerr=cv["mae_val_std"],
           error_kw={"ecolor": COLORS["ink"], "capsize": 5, "elinewidth": 1.2})
    for i, (t, v, s) in enumerate(zip(cv["mae_train"], cv["mae_val"],
                                      cv["mae_val_std"])):
        ax.text(i - BAR_WIDTH / 2, t + 25, f"{t:,.0f}", ha="center",
                color=COLORS["muted"], fontsize=13)
        ax.text(i + BAR_WIDTH / 2, v + s + 25, f"{v:,.0f}", ha="center",
                color=COLORS["ink"], fontsize=13, fontweight="bold")
    ax.set_xticks(pos, cv.index)
    ax.set_ylabel("MAE (lower is better)")
    ax.set_ylim(0, 1250)
    ax.legend(loc="upper left", ncols=2)
    thousands(ax)
    save_fig(fig, "06_cv_comparison")


def plot_xgb_regularization(before: tuple, after: tuple) -> None:
    """MAE de treino e validação do XGBoost padrão e do regularizado."""
    data = {"Default\n(max_depth=6)": before,
            "Regularized\n(max_depth=3, lr=0.05)": after}

    fig, ax = plt.subplots(figsize=(8, 5.2))
    for i, (t, v) in enumerate(data.values()):
        ax.bar(i - BAR_WIDTH / 2, t, BAR_WIDTH, color=COLORS["neutral"],
               label="Train" if i == 0 else None)
        ax.bar(i + BAR_WIDTH / 2, v, BAR_WIDTH, color=COLORS["primary"],
               label="Validation" if i == 0 else None)
        ax.text(i - BAR_WIDTH / 2, t + 20, f"{t:,.0f}", ha="center",
                color=COLORS["muted"], fontsize=13)
        ax.text(i + BAR_WIDTH / 2, v + 20, f"{v:,.0f}", ha="center",
                color=COLORS["ink"], fontsize=13, fontweight="bold")
        ax.text(i, 1080, f"gap {v / t:.1f}×", ha="center",
                color=COLORS["ink"], fontsize=14)
    ax.set_xticks(range(len(data)), list(data))
    ax.set_ylabel("MAE")
    ax.set_ylim(0, 1180)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2)
    save_fig(fig, "07_xgb_regularization")


def main() -> None:
    """Compara os modelos por validação cruzada, treina o melhor com
    todo o treino e salva o modelo e os resultados da CV em models/."""
    train = pd.read_parquet(PATH_TRAIN)

    x = train.drop(columns=[TARGET])
    y = train[TARGET]

    models = {
        "RandomForestRegressor": RandomForestRegressor(n_estimators=100,
                                                       min_samples_leaf=5,
                                                       random_state=42),
        "XGBRegressor": XGBRegressor(n_estimators=300,
                                     max_depth=3,
                                     learning_rate=0.05,
                                     subsample=0.8,
                                     random_state=42),
        "MLPRegressor": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(hidden_layer_sizes=(100, 100),
                                 max_iter=500,
                                 random_state=42)),
        ]),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        scores = cross_validate(model, x, y, cv=cv,
                                scoring={"mae": "neg_mean_absolute_error",
                                         "r2": "r2"},
                                return_train_score=True)

        results[name] = {
            "mae_train": float(-scores["train_mae"].mean()),
            "mae_val": float(-scores["test_mae"].mean()),
            "mae_val_std": float(scores["test_mae"].std()),
            "r2_train": float(scores["train_r2"].mean()),
            "r2_val": float(scores["test_r2"].mean()),
            "r2_val_std": float(scores["test_r2"].std()),
        }

        r = results[name]
        print(f"{name} | MAE treino: {r['mae_train']:.2f} | "
              f"MAE validação: {r['mae_val']:.2f} ± {r['mae_val_std']:.2f}")
        print(f"{name} | R² treino: {r['r2_train']:.3f} | "
              f"R² validação: {r['r2_val']:.3f} ± {r['r2_val_std']:.3f}")

    # Gráficos: comparação da CV e XGBoost antes/depois da regularização
    set_style()
    plot_cv_comparison(results)
    xgb_default = cv_mae(XGBRegressor(random_state=42), x, y, cv)
    xgb_final = (results["XGBRegressor"]["mae_train"],
                 results["XGBRegressor"]["mae_val"])
    plot_xgb_regularization(xgb_default, xgb_final)

    best_name = min(results, key=lambda n: results[n]["mae_val"])
    print(f"\nMelhor modelo: {best_name}")

    best_model = models[best_name]
    best_model.fit(x, y)

    PATH_MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(best_model, PATH_MODEL)

    with open(PATH_CV, "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
