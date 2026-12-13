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
import pandas as pd

from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

TARGET = "VALOR"
PATH_TRAIN = Path("data/prepared/train/train.parquet")
PATH_MODEL = Path("models/model.joblib")
PATH_CV = Path("models/cv_results.json")


def main() -> None:
    """Compara os modelos por validação cruzada, treina o melhor com
    todo o treino e salva o modelo e os resultados da CV em models/."""
    train = pd.read_parquet(PATH_TRAIN)

    X = train.drop(columns=[TARGET])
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
        scores = cross_validate(model, X, y, cv=cv,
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

    best_name = min(results, key=lambda n: results[n]["mae_val"])
    print(f"\nMelhor modelo: {best_name}")

    best_model = models[best_name]
    best_model.fit(X, y)

    PATH_MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(best_model, PATH_MODEL)

    with open(PATH_CV, "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
