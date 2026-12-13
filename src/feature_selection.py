"""
Estágio `featsel`: seleciona as features pela correlação com o target
(filtro univariado, calculado só no treino) e salva treino e teste
apenas com as colunas escolhidas.
"""
from pathlib import Path

import pandas as pd

TARGET = "VALOR"
THRESHOLD = 0.1  # |correlação| mínima para a feature entrar no modelo

IN_DIR = Path("data/interim")
OUT_DIR_TRAIN = Path("data/prepared/train")
OUT_DIR_TEST = Path("data/prepared/test")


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
    test.to_parquet(OUT_DIR_TEST / "test.parquet", index=False)

    print(corr.round(3).to_string())
    print(
        f"featsel: {len(features)} de {len(corr)} features "
        f"(|corr| >= {THRESHOLD}) -> "
        f"{OUT_DIR_TRAIN / 'train.parquet'} e "
        f"{OUT_DIR_TEST / 'test.parquet'}"
    )


if __name__ == "__main__":
    main()
