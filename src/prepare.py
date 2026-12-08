"""
Estágio `prepare`: limpa o dado bruto e deixa só as colunas que o modelo
pode usar.
"""
from pathlib import Path

import pandas as pd

# Variáveis de entrada do modelo. Escolhidas a partir da EDA
FEATURES = ["IDADE", "SEXO", "IMC", "FILHOS", "FUMANTE", "FACEBOOK"]
TARGET = "VALOR"

RAW_PATH = Path("data/train/raw/Seguro Saúde - Modelagem.xlsx")
OUT_DIR = Path("data/train/prepared")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Seleciona as colunas e codifica SEXO. Vale para treino e teste."""
    cols = [c for c in [*FEATURES, TARGET] if c in df.columns]
    df = df[cols].copy()
    df["SEXO"] = df["SEXO"].map({"M": 1, "F": 0})
    return df


def main() -> None:
    df = pd.read_excel(RAW_PATH, sheet_name="Base de Dados")
    antes = len(df)

    df = clean(df)
    df = df.dropna()  # só no treino

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "saude.parquet"
    df.to_parquet(out_file, index=False)

    print(
        f"prepare: {len(df):,} linhas ({antes - len(df)} removidas) "
        f"e {df.shape[1]} colunas -> {out_file}"
    )


if __name__ == "__main__":
    main()
