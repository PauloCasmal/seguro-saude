"""
Estágio `prepare`: limpa o dado bruto (treino e teste), mantém só as colunas
candidatas e codifica as variáveis de texto.
"""
from pathlib import Path

import pandas as pd

# Colunas que podem entrar no modelo. A escolha final fica com o featsel
CANDIDATES = [
    # Principais
    "IDADE",
    "SEXO",
    "IMC",
    "FILHOS",
    "FUMANTE",
    "FACEBOOK",

    # Secundárias
    "SIGNO",
    "REGIÃO",
    "CLASSE",
]
TARGET = "VALOR"

RAW_PATH = Path("data/raw/train/Seguro Saúde - Modelagem.xlsx")
TEST_RAW_PATH = Path("data/raw/test/Seguro Saúde - Teste Final.xlsx")
OUT_DIR = Path("data/interim")


def clean(df: pd.DataFrame, drop_na: bool = False) -> pd.DataFrame:
    """Seleciona as candidatas e transforma texto em 0/1. Vale para
    treino e teste."""
    cols = [c for c in [*CANDIDATES, TARGET] if c in df.columns]
    df = df[cols]
    if drop_na:
        df = df.dropna()
    return pd.get_dummies(df, drop_first=True, dtype=int)


def main() -> None:
    """Limpa treino e teste brutos e salva em data/interim."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Treino: remove linhas com valores vazios
    df = pd.read_excel(RAW_PATH, sheet_name="Base de Dados")
    antes = len(df)
    df = clean(df, drop_na=True)
    df.to_parquet(OUT_DIR / "train.parquet", index=False)

    # Teste: mesma limpeza, sem remover linhas
    df_test = pd.read_excel(TEST_RAW_PATH, sheet_name="Base de Dados")
    df_test = clean(df_test)
    df_test.to_parquet(OUT_DIR / "test.parquet", index=False)

    print(
        f"prepare: treino {len(df):,} linhas ({antes - len(df)} removidas), "
        f"teste {len(df_test):,} linhas, {df.shape[1]} colunas -> {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
