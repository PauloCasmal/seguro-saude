# Seguro Saúde: previsão do custo anual por cliente

Modelo preditivo que estima o **custo anual de cada cliente** de uma administradora de planos de saúde a partir de informações cadastrais (idade, IMC, se fuma etc.). O resultado é avaliado numa base de teste separada, tratada como dados de produção.

## Resultados

| Modelo | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (média do treino para todos) | 2.750 | 3.677 | −0,01 |
| **Random Forest (modelo final)** | **835** | **1.546** | **0,82** |

Na base de teste (127 clientes), o modelo reduz o erro médio absoluto em **70%** em relação ao baseline, com viés médio de +67, ou seja, sem super nem subestimação sistemática.

**O que define o custo:**
- **Fumar** é o principal fator: fumantes custam em média quase 4× mais (9.832 contra 2.556).
- O **IMC** pesa quase só para fumantes. Fumantes com IMC ≥ 30 custam cerca de 5× um não fumante.
- O custo cresce de forma constante com a **idade**.
- Signo, região, classe, sexo e número de filhos não têm relação com o custo. "Tem Facebook" parece ter, mas é um reflexo da idade: quem tem Facebook é, em média, 18 anos mais jovem.

## Estrutura do repositório

```
seguro-saude/
├── .github/workflows/pylint.yml   # CI: Pylint em todo push
├── contexto/                      # Enunciado do case
├── data/
│   └── raw.dvc                    # Ponteiro DVC para os dados brutos (o dado fica no cache do DVC)
├── models/                        # Modelo treinado e resultados da CV (gerados)
├── notebooks/
│   ├── eda.ipynb                  # Análise exploratória e achados
│   └── baseline.ipynb             # Modelo de referência (média)
├── reports/                       # Métricas e gráficos de avaliação (gerados)
├── src/
│   ├── prepare.py                 # Estágio 1: limpeza
│   ├── feature_selection.py       # Estágio 2: seleção de features
│   ├── train.py                   # Estágio 3: comparação e treino
│   ├── evaluate.py                # Estágio 4: avaliação no teste
│   └── plot_style.py              # Padrão visual dos gráficos
├── dvc.yaml                       # Pipeline DVC: estágios, dependências e saídas
├── dvc.lock                       # Hashes da última execução de cada estágio
└── requirements.txt
```

## Pipeline

Cada estágio é um script com uma única responsabilidade. Um lê o que o anterior salvou. O encadeamento é declarado no `dvc.yaml` (veja [Versionamento com DVC](#versionamento-com-dvc)).

| Estágio | Script | Entrada | Saída | O que faz |
|---|---|---|---|---|
| 1 | `prepare.py` | `data/raw/` | `data/interim/` | Mantém as colunas candidatas, remove linhas incompletas **só no treino** e codifica texto em 0/1 |
| 2 | `feature_selection.py` | `data/interim/` | `data/prepared/` | Mantém as features com \|correlação\| ≥ 0,10 com o custo, calculada **só no treino** |
| 3 | `train.py` | `data/prepared/train/` | `models/` | Compara Random Forest, XGBoost e MLP com validação cruzada (KFold, 5 folds) e treina o de menor MAE de validação com todo o treino |
| 4 | `evaluate.py` | `models/` + `data/prepared/test/` | `reports/` | Avalia o modelo final **uma única vez** na base de teste: MAE, RMSE, R², viés e gráficos de diagnóstico |

### Comparação dos modelos (validação cruzada, 5 folds)

| Modelo | MAE validação | R² validação |
|---|---|---|
| **Random Forest** | **810 ± 85** | 0,844 |
| XGBoost | 812 ± 67 | 0,845 |
| MLP | 960 ± 88 | 0,816 |

O Random Forest e o XGBoost empatam na prática. A diferença está dentro da variação entre os folds. O Random Forest é escolhido pela regra do menor MAE de validação. O XGBoost foi regularizado (`max_depth=3`, `learning_rate=0.05`, `subsample=0.8`) depois de mostrar overfitting com os parâmetros padrão.

## Versionamento com DVC

O [DVC](https://dvc.org) versiona o que o Git não deve guardar: os **dados** e o **pipeline**.

- **Dados:** os arquivos brutos ficam no cache do DVC. O Git guarda só o `data/raw.dvc`, um arquivo pequeno com o hash dos dados. Cada commit aponta para a versão exata dos dados usada.
- **Pipeline:** o `dvc.yaml` declara os 4 estágios, com as dependências (scripts e dados) e as saídas de cada um. O `dvc repro` roda só o que mudou: alterar o `train.py`, por exemplo, refaz o `train` e o `evaluate`, mas não a limpeza.
- **Reprodutibilidade:** o `dvc.lock` registra o hash de cada entrada e saída da última execução. Com `git checkout <commit>` seguido de `dvc checkout`, os dados, o modelo e as métricas daquele commit voltam.
- **Métricas:** `models/cv_results.json` e `reports/metrics.json` são declarados como métricas, então o `dvc metrics show` mostra os valores atuais e o `dvc metrics diff` compara versões.

```
data/raw ─► prepare ─► featsel ─► train ─► evaluate
              │           │          │         │
         data/interim  data/prepared  models/  reports/
```

## Como rodar

**1. Ambiente** (Python 3.14):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Dados.** Os arquivos não ficam no git. Coloque os dois `.xlsx` do case em:

```
data/raw/train/Seguro Saúde - Modelagem.xlsx
data/raw/test/Seguro Saúde - Teste Final.xlsx
```

Se forem dados novos ou alterados, registre a nova versão no DVC:

```bash
dvc add data/raw
```

**3. Pipeline**, a partir da raiz do repositório:

```bash
dvc repro          # roda os estágios que mudaram (todos, na primeira vez)
dvc metrics show   # mostra as métricas da CV e do teste
```

Cada estágio também pode ser rodado sozinho, sem o DVC (por exemplo, `python src/train.py`), mas aí o `dvc.lock` não é atualizado.

Ao final:
- `models/model.joblib`: modelo final
- `models/cv_results.json`: resultados da validação cruzada de cada modelo
- `reports/metrics.json`: métricas no teste
- `reports/plots/`: gráficos de diagnóstico

**4. Notebooks.** Os notebooks em `notebooks/` encontram a raiz do repositório sozinhos e podem ser abertos de qualquer pasta.

## Qualidade de código

- Todo push roda o **Pylint** no GitHub Actions (`.github/workflows/pylint.yml`), com nota mínima 10/10.
- O desenvolvimento segue **Conventional Commits** e entra na `main` por pull request.
- Depois de um `dvc repro` que altera resultados, o `dvc.lock` é commitado junto com a mudança de código que causou a nova execução.

## Limitações e próximos passos

- **Clientes caros sem explicação nos dados:** alguns não fumantes com custo alto ficam subestimados. Dados clínicos ou de uso (doenças crônicas, sinistros anteriores) devem trazer o maior ganho.
- **Base pequena:** são 1.165 clientes no treino e 127 no teste. Vale retreinar com dados novos e reportar intervalos de previsão.
- **Random Forest e XGBoost empatados:** dá para ajustar os dois com busca de hiperparâmetros e testar sem a feature Facebook.
- **Registros com custo zero:** 4 clientes do treino têm custo 0. É preciso confirmar com o negócio se são reais ou erro de dado.
- **Experimentos e automação:** rastrear os experimentos com **MLflow**, configurar um remote do DVC para compartilhar os dados e rodar o `dvc repro` no CI.
