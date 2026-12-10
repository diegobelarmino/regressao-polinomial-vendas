"""Perfil, correlação e informação mútua.

A pergunta central deste dataset não é "qual o melhor grau do polinômio", é
"existe sinal para modelar?". Correlação e informação mútua respondem isso antes
de qualquer treino.
"""

from __future__ import annotations

import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression

from .dados import ALVO, COLUNAS


def descritivas(base: pd.DataFrame) -> pd.DataFrame:
    """Estatísticas descritivas das quatro colunas."""
    resumo = base.describe().T
    resumo["mediana"] = base.median()
    colunas = ["count", "mean", "std", "min", "25%", "mediana", "75%", "max"]
    return resumo[colunas].rename(
        columns={
            "count": "n",
            "mean": "média",
            "std": "desvio",
            "min": "mínimo",
            "25%": "q1",
            "75%": "q3",
            "max": "máximo",
        }
    )


def correlacoes(base: pd.DataFrame) -> pd.DataFrame:
    """Pearson e Spearman entre features e alvo."""
    return pd.DataFrame(
        {
            "pearson": [base[coluna].corr(base[ALVO], method="pearson") for coluna in COLUNAS],
            "spearman": [base[coluna].corr(base[ALVO], method="spearman") for coluna in COLUNAS],
        },
        index=COLUNAS,
    ).sort_values("pearson", key=lambda serie: serie.abs(), ascending=False)


def informacao_mutua(base: pd.DataFrame, semente: int = 42) -> pd.Series:
    """Informação mútua entre cada feature e o alvo (não assume linearidade)."""
    valores = mutual_info_regression(base[COLUNAS], base[ALVO], random_state=semente)
    return pd.Series(valores, index=COLUNAS).sort_values(ascending=False)


def teste_uniforme(base: pd.DataFrame, minimo: float = 1000, maximo: float = 10000) -> dict:
    """KS testa se o alvo é compatível com uma uniforme no intervalo dado.

    Compatibilidade com uniforme é o oposto de "relação com as features": é o
    que se espera de um gerador aleatório.
    """
    resultado = stats.kstest(base[ALVO], "uniform", args=(minimo, maximo - minimo))
    return {"estatistica": float(resultado.statistic), "p_valor": float(resultado.pvalue)}


def outliers_iqr(base: pd.DataFrame, fator: float = 1.5) -> dict[str, dict[str, float]]:
    """Outliers por variável pela regra de Tukey."""
    resumo: dict[str, dict[str, float]] = {}
    for coluna in [*COLUNAS, ALVO]:
        serie = base[coluna].astype(float)
        q1, q3 = float(serie.quantile(0.25)), float(serie.quantile(0.75))
        intervalo = q3 - q1
        inferior, superior = q1 - fator * intervalo, q3 + fator * intervalo
        fora = serie[(serie < inferior) | (serie > superior)]
        resumo[coluna] = {
            "n_outliers": float(len(fora)),
            "limite_inferior": inferior,
            "limite_superior": superior,
        }
    return resumo
