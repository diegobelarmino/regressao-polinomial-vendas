"""Estabilidade: os coeficientes sobrevivem à troca de fold?

Se um termo do polinômio troca de sinal entre folds, ele não descreve uma relação
— descreve o barulho daquele pedaço da amostra. É o diagnóstico que falta na
maioria dos tutoriais de regressão polinomial, que só olham o R² de um split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, train_test_split

from .dados import COLUNAS, features_e_alvo
from .modelos import criar_pipeline

SEMENTE = 42


@dataclass(frozen=True)
class Estabilidade:
    """Resumo da variação dos coeficientes entre folds."""

    grau: int
    termos: int
    trocas_de_sinal: int

    @property
    def taxa_de_instabilidade(self) -> float:
        return self.trocas_de_sinal / self.termos if self.termos else 0.0


def coeficientes_por_fold(
    base: pd.DataFrame,
    grau: int = 2,
    folds: int = 5,
    semente: int = SEMENTE,
) -> pd.DataFrame:
    """Coeficientes de cada termo do polinômio em cada fold.

    Linhas são os termos (`x0`, `x0^2`, `x0 x1`...), colunas são os folds.
    """
    if folds < 2:
        raise ValueError("São necessários pelo menos 2 folds.")

    X, y = features_e_alvo(base)
    particoes = KFold(n_splits=folds, shuffle=True, random_state=semente)

    tabela = None
    for numero, (treino, _) in enumerate(particoes.split(X), start=1):
        modelo = criar_pipeline(grau).fit(X.iloc[treino], y.iloc[treino])
        nomes = modelo.named_steps["polinomio"].get_feature_names_out()
        coeficientes = pd.Series(modelo.named_steps["regressao"].coef_, index=nomes, name=numero)
        tabela = coeficientes.to_frame() if tabela is None else tabela.join(coeficientes)

    return tabela


def resumo_estabilidade(tabela: pd.DataFrame) -> Estabilidade:
    """Conta quantos termos trocam de sinal em relação ao primeiro fold."""
    sinais = np.sign(tabela.to_numpy())
    trocas = int(np.sum(np.any(sinais != sinais[:, [0]], axis=1)))
    return Estabilidade(grau=0, termos=len(tabela), trocas_de_sinal=trocas)


def termos_instaveis(tabela: pd.DataFrame) -> pd.DataFrame:
    """Termos ordenados pelo desvio do coeficiente entre folds."""
    resumo = pd.DataFrame(
        {
            "media": tabela.mean(axis=1),
            "desvio": tabela.std(axis=1),
            "minimo": tabela.min(axis=1),
            "maximo": tabela.max(axis=1),
        }
    )
    return resumo.sort_values("desvio", ascending=False)


def importancia_por_permutacao(
    base: pd.DataFrame,
    grau: int = 2,
    repeticoes: int = 50,
    fracao_teste: float = 0.3,
    semente: int = SEMENTE,
) -> pd.DataFrame:
    """Importância por permutação medida **no teste**, não no treino.

    No treino, um modelo flexível consegue "usar" ruído e toda feature parece
    importante. No teste, a importância honesta aparece: perto de zero.
    """
    X, y = features_e_alvo(base)
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=fracao_teste, random_state=semente
    )
    modelo = criar_pipeline(grau).fit(X_treino, y_treino)
    resultado = permutation_importance(
        modelo,
        X_teste,
        y_teste,
        n_repeats=repeticoes,
        random_state=semente,
        scoring="r2",
    )
    return pd.DataFrame(
        {
            "feature": list(COLUNAS),
            "media": resultado.importances_mean,
            "desvio": resultado.importances_std,
        }
    ).sort_values("media", ascending=False, ignore_index=True)
