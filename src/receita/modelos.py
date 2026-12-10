"""Modelos candidatos, validação cruzada e seleção.

A comparação inclui um baseline de média. Sem ele, um R² de 0,06 parece "algum
sinal"; ao lado do baseline, fica claro que é ruído.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .dados import COLUNAS, features_e_alvo

SEMENTE = 42
FOLDS = 5


@dataclass(frozen=True)
class Candidato:
    """Um modelo com as métricas que permitem compará-lo aos outros."""

    nome: str
    grau: int
    n_features: int
    r2_cv: float
    r2_desvio: float
    mae_cv: float
    r2_treino: float

    @property
    def tem_sinal(self) -> bool:
        """Um modelo só "tem sinal" se supera o baseline de média (R² > 0)."""
        return self.r2_cv > 0


def metricas(y_real, y_previsto) -> dict[str, float]:
    """MAE, MSE, RMSE e R²."""
    real = np.asarray(y_real, dtype=float)
    previsto = np.asarray(y_previsto, dtype=float)
    if real.shape != previsto.shape:
        raise ValueError("Real e previsto precisam ter o mesmo tamanho.")
    erros = real - previsto
    mse = float(np.mean(erros**2))
    variancia = float(np.sum((real - real.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(erros))),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(1 - np.sum(erros**2) / variancia) if variancia else float("nan"),
    }


def criar_pipeline(grau: int) -> Pipeline:
    """Escala → polinômio de grau N → regressão linear.

    A escala vem antes do polinômio: sem ela, `numero_de_vendas^4` pode chegar a
    10^8 e dominar numericamente o ajuste.
    """
    if grau < 1:
        raise ValueError("O grau precisa ser pelo menos 1.")
    return Pipeline(
        steps=[
            ("escala", StandardScaler()),
            ("polinomio", PolynomialFeatures(degree=grau, include_bias=False)),
            ("regressao", LinearRegression()),
        ]
    )


def criar_baseline() -> Pipeline:
    """Baseline: prever a média do treino para qualquer entrada."""
    return Pipeline(steps=[("media", DummyRegressor(strategy="mean"))])


def _validar(base: pd.DataFrame, folds: int) -> tuple[pd.DataFrame, pd.Series]:
    X, y = features_e_alvo(base)
    if len(X) < folds * 2:
        raise ValueError("Pontos insuficientes para a quantidade de folds.")
    return X, y


def avaliar_candidato(
    base: pd.DataFrame,
    nome: str,
    pipeline: Pipeline,
    grau: int,
    folds: int = FOLDS,
) -> Candidato:
    """Validação cruzada + R² in-sample do candidato."""
    X, y = _validar(base, folds)
    cv = KFold(n_splits=folds, shuffle=True, random_state=SEMENTE)
    resultados = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=("r2", "neg_mean_absolute_error"),
        return_train_score=False,
    )

    ajustado = pipeline.fit(X, y)
    n_features = (
        ajustado.named_steps["polinomio"].n_output_features_
        if "polinomio" in ajustado.named_steps
        else len(COLUNAS)
    )

    return Candidato(
        nome=nome,
        grau=grau,
        n_features=int(n_features),
        r2_cv=float(np.mean(resultados["test_r2"])),
        r2_desvio=float(np.std(resultados["test_r2"])),
        mae_cv=float(-np.mean(resultados["test_neg_mean_absolute_error"])),
        r2_treino=float(ajustado.score(X, y)),
    )


def comparar_modelos(
    base: pd.DataFrame,
    graus: tuple[int, ...] = (1, 2, 3, 4),
    folds: int = FOLDS,
) -> pd.DataFrame:
    """Tabela comparativa entre baseline e polinômios de cada grau."""
    candidatos = [avaliar_candidato(base, "Baseline (média)", criar_baseline(), grau=0)]
    for grau in graus:
        candidatos.append(
            avaliar_candidato(base, f"Polinomial grau {grau}", criar_pipeline(grau), grau=grau)
        )

    tabela = pd.DataFrame([candidato.__dict__ for candidato in candidatos])
    return tabela.sort_values("r2_cv", ascending=False).reset_index(drop=True)


def melhor_candidato(base: pd.DataFrame, graus: tuple[int, ...] = (1, 2, 3, 4)) -> Candidato:
    """O melhor pela R² de validação cruzada — não pela R² de treino."""
    tabela = comparar_modelos(base, graus)
    linha = tabela.iloc[0]
    return Candidato(
        nome=str(linha["nome"]),
        grau=int(linha["grau"]),
        n_features=int(linha["n_features"]),
        r2_cv=float(linha["r2_cv"]),
        r2_desvio=float(linha["r2_desvio"]),
        mae_cv=float(linha["mae_cv"]),
        r2_treino=float(linha["r2_treino"]),
    )


def treinar_final(
    base: pd.DataFrame,
    graus: tuple[int, ...] = (1, 2, 3, 4),
) -> tuple[Pipeline, Candidato]:
    """Treina o melhor candidato em toda a base e devolve o pipeline ajustado."""
    melhor = melhor_candidato(base, graus)
    pipeline = criar_baseline() if melhor.grau == 0 else criar_pipeline(melhor.grau)
    X, y = features_e_alvo(base)
    pipeline.fit(X, y)
    return pipeline, melhor


def distribuicao_nula(
    base: pd.DataFrame,
    grau: int = 2,
    repeticoes: int = 200,
    semente: int = SEMENTE,
) -> tuple[np.ndarray, float]:
    """Retorna a distribuição nula (alvo embaralhado) e a R² observada."""
    """Embaralha o alvo e mede a distribuição nula da R² de validação.

    Se a R² observada cai dentro dessa distribuição, o modelo não encontrou
    estrutura — encontrou ruído com a mesma estatística do ruído.
    """
    if repeticoes < 20:
        raise ValueError("Use pelo menos 20 repetições.")

    X, y = features_e_alvo(base)
    cv = KFold(n_splits=FOLDS, shuffle=True, random_state=SEMENTE)
    pipeline = criar_pipeline(grau)

    observado = float(np.mean(cross_validate(pipeline, X, y, cv=cv, scoring="r2")["test_score"]))

    gerador = np.random.default_rng(semente)
    nulos = []
    for _ in range(repeticoes):
        embaralhado = gerador.permutation(y.to_numpy())
        pipeline_nulo = criar_pipeline(grau)
        nulos.append(
            float(
                np.mean(
                    cross_validate(pipeline_nulo, X, embaralhado, cv=cv, scoring="r2")["test_score"]
                )
            )
        )

    return np.asarray(nulos), observado


def teste_permutacao(
    base: pd.DataFrame,
    grau: int = 2,
    repeticoes: int = 200,
    semente: int = SEMENTE,
) -> dict[str, float]:
    """Resumo do teste: comparação da R² observada com a distribuição nula."""
    valores, observado = distribuicao_nula(base, grau, repeticoes, semente)
    return {
        "observado": observado,
        "nulo_media": float(valores.mean()),
        "nulo_desvio": float(valores.std()),
        "p_valor": float(np.mean(valores >= observado)),
    }


def avaliar_como_referencia(base: pd.DataFrame, semente: int = 42) -> dict[str, float]:
    """Reproduz o procedimento da referência: grau 2, sem escala, um único split.

    Serve para medir o que um split sortudo faz com dados sem sinal.
    """
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import PolynomialFeatures

    X, y = features_e_alvo(base)
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.2, random_state=semente
    )

    polinomio = PolynomialFeatures(degree=2)
    modelo = LinearRegression().fit(polinomio.fit_transform(X_treino), y_treino)
    previsto = modelo.predict(polinomio.transform(X_teste))

    return {
        "r2_teste": float(modelo.score(polinomio.transform(X_teste), y_teste)),
        "r2_treino": float(modelo.score(polinomio.transform(X_treino), y_treino)),
        "mse_teste": float(mean_squared_error(y_teste, previsto)),
    }


def r2_em_sementes(
    base: pd.DataFrame,
    sementes: tuple[int, ...] = (1, 7, 13, 21, 42),
) -> dict[int, float]:
    """R² do procedimento da referência variando a semente do split."""
    return {semente: avaliar_como_referencia(base, semente)["r2_teste"] for semente in sementes}
