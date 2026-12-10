"""Extrapolação: o que acontece quando o polinômio sai do intervalo observado.

Polinômio de grau alto é excelente dentro do intervalo e catastrófico fora dele.
Esta é a razão prática para preferir o modelo mais simples quando o desempenho é
equivalente — e a demonstração de por que prever "80 meses, 150 vendas" com um
grau 4 é perigoso.
"""

from __future__ import annotations

import pandas as pd

from .dados import ALVO, COLUNAS
from .modelos import criar_pipeline

PONTOS_DE_TESTE = (
    (80.0, 150.0, 8.0),
    (120.0, 200.0, 10.0),
    (200.0, 300.0, 10.0),
)


def intervalo_observado(base: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Mínimo e máximo de cada feature na base."""
    return {coluna: (float(base[coluna].min()), float(base[coluna].max())) for coluna in COLUNAS}


def fora_do_intervalo(base: pd.DataFrame, ponto: tuple[float, float, float]) -> bool:
    """`True` quando alguma coordenada do ponto está fora do observado."""
    limites = intervalo_observado(base)
    return any(
        valor < limites[coluna][0] or valor > limites[coluna][1]
        for coluna, valor in zip(COLUNAS, ponto, strict=True)
    )


def prever_faixas(
    base: pd.DataFrame,
    graus: tuple[int, ...] = (1, 2, 4),
    pontos: tuple[tuple[float, float, float], ...] = PONTOS_DE_TESTE,
) -> pd.DataFrame:
    """Compara a previsão de cada grau em pontos internos e externos ao intervalo."""
    X = base[COLUNAS]
    y = base[ALVO]
    media = float(y.mean())
    maximo = float(y.max())

    modelos = {grau: criar_pipeline(grau).fit(X, y) for grau in graus}
    linhas = []
    for ponto in pontos:
        linha = pd.DataFrame([ponto], columns=COLUNAS)
        registro = {
            "ponto": ", ".join(f"{valor:g}" for valor in ponto),
            "fora_do_intervalo": fora_do_intervalo(base, ponto),
            "media_do_alvo": media,
        }
        for grau in graus:
            registro[f"grau_{grau}"] = float(modelos[grau].predict(linha)[0])
        linhas.append(registro)

    tabela = pd.DataFrame(linhas)
    tabela.attrs["maximo_observado"] = maximo
    return tabela
