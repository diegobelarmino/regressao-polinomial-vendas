"""Resíduos do modelo entregue.

Com o baseline de média, o resíduo é `y − média`: a distribuição do resíduo é a
distribuição do alvo, deslocada. Testar normalidade aqui é útil para mostrar que
a suposição clássica **não** se verifica — e que isso não importa para um modelo
que não faz inferência sobre coeficientes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

TOLERANCIA = 1e-9


@dataclass(frozen=True)
class Normalidade:
    """Testes de normalidade com aplicabilidade explícita."""

    aplicavel: bool
    motivo: str
    n: int
    desvio: float
    shapiro_p: float | None = None
    jarque_bera_p: float | None = None

    @property
    def normal_5(self) -> bool | None:
        if not self.aplicavel or self.shapiro_p is None:
            return None
        return bool(self.shapiro_p > 0.05)

    @property
    def conclusao(self) -> str:
        if not self.aplicavel:
            return self.motivo
        return (
            "não se rejeita a normalidade (p > 0,05)"
            if self.normal_5
            else "rejeita-se a normalidade (p ≤ 0,05)"
        )


def calcular(real: np.ndarray, previsto: np.ndarray) -> np.ndarray:
    """Resíduo = real − previsto."""
    real = np.asarray(real, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    if real.shape != previsto.shape:
        raise ValueError("Real e previsto precisam ter o mesmo tamanho.")
    return real - previsto


def resumo(residuos: np.ndarray) -> dict[str, float]:
    """Média, desvio, extremos, assimetria e curtose."""
    valores = np.asarray(residuos, dtype=float)
    if valores.size == 0:
        raise ValueError("Resíduos vazios.")
    return {
        "n": float(valores.size),
        "media": float(valores.mean()),
        "desvio": float(valores.std(ddof=1)) if valores.size > 1 else 0.0,
        "minimo": float(valores.min()),
        "maximo": float(valores.max()),
        "assimetria": float(stats.skew(valores)),
        "curtose": float(stats.kurtosis(valores)),
    }


def normalidade(residuos: np.ndarray, tolerancia: float = TOLERANCIA) -> Normalidade:
    """Shapiro-Wilk e Jarque-Bera, se houver variância."""
    valores = np.asarray(residuos, dtype=float)
    if valores.size < 3:
        raise ValueError("São necessários pelo menos 3 resíduos.")

    desvio = float(valores.std(ddof=1))
    if desvio < tolerancia:
        return Normalidade(
            aplicavel=False,
            motivo="resíduos numericamente zero: não há distribuição para testar",
            n=int(valores.size),
            desvio=desvio,
        )

    return Normalidade(
        aplicavel=True,
        motivo="resíduos com variância: testes aplicáveis",
        n=int(valores.size),
        desvio=desvio,
        shapiro_p=float(stats.shapiro(valores).pvalue),
        jarque_bera_p=float(stats.jarque_bera(valores).pvalue),
    )
