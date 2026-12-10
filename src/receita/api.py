"""API HTTP para previsão de receita (FastAPI)."""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .dados import COLUNAS, carregar
from .modelos import Candidato, comparar_modelos, treinar_final

CAMINHO_PADRAO = "data/raw/sales_data.csv"

AVISO = (
    "Este modelo não tem poder preditivo: as features não explicam a receita "
    "(R² de validação ≤ 0). A previsão devolvida é a média histórica."
)


class Vendedor(BaseModel):
    """Entrada da API, com os mesmos limites validados nos dados."""

    tempo_de_experiencia: float = Field(..., ge=1, le=240, description="Meses na empresa")
    numero_de_vendas: float = Field(..., ge=1, le=500, description="Vendas no período")
    fator_sazonal: int = Field(..., ge=1, le=10, description="Sazonalidade de 1 a 10")


class Previsao(BaseModel):
    receita_prevista: float
    modelo: str
    r2_validacao: float
    aviso: str


class ModeloInfo(BaseModel):
    modelo: str
    r2_validacao: float
    r2_desvio: float
    mae_validacao: float
    features: list[str]
    aviso: str
    comparacao: list[dict[str, float | str]]


@lru_cache(maxsize=1)
def _estado() -> tuple[object, Candidato, list[dict[str, float | str]]]:
    base = carregar(os.getenv("RECEITA_DADOS", CAMINHO_PADRAO))
    modelo, melhor = treinar_final(base)
    tabela = comparar_modelos(base)
    comparacao = [
        {
            "modelo": str(linha["nome"]),
            "r2_validacao": float(linha["r2_cv"]),
            "mae_validacao": float(linha["mae_cv"]),
        }
        for _, linha in tabela.iterrows()
    ]
    return modelo, melhor, comparacao


app = FastAPI(
    title="Previsão de Receita de Vendas",
    description=(
        "Regressão polinomial com diagnóstico de sinal — o modelo entregue é o baseline de média."
    ),
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    _estado()
    return {"status": "ok"}


@app.get("/modelo", response_model=ModeloInfo)
def modelo() -> ModeloInfo:
    _, melhor, comparacao = _estado()
    return ModeloInfo(
        modelo=melhor.nome,
        r2_validacao=melhor.r2_cv,
        r2_desvio=melhor.r2_desvio,
        mae_validacao=melhor.mae_cv,
        features=list(COLUNAS),
        aviso=AVISO,
        comparacao=comparacao,
    )


@app.post("/prever", response_model=Previsao)
def prever(vendedor: Vendedor) -> Previsao:
    modelo_ajustado, melhor, _ = _estado()
    entrada = [[vendedor.tempo_de_experiencia, vendedor.numero_de_vendas, vendedor.fator_sazonal]]
    receita = float(modelo_ajustado.predict(entrada)[0])
    return Previsao(
        receita_prevista=round(receita, 2),
        modelo=melhor.nome,
        r2_validacao=melhor.r2_cv,
        aviso=AVISO,
    )
