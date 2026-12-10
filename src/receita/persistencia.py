"""Persistência do modelo e do seu model card."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .modelos import Candidato


def salvar_modelo(modelo: Pipeline, candidato: Candidato, pasta: str | Path) -> tuple[Path, Path]:
    """Grava o pipeline (.joblib) e o model card (.json)."""
    destino = Path(pasta)
    destino.mkdir(parents=True, exist_ok=True)

    caminho_modelo = destino / "modelo.joblib"
    caminho_card = destino / "model_card.json"
    joblib.dump(modelo, caminho_modelo)

    card = {
        "modelo": candidato.nome,
        "grau": candidato.grau,
        "n_features": candidato.n_features,
        "r2_validacao": candidato.r2_cv,
        "r2_desvio": candidato.r2_desvio,
        "mae_validacao": candidato.mae_cv,
        "r2_treino": candidato.r2_treino,
        "tem_sinal": candidato.tem_sinal,
        "aviso": (
            "Modelo sem poder preditivo: as features não explicam a receita. "
            "A previsão é a média histórica."
            if not candidato.tem_sinal
            else "Modelo com sinal: ver relatório para detalhes."
        ),
    }
    caminho_card.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho_modelo, caminho_card


def carregar_modelo(pasta: str | Path) -> tuple[Pipeline, dict]:
    """Carrega o pipeline e o model card."""
    origem = Path(pasta)
    caminho_modelo = origem / "modelo.joblib"
    caminho_card = origem / "model_card.json"
    if not caminho_modelo.exists() or not caminho_card.exists():
        raise FileNotFoundError(f"Modelo ou model card ausente em {origem}")

    modelo = joblib.load(caminho_modelo)
    if not isinstance(modelo, Pipeline):
        raise TypeError("O arquivo não contém um Pipeline.")
    card = json.loads(caminho_card.read_text(encoding="utf-8"))
    return modelo, card
