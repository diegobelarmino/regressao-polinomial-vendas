"""Previsão de receita de vendas com regressão polinomial."""

from .dados import ALVO, COLUNAS, carregar, features_e_alvo, validar
from .extrapolacao import fora_do_intervalo, intervalo_observado, prever_faixas
from .modelos import (
    Candidato,
    avaliar_como_referencia,
    comparar_modelos,
    criar_baseline,
    criar_pipeline,
    distribuicao_nula,
    melhor_candidato,
    metricas,
    r2_em_sementes,
    teste_permutacao,
    treinar_final,
)
from .perfil import (
    correlacoes,
    descritivas,
    informacao_mutua,
    outliers_iqr,
    teste_uniforme,
)
from .persistencia import carregar_modelo, salvar_modelo
from .relatorio import gerar_relatorio

__version__ = "0.1.0"

__all__ = [
    "ALVO",
    "COLUNAS",
    "Candidato",
    "avaliar_como_referencia",
    "carregar",
    "carregar_modelo",
    "comparar_modelos",
    "correlacoes",
    "criar_baseline",
    "criar_pipeline",
    "descritivas",
    "distribuicao_nula",
    "features_e_alvo",
    "fora_do_intervalo",
    "gerar_relatorio",
    "informacao_mutua",
    "intervalo_observado",
    "melhor_candidato",
    "metricas",
    "outliers_iqr",
    "prever_faixas",
    "r2_em_sementes",
    "salvar_modelo",
    "teste_permutacao",
    "teste_uniforme",
    "treinar_final",
    "validar",
]
