"""Leitura e validação do dataset de receita de vendas."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUNAS = ["tempo_de_experiencia", "numero_de_vendas", "fator_sazonal"]
ALVO = "receita_em_reais"

LIMITES = {
    "tempo_de_experiencia": (1, 240),
    "numero_de_vendas": (1, 500),
    "fator_sazonal": (1, 10),
    ALVO: (1, 1_000_000),
}


class ErroDeDados(ValueError):
    """O arquivo não tem o formato esperado."""


def carregar(caminho: str | Path) -> pd.DataFrame:
    """Lê o CSV, valida colunas, tipos e faixas."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = pd.read_csv(origem)
    base.columns = [coluna.strip() for coluna in base.columns]

    faltando = [coluna for coluna in [*COLUNAS, ALVO] if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")

    base = base[[*COLUNAS, ALVO]].apply(pd.to_numeric, errors="coerce")
    validar(base)
    return base.reset_index(drop=True)


def validar(base: pd.DataFrame) -> None:
    """Falha cedo se houver nulo, faixa inválida ou base pequena."""
    if base.isna().any().any():
        raise ErroDeDados("A base tem valores nulos ou não numéricos.")
    if len(base) < 30:
        raise ErroDeDados("Base pequena demais para treinar e avaliar.")

    for coluna, (minimo, maximo) in LIMITES.items():
        fora = base[(base[coluna] < minimo) | (base[coluna] > maximo)]
        if not fora.empty:
            raise ErroDeDados(
                f"{coluna} fora do intervalo válido ({minimo} a {maximo}): {len(fora)} linha(s)."
            )


def features_e_alvo(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Atalho para separar X e y."""
    return base[COLUNAS], base[ALVO]
