"""Figuras do relatório (backend Agg)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AZUL = "#1f4e79"
LARANJA = "#c15f3c"
CINZA = "#4d4d4d"
FUNDO = "#fbfbfb"


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": CINZA,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "xtick.color": CINZA,
            "ytick.color": CINZA,
            "text.color": CINZA,
            "grid.color": "#e6e6e6",
            "font.family": "DejaVu Sans",
            "figure.autolayout": True,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    return destino


def distribuicoes(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(2, 2, figsize=(11, 7))
    colunas = [
        ("receita_em_reais", "Receita (R$)"),
        ("tempo_de_experiencia", "Tempo de experiência (meses)"),
        ("numero_de_vendas", "Número de vendas"),
        ("fator_sazonal", "Fator sazonal"),
    ]
    for eixo, (coluna, rotulo) in zip(eixos.ravel(), colunas, strict=True):
        eixo.hist(base[coluna], bins=16, color=AZUL, edgecolor="white")
        eixo.set_title(rotulo)
        eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def heatmap(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    colunas = ["tempo_de_experiencia", "numero_de_vendas", "fator_sazonal", "receita_em_reais"]
    matriz = base[colunas].corr()
    fig, eixo = plt.subplots(figsize=(6.5, 5.2))
    imagem = eixo.imshow(matriz, cmap="RdBu_r", vmin=-1, vmax=1)
    eixo.set_xticks(range(len(colunas)))
    eixo.set_yticks(range(len(colunas)))
    eixo.set_xticklabels(colunas, rotation=30, ha="right")
    eixo.set_yticklabels(colunas)
    for linha in range(len(colunas)):
        for coluna in range(len(colunas)):
            eixo.text(
                coluna,
                linha,
                f"{matriz.iloc[linha, coluna]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
            )
    fig.colorbar(imagem, ax=eixo, shrink=0.8)
    eixo.set_title("Correlação de Pearson")
    return _salvar(fig, destino)


def dispersao_features(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 3, figsize=(12, 4))
    colunas = ["tempo_de_experiencia", "numero_de_vendas", "fator_sazonal"]
    for eixo, coluna in zip(eixos, colunas, strict=True):
        eixo.scatter(base[coluna], base["receita_em_reais"], s=18, color=AZUL, alpha=0.7)
        eixo.set_title(f"Receita × {coluna}")
        eixo.set_xlabel(coluna)
        eixo.set_ylabel("Receita (R$)")
        eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def r2_por_modelo(tabela: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    nomes = tabela["nome"].tolist()
    valores = tabela["r2_cv"].tolist()
    erros = tabela["r2_desvio"].tolist()
    cores = [LARANJA if grau == 0 else AZUL for grau in tabela["grau"]]

    fig, eixo = plt.subplots(figsize=(9.5, 4.8))
    posicoes = np.arange(len(nomes))
    barras = eixo.bar(posicoes, valores, yerr=erros, color=cores, capsize=5, width=0.6)
    eixo.bar_label(barras, fmt="%.2f", padding=6, fontsize=9)
    eixo.axhline(0, color=CINZA, linewidth=1)
    eixo.set_xticks(posicoes)
    eixo.set_xticklabels(nomes, rotation=15, ha="right")
    eixo.set_ylabel("R² na validação cruzada")
    eixo.set_title("R² por modelo (0 = tão bom quanto prever a média)")
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def real_versus_previsto(
    real: np.ndarray,
    previsto: np.ndarray,
    destino: Path,
    titulo: str = "Real × previsto (modelo escolhido)",
) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(6.5, 6))
    eixo.scatter(real, previsto, s=26, color=AZUL, alpha=0.7, edgecolor="none")
    eixo.axhline(float(np.mean(previsto)), color=LARANJA, linestyle="--", linewidth=1.2)
    limite = [min(real.min(), previsto.min()), max(real.max(), previsto.max())]
    eixo.plot(limite, limite, ":", color=CINZA, linewidth=1, label="ideal (y = x)")
    eixo.set_title(titulo)
    eixo.set_xlabel("Receita real")
    eixo.set_ylabel("Receita prevista")
    eixo.grid(linestyle=":", alpha=0.6)
    eixo.legend(frameon=False)
    return _salvar(fig, destino)


def extrapolacao(
    base: pd.DataFrame,
    grau: int,
    destino: Path,
) -> Path:
    _estilo()
    from .modelos import criar_pipeline

    vendas = float(base["numero_de_vendas"].median())
    sazonal = float(base["fator_sazonal"].median())
    tempo = np.linspace(0, 220, 300)

    entrada = pd.DataFrame(
        {
            "tempo_de_experiencia": tempo,
            "numero_de_vendas": vendas,
            "fator_sazonal": sazonal,
        }
    )
    modelo = criar_pipeline(grau).fit(
        base[["tempo_de_experiencia", "numero_de_vendas", "fator_sazonal"]],
        base["receita_em_reais"],
    )

    fig, eixo = plt.subplots(figsize=(10, 4.8))
    eixo.scatter(
        base["tempo_de_experiencia"],
        base["receita_em_reais"],
        s=18,
        color=AZUL,
        alpha=0.6,
        label="dados",
    )
    eixo.plot(tempo, modelo.predict(entrada), color=LARANJA, linewidth=2, label=f"grau {grau}")
    eixo.axvspan(
        float(base["tempo_de_experiencia"].max()),
        220,
        color="#f0d9cd",
        alpha=0.5,
        label="fora do observado",
    )
    eixo.set_ylim(0, float(base["receita_em_reais"].max()) * 3)
    eixo.set_xlabel("Tempo de experiência (meses)")
    eixo.set_ylabel("Receita (R$)")
    eixo.set_title(f"Polinômio de grau {grau}: dentro e fora do intervalo observado")
    eixo.legend(frameon=False)
    eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def permutacao(
    nulos: np.ndarray,
    observado: float,
    destino: Path,
) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(9, 4.5))
    eixo.hist(nulos, bins=25, color=AZUL, alpha=0.75, edgecolor="white")
    eixo.axvline(observado, color=LARANJA, linewidth=2, label=f"observado: {observado:.2f}")
    eixo.axvline(0, color=CINZA, linewidth=1, linestyle="--", label="R² = 0 (média)")
    eixo.set_title("Teste de permutação: alvo embaralhado")
    eixo.set_xlabel("R² médio na validação cruzada")
    eixo.set_ylabel("Frequência")
    eixo.legend(frameon=False)
    return _salvar(fig, destino)


def previsoes_comparadas(
    linha: pd.Series,
    maximo_observado: float,
    destino: Path,
    ponto: str,
) -> Path:
    """Previsão de cada modelo para um mesmo vendedor, contra o máximo observado."""
    _estilo()
    modelos = ["media_do_alvo", "grau_1", "grau_2", "grau_4"]
    rotulos = ["Média", "Grau 1", "Grau 2", "Grau 4"]
    valores = [float(linha[modelo]) for modelo in modelos]
    cores = [CINZA, AZUL, AZUL, LARANJA]

    fig, eixo = plt.subplots(figsize=(9, 4.5))
    barras = eixo.bar(rotulos, valores, color=cores, width=0.55)
    eixo.bar_label(barras, fmt="R$ %.0f", padding=4, fontsize=9)
    eixo.axhline(maximo_observado, color=LARANJA, linestyle="--", linewidth=1)
    eixo.text(
        3.35,
        maximo_observado,
        f"máximo observado\nR$ {maximo_observado:,.0f}".replace(",", "."),
        va="bottom",
        ha="right",
        fontsize=8,
        color=LARANJA,
    )
    eixo.set_title(f"Previsão para o vendedor ({ponto})")
    eixo.set_ylabel("Receita prevista (R$)")
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def coeficientes_entre_folds(
    tabela: pd.DataFrame,
    destino: Path,
    quantidade: int = 6,
) -> Path:
    """Coeficientes dos termos mais instáveis, um ponto por fold."""
    _estilo()
    desvios = tabela.std(axis=1).sort_values(ascending=False)
    termos = list(desvios.index[:quantidade])
    folds = list(tabela.columns)

    fig, eixo = plt.subplots(figsize=(9.5, 4.8))
    for termo in termos:
        eixo.plot(folds, tabela.loc[termo], "o-", label=termo, linewidth=1.2, markersize=5)
    eixo.axhline(0, color=CINZA, linewidth=1)
    eixo.set_xticks(folds)
    eixo.set_xlabel("Fold")
    eixo.set_ylabel("Coeficiente")
    eixo.set_title("Coeficientes do grau 2 entre folds")
    eixo.legend(frameon=False, fontsize=8, ncol=2)
    eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def gerar_todas(
    base: pd.DataFrame,
    tabela: pd.DataFrame,
    real: np.ndarray,
    previsto: np.ndarray,
    grau_extrapolacao: int,
    nulos: np.ndarray,
    observado: float,
    coeficientes: pd.DataFrame,
    linha_referencia: pd.Series,
    ponto_referencia: str,
    pasta: Path,
) -> dict[str, Path]:
    pasta = Path(pasta)
    return {
        "distribuicoes": distribuicoes(base, pasta / "distribuicoes.png"),
        "heatmap": heatmap(base, pasta / "heatmap.png"),
        "dispersao": dispersao_features(base, pasta / "dispersao_features.png"),
        "r2_modelos": r2_por_modelo(tabela, pasta / "r2_por_modelo.png"),
        "real_previsto": real_versus_previsto(real, previsto, pasta / "real_previsto.png"),
        "extrapolacao": extrapolacao(base, grau_extrapolacao, pasta / "extrapolacao.png"),
        "previsoes": previsoes_comparadas(
            linha_referencia,
            float(base["receita_em_reais"].max()),
            pasta / "previsoes_comparadas.png",
            ponto_referencia,
        ),
        "coeficientes": coeficientes_entre_folds(
            coeficientes, pasta / "coeficientes_entre_folds.png"
        ),
        "permutacao": permutacao(nulos, observado, pasta / "permutacao.png"),
    }
