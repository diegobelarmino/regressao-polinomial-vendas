"""Linha de comando do projeto de receita."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .dados import carregar
from .extrapolacao import prever_faixas
from .modelos import comparar_modelos, melhor_candidato, teste_permutacao, treinar_final
from .perfil import correlacoes, informacao_mutua
from .persistencia import salvar_modelo
from .relatorio import CAMINHO_PADRAO, GRAUS, gerar_relatorio


def _comando_resumo(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    tabela = comparar_modelos(base, GRAUS)
    melhor = melhor_candidato(base, GRAUS)
    permutacao = teste_permutacao(base, grau=2, repeticoes=100)
    corr = correlacoes(base)["pearson"].abs().max()
    mi = float(informacao_mutua(base).max())

    print(f"registros:            {len(base)}")
    print(f"correlação máxima:    {corr:.4f}")
    print(f"informação mútua max: {mi:.4f}")
    print(f"melhor modelo:        {melhor.nome}")
    print(f"R² de validação:      {melhor.r2_cv:.4f} ± {melhor.r2_desvio:.4f}")
    print(f"permutação (p):       {permutacao['p_valor']:.3f}")
    print()
    for _, linha in tabela.iterrows():
        print(f"  {linha['nome']:<22} R² CV {linha['r2_cv']:8.4f}  MAE R$ {linha['mae_cv']:10.2f}")
    print("\nsem sinal: as features não explicam a receita")
    return 0


def _comando_comparar(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    linha = prever_faixas(
        base, graus=(1, 2, 4), pontos=((args.tempo, args.vendas, args.sazonal),)
    ).iloc[0]

    print(f"vendedor: {args.tempo:g} meses, {args.vendas:g} vendas, sazonalidade {args.sazonal}")
    print(f"fora do intervalo observado: {'sim' if linha['fora_do_intervalo'] else 'não'}")
    print()
    for rotulo, coluna in (
        ("Média (entregue)", "media_do_alvo"),
        ("Grau 1", "grau_1"),
        ("Grau 2", "grau_2"),
        ("Grau 4", "grau_4"),
    ):
        valor = float(linha[coluna])
        print(
            f"  {rotulo:<18} R$ {valor:12,.2f}".replace(",", "X")
            .replace(".", ",")
            .replace("X", ".")
        )
    maximo = (
        f"{base['receita_em_reais'].max():,.2f}".replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )
    print(f"\nmáximo observado na base: R$ {maximo}")
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    destino = gerar_relatorio(
        args.saida,
        None if args.sem_figuras else args.figuras,
        dados=args.dados,
    )
    print(f"relatório: {destino}")
    if not args.sem_figuras:
        print(f"figuras:   {args.figuras}")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    modelo, melhor = treinar_final(base, GRAUS)
    entrada = [[args.tempo, args.vendas, args.sazonal]]
    receita = float(modelo.predict(entrada)[0])

    print(f"vendedor: {args.tempo:g} meses, {args.vendas:g} vendas, sazonalidade {args.sazonal}")
    print(
        f"receita prevista: R$ {receita:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    )
    print(f"modelo: {melhor.nome} | R² de validação: {melhor.r2_cv:.4f}")
    if not melhor.tem_sinal:
        print("aviso: modelo sem poder preditivo — a previsão é a média histórica.")
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    modelo, melhor = treinar_final(base, GRAUS)
    caminho_modelo, caminho_card = salvar_modelo(modelo, melhor, args.saida)

    print(f"modelo salvo em: {caminho_modelo}")
    print(f"model card:      {caminho_card}")
    print(f"R² de validação: {melhor.r2_cv:.4f}")
    return 0


def _comando_api(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    os.environ.setdefault("RECEITA_DADOS", args.dados)
    uvicorn.run("receita.api:app", host=args.host, port=args.port, reload=False)
    return 0


def _comando_app(args: argparse.Namespace) -> int:
    script = Path(__file__).parent / "app.py"
    return subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(script)],
        check=False,
    ).returncode


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="receita",
        description=(
            "Previsão de receita de vendas com regressão polinomial e diagnóstico de sinal."
        ),
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo = sub.add_parser("resumo", help="Números principais no terminal.")
    resumo.add_argument("--dados", default=CAMINHO_PADRAO)
    resumo.set_defaults(func=_comando_resumo)

    relatorio = sub.add_parser("relatorio", help="Gera reports/relatorio.md e as figuras.")
    relatorio.add_argument("--dados", default=CAMINHO_PADRAO)
    relatorio.add_argument("--saida", default="reports/relatorio.md")
    relatorio.add_argument("--figuras", default="reports/figuras")
    relatorio.add_argument("--sem-figuras", action="store_true")
    relatorio.set_defaults(func=_comando_relatorio)

    prever = sub.add_parser("prever", help="Prevê a receita de um vendedor.")
    prever.add_argument("--tempo", type=float, required=True)
    prever.add_argument("--vendas", type=float, required=True)
    prever.add_argument("--sazonal", type=int, choices=range(1, 11), required=True)
    prever.add_argument("--dados", default=CAMINHO_PADRAO)
    prever.set_defaults(func=_comando_prever)

    treinar = sub.add_parser("treinar", help="Treina e salva o modelo + model card.")
    treinar.add_argument("--dados", default=CAMINHO_PADRAO)
    treinar.add_argument("--saida", default="models")
    treinar.set_defaults(func=_comando_treinar)

    comparar = sub.add_parser("comparar", help="Compara a previsão de cada grau para um vendedor.")
    comparar.add_argument("--tempo", type=float, required=True)
    comparar.add_argument("--vendas", type=float, required=True)
    comparar.add_argument("--sazonal", type=int, choices=range(1, 11), required=True)
    comparar.add_argument("--dados", default=CAMINHO_PADRAO)
    comparar.set_defaults(func=_comando_comparar)

    api = sub.add_parser("api", help="Sobe a API (FastAPI + uvicorn).")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--dados", default=CAMINHO_PADRAO)
    api.set_defaults(func=_comando_api)

    app = sub.add_parser("app", help="Sobe a interface Streamlit.")
    app.set_defaults(func=_comando_app)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
