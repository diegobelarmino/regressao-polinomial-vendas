"""Relatório do projeto de previsão de receita."""

from __future__ import annotations

from pathlib import Path

from .dados import ALVO, COLUNAS, carregar
from .estabilidade import (
    coeficientes_por_fold,
    importancia_por_permutacao,
    resumo_estabilidade,
    termos_instaveis,
)
from .extrapolacao import prever_faixas
from .graficos import gerar_todas
from .modelos import (
    avaliar_como_referencia,
    comparar_modelos,
    distribuicao_nula,
    melhor_candidato,
    r2_em_sementes,
    teste_permutacao,
    treinar_final,
)
from .perfil import correlacoes, descritivas, informacao_mutua, outliers_iqr, teste_uniforme
from .residuos import calcular, normalidade
from .residuos import resumo as resumo_residuos

CAMINHO_PADRAO = "data/raw/sales_data.csv"
GRAUS = (1, 2, 3, 4)


def _brl(valor: float) -> str:
    texto = f"{valor:,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return f"R$ {texto}"


def _fixo(valor: float, casas: int = 4) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _num(valor: float) -> str:
    if valor != 0 and abs(valor) < 1e-4:
        return f"{valor:.2e}".replace(".", ",")
    return f"{valor:,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")


def _pvalor(valor: float) -> str:
    return "< 0,0001" if valor < 1e-4 else _fixo(valor)


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def gerar_relatorio(
    destino: str | Path,
    pasta_figuras: str | Path | None = None,
    dados: str | Path = CAMINHO_PADRAO,
) -> Path:
    destino = Path(destino)
    base = carregar(dados)

    tabela = comparar_modelos(base, GRAUS)
    melhor = melhor_candidato(base, GRAUS)
    modelo, _ = treinar_final(base, GRAUS)
    previsto = modelo.predict(base[COLUNAS])
    real = base[ALVO].to_numpy()

    nulos, observado = distribuicao_nula(base, grau=2)
    permutacao = teste_permutacao(base, grau=2)
    referencia = avaliar_como_referencia(base)
    sementes = r2_em_sementes(base)
    faixas = prever_faixas(base, graus=(1, 2, 4))
    ks = teste_uniforme(base)
    coefs = coeficientes_por_fold(base, grau=2)
    estabilidade = resumo_estabilidade(coefs)
    instaveis = termos_instaveis(coefs)
    importancia = importancia_por_permutacao(base, grau=2)
    residuos_modelo = calcular(real, previsto)
    resumo_res = resumo_residuos(residuos_modelo)
    norm = normalidade(residuos_modelo)
    ponto_referencia = (80.0, 150.0, 8.0)
    linha_referencia = prever_faixas(base, graus=(1, 2, 4), pontos=(ponto_referencia,)).iloc[0]
    mi = informacao_mutua(base)
    corr = correlacoes(base)
    outliers = outliers_iqr(base)

    figuras: dict[str, Path] = {}
    if pasta_figuras is not None:
        figuras = gerar_todas(
            base=base,
            tabela=tabela,
            real=real,
            previsto=previsto,
            grau_extrapolacao=4,
            nulos=nulos,
            observado=observado,
            coeficientes=coefs,
            linha_referencia=linha_referencia,
            ponto_referencia=str(linha_referencia["ponto"]),
            pasta=Path(pasta_figuras),
        )

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Previsão de receita de vendas — regressão polinomial\n")
    adicionar(
        "Análise completa do dataset de vendas: EDA, comparação de graus 1 a 4, "
        "validação cruzada, teste de permutação, análise de extrapolação e entrega "
        "do modelo via API e interface Streamlit.\n"
    )

    adicionar("## Resumo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                ["Registros", f"{len(base)} vendedores, 4 variáveis"],
                ["Correlação máxima com a receita", _fixo(float(corr["pearson"].abs().max()))],
                ["Informação mútua máxima", _fixo(float(mi.max()))],
                ["Alvo compatível com uniforme?", f"sim (KS p = {_fixo(ks['p_valor'])})"],
                ["Melhor modelo por validação cruzada", str(melhor.nome)],
                ["R² de validação do melhor modelo", _fixo(melhor.r2_cv)],
                ["Teste de permutação (grau 2)", f"p = {_fixo(permutacao['p_valor'])}"],
                ["Conclusão", "as features não explicam a receita"],
            ],
        )
    )
    adicionar("")
    adicionar(
        "> **Achado principal:** este dataset **não tem sinal**. A receita é compatível com "
        "uma distribuição uniforme independente das features, e nenhum grau do polinômio "
        "supera o baseline de média na validação cruzada. O trabalho honesto aqui não é "
        "entregar R² alto — é mostrar por que qualquer R² alto seria ruído.\n"
    )

    adicionar("## 1. Dados\n")
    adicionar(
        _tabela(
            ["Variável", "n", "média", "desvio", "mínimo", "mediana", "máximo"],
            [
                [
                    str(indice),
                    f"{int(linha['n'])}",
                    _num(float(linha["média"])),
                    _num(float(linha["desvio"])),
                    _num(float(linha["mínimo"])),
                    _num(float(linha["mediana"])),
                    _num(float(linha["máximo"])),
                ]
                for indice, linha in descritivas(base).iterrows()
            ],
        )
    )
    adicionar(
        "\nSem valores nulos. Os outliers por IQR são poucos: "
        + ", ".join(f"{coluna}={int(info['n_outliers'])}" for coluna, info in outliers.items())
        + ". O ponto central está na distribuição do alvo, não nos outliers.\n"
    )
    adicionar(
        f"\n**Teste de uniformidade:** KS contra Uniforme(1.000; 10.000) dá "
        f"p = {_fixo(ks['p_valor'])} — não se rejeita que a receita seja uniforme no "
        "intervalo. Uma variável gerada assim não tem relação com nada.\n"
    )

    adicionar("## 2. Existe sinal?\n")
    adicionar(
        _tabela(
            ["Feature", "Pearson", "Spearman", "Informação mútua"],
            [
                [
                    str(indice),
                    _fixo(float(linha["pearson"])),
                    _fixo(float(linha["spearman"])),
                    _fixo(float(mi[indice])),
                ]
                for indice, linha in corr.iterrows()
            ],
        )
    )
    adicionar(
        "\nCorrelação mede relação linear; informação mútua capta qualquer dependência. "
        'As duas ficam perto de zero. Não é "relação fraca": é ausência de relação '
        "detectável, inclusive não linear.\n"
    )

    adicionar("## 3. Comparação de modelos\n")
    adicionar(
        "Validação cruzada em 5 folds, com padronização antes do polinômio. "
        "R² negativo significa **pior que prever a média**.\n"
    )
    adicionar(
        _tabela(
            ["Modelo", "Features", "R² CV", "Desvio", "MAE CV", "R² treino"],
            [
                [
                    str(linha["nome"]),
                    f"{int(linha['n_features'])}",
                    _fixo(float(linha["r2_cv"])),
                    _fixo(float(linha["r2_desvio"])),
                    _brl(float(linha["mae_cv"])),
                    _fixo(float(linha["r2_treino"])),
                ]
                for _, linha in tabela.iterrows()
            ],
        )
    )
    adicionar(
        f"\nO **baseline de média** vence todos os graus: R² {_fixo(melhor.r2_cv)}. "
        "Adicionar termos polinomiais só aumenta a variância do ajuste. O grau 4 chega a "
        f"R² {_fixo(float(tabela['r2_cv'].min()))} — quanto mais flexível, pior fora da amostra.\n"
    )

    adicionar("## 4. Teste de permutação\n")
    adicionar(
        "Embaralhando o alvo 200 vezes, a R² de validação do grau 2 vira uma distribuição "
        "nula. Se a R² observada pertence a essa distribuição, o modelo não achou estrutura.\n"
    )
    adicionar(
        _tabela(
            ["Medida", "Valor"],
            [
                ["R² observada (grau 2)", _fixo(permutacao["observado"])],
                ["Média da nula", _fixo(permutacao["nulo_media"])],
                ["Desvio da nula", _fixo(permutacao["nulo_desvio"])],
                ["p-valor", _fixo(permutacao["p_valor"])],
            ],
        )
    )
    adicionar(
        f"\nO valor observado está dentro da nula (p = {_fixo(permutacao['p_valor'])}). "
        "O modelo aprendeu a mesma coisa que aprenderia com números embaralhados: nada.\n"
    )

    adicionar("## 5. O que a resolução de referência faz\n")
    adicionar(
        "A referência usa **apenas grau 2**, sem padronização, com **um único split** "
        "80/20 e sem validação cruzada. Com a semente 42, esse split produz:\n"
    )
    adicionar(
        _tabela(
            ["Medida da referência", "Valor"],
            [
                ["R² no teste (semente 42)", _fixo(referencia["r2_teste"])],
                ["MSE no teste", _num(referencia["mse_teste"])],
                ["R² no treino", _fixo(referencia["r2_treino"])],
            ],
        )
    )
    adicionar(
        f'\nO R² de {_fixo(referencia["r2_teste"])} parece "algum sinal" — mas é um split '
        f"sortudo. Variando só a semente: "
        + ", ".join(f"seed {semente}: {_fixo(valor)}" for semente, valor in sementes.items())
        + ". A média da validação cruzada é "
        + _fixo(float(tabela.loc[tabela["nome"] == "Polinomial grau 2", "r2_cv"].iloc[0]))
        + ".\n"
    )
    adicionar(
        "\nÉ o exemplo clássico de por que um único split não é avaliação: com 100 pontos "
        "e ruído puro, a divisão escolhida decide o resultado. A referência também não faz "
        "EDA, não analisa resíduos e não entrega o modelo (o enunciado pede API, Gradio ou "
        "Streamlit).\n"
    )

    adicionar("## 6. Estabilidade e previsões\n")
    adicionar(
        f"Os coeficientes do grau 2 foram estimados em {len(coefs.columns)} folds. "
        f"**{estabilidade.trocas_de_sinal} dos {estabilidade.termos} termos trocam de sinal** "
        f"({_fixo(estabilidade.taxa_de_instabilidade * 100, 2)}%): um coeficiente que muda de "
        "direção conforme o pedaço da amostra não descreve relação, descreve ruído.\n"
    )
    adicionar(
        _tabela(
            ["Termo", "Média", "Desvio", "Mínimo", "Máximo"],
            [
                [
                    str(indice),
                    _num(float(linha["media"])),
                    _num(float(linha["desvio"])),
                    _num(float(linha["minimo"])),
                    _num(float(linha["maximo"])),
                ]
                for indice, linha in instaveis.head(5).iterrows()
            ],
        )
    )
    adicionar(
        "\n**Importância por permutação no teste** (no treino, um modelo flexível "
        "consegue explorar ruído e toda feature parece importante):\n"
    )
    adicionar(
        _tabela(
            ["Feature", "Importância média", "Desvio"],
            [
                [
                    str(linha["feature"]),
                    _fixo(float(linha["media"])),
                    _fixo(float(linha["desvio"])),
                ]
                for _, linha in importancia.iterrows()
            ],
        )
    )
    adicionar(
        "\nOs valores são compatíveis com zero — um deles negativo. Remover uma feature "
        "do modelo chega a **melhorar** a R² de teste, o que só acontece quando a feature "
        "não carrega informação.\n"
    )
    adicionar(
        f"**Resíduos do modelo entregue:** desvio de {_brl(resumo_res['desvio'])}, "
        f"mínimo {_brl(resumo_res['minimo'])} e máximo {_brl(resumo_res['maximo'])}. "
        f"Shapiro-Wilk: {norm.conclusao} (p = {_fixo(norm.shapiro_p or 0)}). "
        "Faz sentido: com o baseline de média, o resíduo é o próprio alvo deslocado — "
        "uniforme, não normal. A suposição clássica não se verifica, e não importa: "
        "o modelo não faz inferência sobre coeficientes.\n"
    )
    adicionar("### Previsões comparadas\n")
    adicionar(
        f"Para o vendedor do enunciado ({linha_referencia['ponto']}), que está fora do "
        "intervalo observado:\n"
    )
    adicionar(
        _tabela(
            ["Modelo", "Previsão"],
            [
                ["Média (entregue)", _brl(float(linha_referencia["media_do_alvo"]))],
                ["Grau 1", _brl(float(linha_referencia["grau_1"]))],
                ["Grau 2", _brl(float(linha_referencia["grau_2"]))],
                ["Grau 4", _brl(float(linha_referencia["grau_4"]))],
            ],
        )
    )
    adicionar(
        f"\nO grau 4 responde {_brl(float(linha_referencia['grau_4']))} para um vendedor "
        f"cujo máximo observado na base é {_brl(float(base[ALVO].max()))}. É a diferença "
        "entre interpolar e extrapolar — e a razão pela qual o modelo entregue não usa "
        "grau alto.\n"
    )

    adicionar("## 7. Extrapolação\n")
    adicionar(
        "Polinômio de grau alto fora do intervalo observado diverge. A referência prevê "
        "com 80 meses, 150 vendas e sazonalidade 8 — 150 vendas está **fora** do máximo "
        "observado. O efeito:\n"
    )
    adicionar(
        _tabela(
            [
                "Ponto (tempo, vendas, sazonal)",
                "Fora do intervalo",
                "Grau 1",
                "Grau 2",
                "Grau 4",
                "Média do alvo",
            ],
            [
                [
                    str(linha["ponto"]),
                    "sim" if linha["fora_do_intervalo"] else "não",
                    _brl(float(linha["grau_1"])),
                    _brl(float(linha["grau_2"])),
                    _brl(float(linha["grau_4"])),
                    _brl(float(linha["media_do_alvo"])),
                ]
                for _, linha in faixas.iterrows()
            ],
        )
    )
    adicionar(
        f"\nO grau 4 chega a valores de ordem de grandeza absurda, enquanto o máximo "
        f"observado é {_brl(float(faixas.attrs['maximo_observado']))}. Um modelo que só "
        "viu até certo ponto não tem informação para dizer o que acontece depois dele.\n"
    )

    adicionar("## 8. O modelo escolhido e a entrega\n")
    adicionar(
        f"Como nenhum grau supera o baseline, o modelo entregue é **{melhor.nome}**: "
        "prevê a média histórica para qualquer vendedor. É o modelo com melhor R² de "
        "validação e o único cuja previsão não é ficção.\n"
    )
    adicionar(
        "A entrega segue o enunciado com **API (FastAPI) + interface Streamlit**:\n\n"
        "- `receita api` sobe `POST /prever` e `GET /modelo`\n"
        "- `receita app` sobe a interface que consome a API\n"
        "- `GET /modelo` devolve a comparação de graus e o aviso de que o modelo não tem "
        "poder preditivo — a transparência fica no contrato, não só na documentação\n"
    )

    adicionar("## 9. Limitações\n")
    adicionar(
        "- A conclusão vale para **este** dataset. Outro conjunto com relação real "
        "(preço, região, produto) teria outro resultado.\n"
        "- Ausência de sinal foi testada com Pearson, Spearman, informação mútua, "
        "random forest e permutação. Nenhum método prova ausência absoluta; todos "
        "concordam aqui.\n"
        "- A receita uniforme entre 1.000 e 10.000 sugere geração aleatória — vale "
        "confirmar com quem produziu a base antes de usar em produção.\n"
        "- O modelo de média é honesto, mas inútil para decisão individual: para qualquer "
        "vendedor, a previsão é a mesma.\n"
    )

    if figuras:
        adicionar("## 10. Figuras\n")
        legendas = {
            "distribuicoes": "Distribuição das variáveis",
            "heatmap": "Correlação entre as variáveis",
            "dispersao": "Receita contra cada feature",
            "r2_modelos": "R² por modelo (0 = baseline)",
            "real_previsto": "Real × previsto do modelo escolhido",
            "extrapolacao": "Grau 4 dentro e fora do intervalo observado",
            "permutacao": "Distribuição nula do teste de permutação",
            "previsoes": "Previsão comparada por modelo",
            "coeficientes": "Coeficientes do grau 2 entre folds",
        }
        for chave, caminho in figuras.items():
            adicionar(f"### {legendas.get(chave, chave)}\n")
            adicionar(f"![{legendas.get(chave, chave)}]({Path(caminho).name})\n")

    adicionar("## 11. Como rodar\n")
    adicionar(
        "```bash\n"
        'pip install -e ".[dev]"\n'
        "receita resumo\n"
        "receita relatorio\n"
        "receita prever --tempo 80 --vendas 50 --sazonal 8\n"
        "receita api        # http://localhost:8000/docs\n"
        "receita app        # interface Streamlit\n"
        "pytest\n"
        "```\n"
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return destino
