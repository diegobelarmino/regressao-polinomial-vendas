from receita.cli import main
from receita.relatorio import gerar_relatorio


def test_relatorio_tem_as_secoes(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    for secao in (
        "Resumo",
        "1. Dados",
        "2. Existe sinal?",
        "3. Comparação de modelos",
        "4. Teste de permutação",
        "5. O que a resolução de referência faz",
        "6. Estabilidade e previsões",
        "7. Extrapolação",
        "8. O modelo escolhido e a entrega",
        "9. Limitações",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_explicita_ausencia_de_sinal(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    assert "não tem sinal" in texto
    assert "uniforme" in texto


def test_relatorio_compara_com_a_referencia(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    assert "split sortudo" in texto
    assert "semente" in texto


def test_relatorio_gera_nove_figuras(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md", tmp_path / "figuras")

    pngs = {p.name for p in (tmp_path / "figuras").glob("*.png")}
    assert pngs == {
        "coeficientes_entre_folds.png",
        "dispersao_features.png",
        "distribuicoes.png",
        "extrapolacao.png",
        "heatmap.png",
        "permutacao.png",
        "previsoes_comparadas.png",
        "r2_por_modelo.png",
        "real_previsto.png",
    }
    assert len(pngs) == 9


def test_sem_figuras_nao_cria_pasta(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md")

    assert not (tmp_path / "figuras").exists()


def test_cli_resumo(capsys):
    codigo = main(["resumo"])
    saida = capsys.readouterr().out

    assert codigo == 0
    assert "registros:            100" in saida
    assert "Baseline (média)" in saida
    assert "sem sinal" in saida


def test_cli_prever(capsys):
    codigo = main(["prever", "--tempo", "80", "--vendas", "50", "--sazonal", "8"])
    saida = capsys.readouterr().out

    assert codigo == 0
    assert "receita prevista" in saida
    assert "sem poder preditivo" in saida


def test_cli_treinar_salva_modelo_e_card(tmp_path, capsys):
    codigo = main(["treinar", "--saida", str(tmp_path)])

    assert codigo == 0
    assert (tmp_path / "modelo.joblib").exists()
    assert (tmp_path / "model_card.json").exists()
    assert "model card" in capsys.readouterr().out


def test_cli_comparar(capsys):
    codigo = main(["comparar", "--tempo", "80", "--vendas", "150", "--sazonal", "8"])
    saida = capsys.readouterr().out

    assert codigo == 0
    assert "Grau 4" in saida
    assert "fora do intervalo observado: sim" in saida
