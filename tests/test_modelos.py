import numpy as np
import pytest

from receita.modelos import (
    avaliar_como_referencia,
    comparar_modelos,
    criar_baseline,
    criar_pipeline,
    distribuicao_nula,
    melhor_candidato,
    metricas,
    r2_em_sementes,
    treinar_final,
)
from receita.modelos import (
    teste_permutacao as permutacao_teste,
)


class TestMetricas:
    def test_previsao_perfeita(self):
        resultado = metricas([1, 2, 3], [1, 2, 3])

        assert resultado["mae"] == 0
        assert resultado["rmse"] == 0
        assert resultado["r2"] == 1

    def test_erro_conhecido(self):
        resultado = metricas([10, 20], [12, 18])

        assert resultado["mae"] == pytest.approx(2)
        assert resultado["mse"] == pytest.approx(4)
        assert resultado["rmse"] == pytest.approx(2)

    def test_tamanhos_diferentes(self):
        with pytest.raises(ValueError):
            metricas([1], [1, 2])


class TestPipelines:
    def test_grau_invalido(self):
        with pytest.raises(ValueError):
            criar_pipeline(0)

    def test_polynomial_features_crescem_com_grau(self, base):
        from receita.dados import COLUNAS

        X = base[COLUNAS]
        y = base["receita_em_reais"]
        tamanhos = {}
        for grau in (1, 2, 3):
            modelo = criar_pipeline(grau).fit(X, y)
            tamanhos[grau] = modelo.named_steps["polinomio"].n_output_features_

        assert tamanhos[1] == 3
        assert tamanhos[2] == 9
        assert tamanhos[3] == 19

    def test_baseline_e_dummy(self, base):
        from receita.dados import ALVO, COLUNAS

        modelo = criar_baseline().fit(base[COLUNAS], base[ALVO])
        previsao = modelo.predict(base[COLUNAS].head(5))

        assert np.allclose(previsao, base[ALVO].mean())


class TestComparacao:
    def test_tabela_tem_baseline_e_graus(self, base):
        tabela = comparar_modelos(base)

        assert len(tabela) == 5
        assert "Baseline (média)" in set(tabela["nome"])
        assert set(tabela["grau"]) == {0, 1, 2, 3, 4}

    def test_todos_os_graus_tem_r2_negativo(self, base):
        tabela = comparar_modelos(base)
        graus = tabela[tabela["grau"] > 0]

        assert (graus["r2_cv"] < 0).all()

    def test_baseline_vence(self, base):
        melhor = melhor_candidato(base)

        assert melhor.nome == "Baseline (média)"
        assert melhor.grau == 0
        assert melhor.tem_sinal is False

    def test_grau_maior_e_pior(self, base):
        tabela = comparar_modelos(base).set_index("grau")

        assert tabela.loc[4, "r2_cv"] < tabela.loc[1, "r2_cv"]

    def test_treinar_final_devolve_modelo_ajustado(self, base):
        modelo, melhor = treinar_final(base)
        previsao = modelo.predict(
            base[["tempo_de_experiencia", "numero_de_vendas", "fator_sazonal"]]
        )

        assert len(previsao) == len(base)
        assert melhor.nome == "Baseline (média)"


class TestPermutacao:
    def test_observado_dentro_da_nula(self, base):
        resultado = permutacao_teste(base, grau=2, repeticoes=60)

        assert resultado["p_valor"] > 0.05
        assert resultado["observado"] < 0.2

    def test_distribuicao_nula_tem_tamanho_certo(self, base):
        nulos, observado = distribuicao_nula(base, grau=2, repeticoes=30)

        assert len(nulos) == 30
        assert isinstance(observado, float)

    def test_repeticoes_invalidas(self, base):
        with pytest.raises(ValueError):
            permutacao_teste(base, repeticoes=5)


class TestReferencia:
    def test_split_sortudo_tem_r2_positivo(self, base):
        resultado = avaliar_como_referencia(base)

        assert resultado["r2_teste"] > 0.05

    def test_r2_varia_muito_com_a_semente(self, base):
        valores = r2_em_sementes(base)

        assert len(valores) == 5
        assert max(valores.values()) - min(valores.values()) > 0.2
