import numpy as np
import pytest

from receita.residuos import calcular, normalidade, resumo


class TestCalculo:
    def test_residuo_e_diferenca(self):
        assert list(calcular(np.array([10.0, 20.0]), np.array([9.0, 21.0]))) == [1.0, -1.0]

    def test_tamanhos_diferentes(self):
        with pytest.raises(ValueError):
            calcular(np.array([1.0]), np.array([1.0, 2.0]))


class TestResumo:
    def test_estatisticas(self):
        resultado = resumo(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))

        assert resultado["n"] == 5
        assert resultado["media"] == pytest.approx(0.0)
        assert resultado["minimo"] == -2.0

    def test_vazio(self):
        with pytest.raises(ValueError):
            resumo(np.array([]))


class TestNormalidade:
    def test_residuos_zero(self):
        resultado = normalidade(np.zeros(50))

        assert resultado.aplicavel is False
        assert resultado.normal_5 is None

    def test_normal_passa(self):
        gerador = np.random.default_rng(42)
        resultado = normalidade(gerador.normal(0, 1, 300))

        assert resultado.normal_5 is True

    def test_uniforme_rejeita(self):
        gerador = np.random.default_rng(0)
        resultado = normalidade(gerador.uniform(-1, 1, 300))

        assert resultado.normal_5 is False

    def test_poucos_pontos(self):
        with pytest.raises(ValueError):
            normalidade(np.array([1.0, 2.0]))


def test_residuos_do_baseline_sao_uniformes(base):
    from receita.modelos import treinar_final

    modelo, _ = treinar_final(base)
    previsto = modelo.predict(base[["tempo_de_experiencia", "numero_de_vendas", "fator_sazonal"]])
    residuos = calcular(base["receita_em_reais"].to_numpy(), previsto)

    assert resumo(residuos)["desvio"] == pytest.approx(base["receita_em_reais"].std(ddof=1))
    assert normalidade(residuos).normal_5 is False
