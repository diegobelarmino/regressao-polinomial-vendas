import pandas as pd
import pytest

from receita.estabilidade import (
    coeficientes_por_fold,
    importancia_por_permutacao,
    resumo_estabilidade,
    termos_instaveis,
)


class TestCoeficientesPorFold:
    def test_formato(self, base):
        tabela = coeficientes_por_fold(base, grau=2, folds=5)

        assert tabela.shape == (9, 5)
        assert list(tabela.columns) == [1, 2, 3, 4, 5]

    def test_grau_1_tem_tres_termos(self, base):
        tabela = coeficientes_por_fold(base, grau=1, folds=3)

        assert tabela.shape == (3, 3)

    def test_folds_invalidos(self, base):
        with pytest.raises(ValueError):
            coeficientes_por_fold(base, folds=1)


class TestEstabilidade:
    def test_conta_trocas_de_sinal(self, base):
        tabela = coeficientes_por_fold(base, grau=2, folds=5)
        resumo = resumo_estabilidade(tabela)

        assert resumo.termos == 9
        assert resumo.trocas_de_sinal > 0
        assert 0 < resumo.taxa_de_instabilidade <= 1

    def test_termos_ordenados_por_desvio(self, base):
        tabela = coeficientes_por_fold(base, grau=2, folds=5)
        resumo = termos_instaveis(tabela)

        assert list(resumo.columns) == ["media", "desvio", "minimo", "maximo"]
        assert resumo["desvio"].is_monotonic_decreasing

    def test_conta_troca_quando_um_termo_muda_de_sinal(self):
        frame = pd.DataFrame(
            [[1.0, 1.0], [-1.0, 1.0], [2.0, 2.0]],
            index=["a", "b", "c"],
            columns=[1, 2],
        )

        resumo = resumo_estabilidade(frame)

        assert resumo.trocas_de_sinal == 1
        assert resumo.termos == 3


class TestPermutacao:
    def test_formato(self, base):
        tabela = importancia_por_permutacao(base, grau=2, repeticoes=10)

        assert list(tabela.columns) == ["feature", "media", "desvio"]
        assert len(tabela) == 3
        assert tabela["media"].max() < 0.5

    def test_alguma_importancia_proxima_de_zero(self, base):
        tabela = importancia_por_permutacao(base, grau=2, repeticoes=20)

        assert (tabela["media"].abs() < 0.5).all()
