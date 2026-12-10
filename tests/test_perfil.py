import pytest

from receita.perfil import (
    correlacoes,
    descritivas,
    informacao_mutua,
    outliers_iqr,
)
from receita.perfil import (
    teste_uniforme as ks_uniforme,
)


class TestDescritivas:
    def test_colunas(self, base):
        tabela = descritivas(base)

        assert list(tabela.columns) == [
            "n",
            "média",
            "desvio",
            "mínimo",
            "q1",
            "mediana",
            "q3",
            "máximo",
        ]
        assert len(tabela) == 4

    def test_valores_conhecidos(self, base):
        tabela = descritivas(base)

        assert tabela.loc["tempo_de_experiencia", "mínimo"] == 1
        assert tabela.loc["fator_sazonal", "máximo"] == 10
        assert tabela.loc["receita_em_reais", "média"] == pytest.approx(5112.94, abs=0.1)


class TestSinal:
    def test_correlacao_baixa(self, base):
        matriz = correlacoes(base)

        assert matriz["pearson"].abs().max() < 0.2
        assert matriz["spearman"].abs().max() < 0.3

    def test_informacao_mutua_baixa(self, base):
        valores = informacao_mutua(base)

        assert valores.max() < 0.4
        assert set(valores.index) == {
            "tempo_de_experiencia",
            "numero_de_vendas",
            "fator_sazonal",
        }

    def test_alvo_compativel_com_uniforme(self, base):
        resultado = ks_uniforme(base)

        assert "p_valor" in resultado
        assert resultado["p_valor"] > 0.05


class TestOutliers:
    def test_limites_presentes(self, base):
        info = outliers_iqr(base)

        assert set(info) == {
            "tempo_de_experiencia",
            "numero_de_vendas",
            "fator_sazonal",
            "receita_em_reais",
        }
        assert all("n_outliers" in dados for dados in info.values())
