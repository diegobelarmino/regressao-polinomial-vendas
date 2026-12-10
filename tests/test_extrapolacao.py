import pytest

from receita.extrapolacao import (
    fora_do_intervalo,
    intervalo_observado,
    prever_faixas,
)


class TestIntervalo:
    def test_intervalo_observado(self, base):
        limites = intervalo_observado(base)

        assert limites["fator_sazonal"] == (1.0, 10.0)
        assert limites["tempo_de_experiencia"][0] == 1.0
        assert limites["tempo_de_experiencia"][1] == pytest.approx(119.0)


class TestForaDoIntervalo:
    def test_ponto_dentro(self, base):
        assert fora_do_intervalo(base, (60.0, 50.0, 5.0)) is False

    def test_ponto_fora_por_vendas(self, base):
        assert fora_do_intervalo(base, (60.0, 150.0, 5.0)) is True

    def test_ponto_fora_por_tempo(self, base):
        assert fora_do_intervalo(base, (200.0, 50.0, 5.0)) is True


class TestPrevisao:
    def test_compara_graus(self, base):
        tabela = prever_faixas(base, graus=(1, 2, 4))

        assert len(tabela) == 3
        assert {"grau_1", "grau_2", "grau_4"} <= set(tabela.columns)
        assert tabela["fora_do_intervalo"].any()

    def test_grau_4_explode_fora_do_intervalo(self, base):
        tabela = prever_faixas(base, graus=(4,), pontos=((200.0, 300.0, 10.0),))
        previsao = float(tabela.loc[0, "grau_4"])
        media = float(tabela.loc[0, "media_do_alvo"])

        assert previsao > media * 10

    def test_grau_1_fica_proximo_da_media_fora(self, base):
        tabela = prever_faixas(base, graus=(1,), pontos=((200.0, 300.0, 10.0),))
        previsao = float(tabela.loc[0, "grau_1"])

        assert -50_000 < previsao < 100_000
