import pandas as pd
import pytest

from receita.dados import ErroDeDados, carregar, features_e_alvo, validar


class TestCarregar:
    def test_colunas_e_tamanho(self, base):
        assert list(base.columns) == [
            "tempo_de_experiencia",
            "numero_de_vendas",
            "fator_sazonal",
            "receita_em_reais",
        ]
        assert len(base) == 100

    def test_sem_nulos(self, base):
        assert not base.isna().any().any()

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "incompleto.csv"
        base = pd.DataFrame({"tempo_de_experiencia": [10], "numero_de_vendas": [5]})
        base.to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="Colunas ausentes"):
            carregar(caminho)


class TestValidar:
    def test_valor_nao_numerico(self, base, tmp_path):
        copia = base.copy()
        copia["numero_de_vendas"] = copia["numero_de_vendas"].astype(object)
        copia.loc[0, "numero_de_vendas"] = "muitas"
        caminho = tmp_path / "texto.csv"
        copia.to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="nulos ou não numéricos"):
            carregar(caminho)

    def test_faixa_invalida(self, base):
        copia = base.copy()
        copia.loc[0, "fator_sazonal"] = 11

        with pytest.raises(ErroDeDados, match="fator_sazonal"):
            validar(copia)

    def test_base_pequena(self, base):
        with pytest.raises(ErroDeDados, match="pequena"):
            validar(base.head(10))


def test_features_e_alvo(base):
    X, y = features_e_alvo(base)

    assert list(X.columns) == ["tempo_de_experiencia", "numero_de_vendas", "fator_sazonal"]
    assert len(X) == len(y) == 100
