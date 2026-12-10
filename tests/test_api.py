import pytest
from fastapi.testclient import TestClient

from receita.api import app


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as testador:
        yield testador


def test_health(cliente):
    resposta = cliente.get("/health")

    assert resposta.status_code == 200
    assert resposta.json() == {"status": "ok"}


def test_modelo_expoe_aviso_e_comparacao(cliente):
    resposta = cliente.get("/modelo")

    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["modelo"] == "Baseline (média)"
    assert "não tem poder preditivo" in dados["aviso"]
    assert len(dados["comparacao"]) == 5
    assert dados["r2_validacao"] <= 0


def test_prever_retorna_media(cliente):
    payload = {
        "tempo_de_experiencia": 60,
        "numero_de_vendas": 50,
        "fator_sazonal": 6,
    }
    resposta = cliente.post("/prever", json=payload)

    assert resposta.status_code == 200
    dados = resposta.json()
    assert 4_000 < dados["receita_prevista"] < 6_000
    assert dados["modelo"] == "Baseline (média)"


def test_prever_valida_faixas(cliente):
    payload = {"tempo_de_experiencia": 60, "numero_de_vendas": 50, "fator_sazonal": 11}
    resposta = cliente.post("/prever", json=payload)

    assert resposta.status_code == 422


def test_prever_exige_campos(cliente):
    resposta = cliente.post("/prever", json={"tempo_de_experiencia": 60})

    assert resposta.status_code == 422


def test_openapi_disponivel(cliente):
    resposta = cliente.get("/openapi.json")

    assert resposta.status_code == 200
    assert "/prever" in resposta.json()["paths"]
