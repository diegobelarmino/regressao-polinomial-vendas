"""Interface Streamlit que consome a API de previsão."""

from __future__ import annotations

import os

import requests
import streamlit as st

API = os.getenv("RECEITA_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Previsão de Receita", page_icon="📈", layout="centered")

st.title("Previsão de receita de vendas")
st.caption("Desafio de regressão polinomial — API + Streamlit")

try:
    info = requests.get(f"{API}/modelo", timeout=5).json()
except requests.RequestException:
    st.error(
        f"Não foi possível falar com a API em {API}. "
        "Suba a API com `receita api` antes de abrir a interface."
    )
    st.stop()

st.warning(f"⚠️ {info['aviso']}")
st.metric("R² de validação do modelo", f"{info['r2_validacao']:.3f}")

coluna_1, coluna_2 = st.columns(2)
with coluna_1:
    tempo = st.number_input(
        "Tempo de experiência (meses)", min_value=1.0, max_value=240.0, value=60.0
    )
    vendas = st.number_input("Número de vendas", min_value=1.0, max_value=500.0, value=50.0)
with coluna_2:
    sazonal = st.slider("Fator sazonal", min_value=1, max_value=10, value=6)

if st.button("Prever receita", type="primary"):
    payload = {
        "tempo_de_experiencia": tempo,
        "numero_de_vendas": vendas,
        "fator_sazonal": sazonal,
    }
    try:
        resposta = requests.post(f"{API}/prever", json=payload, timeout=10)
        resposta.raise_for_status()
    except requests.RequestException as erro:
        st.error(f"Falha na chamada da API: {erro}")
    else:
        dados = resposta.json()
        st.metric("Receita prevista", f"R$ {dados['receita_prevista']:,.2f}".replace(",", "."))
        st.caption(f"Modelo: {dados['modelo']} · R² de validação: {dados['r2_validacao']:.3f}")

with st.expander("Model card: por que a previsão é a média"):
    st.write(info["aviso"])
    st.dataframe(info["comparacao"], use_container_width=True)
    st.caption(
        "Comparação por validação cruzada. R² ≤ 0 significa desempenho igual ou pior "
        "que prever a média histórica."
    )
