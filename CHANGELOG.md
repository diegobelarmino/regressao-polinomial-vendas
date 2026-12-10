# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

### Adicionado

- Análise de estabilidade dos coeficientes do grau 2 entre folds, com contagem de
  termos que trocam de sinal e figura correspondente.
- Importância por permutação medida no conjunto de teste.
- Diagnóstico de resíduos do modelo entregue (Shapiro-Wilk, com guarda de aplicabilidade).
- Comando `receita comparar` e figura de previsões por modelo para um vendedor.

## [0.1.0] - 2026-12-10

### Adicionado

- Leitura e validação do CSV de vendas, com faixas por coluna.
- EDA com descritivas, correlação, informação mútua, teste de uniformidade e
  outliers por IQR.
- Pipelines de regressão polinomial (graus 1 a 4) com padronização antes do
  polinômio, além do baseline de média.
- Avaliação por validação cruzada em 5 folds, com R², desvio e MAE.
- Teste de permutação para comparar o modelo com a distribuição nula.
- Análise de extrapolação dentro e fora do intervalo observado.
- Relatório em Markdown e sete figuras geradas por código.
- Modelo entregue como baseline de média, com model card explícito.
- API FastAPI (`/health`, `/modelo`, `/prever`) e interface Streamlit.
- Dockerfiles e docker-compose para API + interface.
- CLI `receita resumo | relatorio | prever | treinar | api | app`.
- Notebook executável validado pela CI.
- 51 testes (incluindo API com TestClient) e CI em Python 3.10–3.13.

[Não lançado]: https://github.com/diegobelarmino/regressao-polinomial-vendas/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/regressao-polinomial-vendas/releases/tag/v0.1.0
