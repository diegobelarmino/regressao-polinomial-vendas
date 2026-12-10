# Previsão de receita de vendas — regressão polinomial

[![CI](https://github.com/diegobelarmino/regressao-polinomial-vendas/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/regressao-polinomial-vendas/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Desafio de regressão polinomial da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-regressao-polinominal):
EDA, comparação de graus 1 a 4, validação cruzada, teste de permutação, análise
de extrapolação — e o modelo entregue via **API (FastAPI) + Streamlit**.

## O que os dados dizem

Este dataset **não tem sinal**. A receita é compatível com uma distribuição
uniforme entre R$ 1.000 e R$ 10.000, independente das features:

| Evidência | Resultado |
| --- | --- |
| Correlação máxima com a receita | 0,0772 |
| Informação mútua máxima | 0,1280 |
| KS contra Uniforme(1.000; 10.000) | p = 0,4688 |
| Melhor modelo na validação cruzada | **Baseline (média)** |
| R² do melhor modelo | −0,1333 |
| Teste de permutação (grau 2) | p = 0,67 |

Ou seja: nenhum grau do polinômio supera prever a média histórica. O trabalho
honesto aqui não é entregar R² alto — é mostrar por que qualquer R² alto seria
ruído.

## Comparação de modelos

| Modelo | Features | R² validação | MAE validação |
| --- | --- | --- | --- |
| **Baseline (média)** | 3 | **−0,1333** | R$ 2.222,87 |
| Polinomial grau 1 | 3 | −0,2403 | R$ 2.322,85 |
| Polinomial grau 2 | 9 | −0,2944 | R$ 2.349,98 |
| Polinomial grau 3 | 19 | −1,2836 | R$ 2.904,29 |
| Polinomial grau 4 | 34 | −38,2783 | R$ 6.314,01 |

Quanto mais flexível o polinômio, pior fora da amostra. R² negativo significa
**pior que prever a média**.

## Estabilidade dos coeficientes

O grau 2 tem 9 termos. Estimando em 5 folds, **4 deles trocam de sinal** conforme o
pedaço da amostra — um coeficiente que muda de direção não descreve relação.

E a importância por permutação **no teste** confirma: as três features ficam
compatíveis com zero (uma negativa). No treino, um modelo flexível consegue explorar
ruído e toda feature pareceria importante — por isso a medição é no teste.

## O que a referência faz de diferente

A resolução oficial usa apenas grau 2, sem padronização, com **um único split**
80/20 e sem validação cruzada. Com a semente 42, esse split dá R² = **0,1225** —
parece "algum sinal". Variando só a semente:

```
seed  1: -0,1528     seed 13: -0,2445     seed 42:  0,1225
seed  7: -0,1674     seed 21: -0,1295     CV média: -0,2944
```

É o exemplo clássico de por que um split não é avaliação: com 100 pontos e ruído
puro, a divisão escolhida decide o resultado.

## Extrapolação

O enunciado prevê com 150 vendas — acima do máximo observado (100). Polinômio de
grau alto fora do intervalo diverge:

| Ponto (tempo, vendas, sazonal) | Grau 1 | Grau 2 | Grau 4 |
| --- | --- | --- | --- |
| 80, 150, 8 | R$ 5.912,77 | R$ 3.546,05 | **R$ 81.732,78** |
| 200, 300, 10 | R$ 6.823,90 | −R$ 22.056,29 | **R$ 3.635.865,28** |

A previsão também é comparável por modelo na CLI: `receita comparar --tempo 80 --vendas 150 --sazonal 8`.

O máximo observado é R$ 9.941,02. Um modelo que viu até certo ponto não sabe o
que acontece depois dele.

## Entrega: API + Streamlit

```bash
pip install -e ".[dev]"

receita treinar    # salva models/modelo.joblib + model_card.json
receita api        # http://localhost:8000/docs
receita app        # interface Streamlit em http://localhost:8501
```

| Endpoint | O que devolve |
| --- | --- |
| `GET /health` | status |
| `GET /modelo` | model card: modelo, R², aviso e comparação de graus |
| `POST /prever` | receita prevista, modelo usado, R² e aviso |

O aviso de que o modelo não tem poder preditivo está **no contrato da API**, não
só no README.

### Docker

```bash
cd deploy
docker compose up --build
```

Sobe a API na porta 8000 e a interface na 8501, com a interface apontando para a
API por variável de ambiente.

## Notebook

`notebooks/desafio.ipynb` — 18 células, execução passo a passo. A CI executa o
notebook inteiro a cada push.

## Estrutura

```text
src/receita/
  dados.py         leitura e validação (faixas por coluna)
  perfil.py        descritivas, correlação, informação mútua, KS, outliers
  modelos.py       pipelines por grau, CV, baseline, permutação
  extrapolacao.py  previsão dentro e fora do intervalo observado
  persistencia.py  modelo.joblib + model_card.json
  graficos.py      9 figuras
  relatorio.py     reports/relatorio.md
  api.py           FastAPI (/health, /modelo, /prever)
  app.py           interface Streamlit
  cli.py           receita resumo | relatorio | prever | treinar | api | app
tests/             69 testes (incluindo API com TestClient)
notebooks/         desafio.ipynb executado
deploy/            Dockerfiles + docker-compose
```

## Decisões de método

- **Baseline obrigatório**: R² só significa algo ao lado do "prever a média".
- **Validação cruzada em vez de um split**: um split com 100 pontos e ruído decide
  o resultado por sorte.
- **Teste de permutação**: mede se o modelo encontrou estrutura ou apenas a
  estatística do ruído.
- **Escala antes do polinômio**: sem ela, `numero_de_vendas^4` chega a 10^8 e
  domina numericamente.
- **Modelo escolhido pela validação, não pelo treino**: o grau 4 tem o melhor R²
  de treino (0,29) e o pior de validação (−38).
- **Estabilidade como critério**: termo que troca de sinal entre folds é ruído, não relação.
- **Importância por permutação no teste**: no treino, modelo flexível explora ruído.

## Limitações

- A conclusão vale para **este** dataset. Outra base com relação real teria outro
  resultado.
- Ausência de sinal foi testada com Pearson, Spearman, informação mútua, random
  forest e permutação. Nenhum método prova ausência absoluta; todos concordam aqui.
- A distribuição uniforme da receita sugere geração aleatória — vale confirmar com
  quem produziu a base antes de usar em produção.
- O modelo de média é honesto, mas inútil para decisão individual: a previsão é a
  mesma para qualquer vendedor.

## Licença

MIT
