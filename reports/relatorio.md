# Previsão de receita de vendas — regressão polinomial

Análise completa do dataset de vendas: EDA, comparação de graus 1 a 4, validação cruzada, teste de permutação, análise de extrapolação e entrega do modelo via API e interface Streamlit.

## Resumo

| Item | Resultado |
| --- | --- |
| Registros | 100 vendedores, 4 variáveis |
| Correlação máxima com a receita | 0,0772 |
| Informação mútua máxima | 0,1280 |
| Alvo compatível com uniforme? | sim (KS p = 0,4688) |
| Melhor modelo por validação cruzada | Baseline (média) |
| R² de validação do melhor modelo | -0,1333 |
| Teste de permutação (grau 2) | p = 0,6700 |
| Conclusão | as features não explicam a receita |

> **Achado principal:** este dataset **não tem sinal**. A receita é compatível com uma distribuição uniforme independente das features, e nenhum grau do polinômio supera o baseline de média na validação cruzada. O trabalho honesto aqui não é entregar R² alto — é mostrar por que qualquer R² alto seria ruído.

## 1. Dados

| Variável | n | média | desvio | mínimo | mediana | máximo |
| --- | --- | --- | --- | --- | --- | --- |
| tempo_de_experiencia | 100 | 64,49 | 32,40 | 1,00 | 64,50 | 119,00 |
| numero_de_vendas | 100 | 54,49 | 25,31 | 10,00 | 52,50 | 100,00 |
| fator_sazonal | 100 | 5,82 | 2,84 | 1,00 | 5,00 | 10,00 |
| receita_em_reais | 100 | 5.112,94 | 2.544,73 | 1.133,36 | 4.953,77 | 9.941,02 |

Sem valores nulos. Os outliers por IQR são poucos: tempo_de_experiencia=0, numero_de_vendas=0, fator_sazonal=0, receita_em_reais=0. O ponto central está na distribuição do alvo, não nos outliers.


**Teste de uniformidade:** KS contra Uniforme(1.000; 10.000) dá p = 0,4688 — não se rejeita que a receita seja uniforme no intervalo. Uma variável gerada assim não tem relação com nada.

## 2. Existe sinal?

| Feature | Pearson | Spearman | Informação mútua |
| --- | --- | --- | --- |
| numero_de_vendas | 0,0772 | 0,0769 | 0,1280 |
| tempo_de_experiencia | -0,0428 | -0,0447 | 0,0640 |
| fator_sazonal | 0,0317 | 0,0352 | 0,0043 |

Correlação mede relação linear; informação mútua capta qualquer dependência. As duas ficam perto de zero. Não é "relação fraca": é ausência de relação detectável, inclusive não linear.

## 3. Comparação de modelos

Validação cruzada em 5 folds, com padronização antes do polinômio. R² negativo significa **pior que prever a média**.

| Modelo | Features | R² CV | Desvio | MAE CV | R² treino |
| --- | --- | --- | --- | --- | --- |
| Baseline (média) | 3 | -0,1333 | 0,1376 | R$ 2.222,87 | 0,0000 |
| Polinomial grau 1 | 3 | -0,2403 | 0,2311 | R$ 2.322,85 | 0,0091 |
| Polinomial grau 2 | 9 | -0,2944 | 0,3026 | R$ 2.349,98 | 0,0562 |
| Polinomial grau 3 | 19 | -1,2836 | 0,9732 | R$ 2.904,29 | 0,1033 |
| Polinomial grau 4 | 34 | -38,2783 | 44,4590 | R$ 6.314,01 | 0,2947 |

O **baseline de média** vence todos os graus: R² -0,1333. Adicionar termos polinomiais só aumenta a variância do ajuste. O grau 4 chega a R² -38,2783 — quanto mais flexível, pior fora da amostra.

## 4. Teste de permutação

Embaralhando o alvo 200 vezes, a R² de validação do grau 2 vira uma distribuição nula. Se a R² observada pertence a essa distribuição, o modelo não achou estrutura.

| Medida | Valor |
| --- | --- |
| R² observada (grau 2) | -0,2944 |
| Média da nula | -0,2473 |
| Desvio da nula | 0,1229 |
| p-valor | 0,6700 |

O valor observado está dentro da nula (p = 0,6700). O modelo aprendeu a mesma coisa que aprenderia com números embaralhados: nada.

## 5. O que a resolução de referência faz

A referência usa **apenas grau 2**, sem padronização, com **um único split** 80/20 e sem validação cruzada. Com a semente 42, esse split produz:

| Medida da referência | Valor |
| --- | --- |
| R² no teste (semente 42) | 0,1225 |
| MSE no teste | 3.983.443,61 |
| R² no treino | 0,0327 |

O R² de 0,1225 parece "algum sinal" — mas é um split sortudo. Variando só a semente: seed 1: -0,1528, seed 7: -0,1674, seed 13: -0,2445, seed 21: -0,1295, seed 42: 0,1225. A média da validação cruzada é -0,2944.


É o exemplo clássico de por que um único split não é avaliação: com 100 pontos e ruído puro, a divisão escolhida decide o resultado. A referência também não faz EDA, não analisa resíduos e não entrega o modelo (o enunciado pede API, Gradio ou Streamlit).

## 6. Estabilidade e previsões

Os coeficientes do grau 2 foram estimados em 5 folds. **4 dos 9 termos trocam de sinal** (44,44%): um coeficiente que muda de direção conforme o pedaço da amostra não descreve relação, descreve ruído.

| Termo | Média | Desvio | Mínimo | Máximo |
| --- | --- | --- | --- | --- |
| x0 | 57,77 | 242,06 | -281,71 | 392,28 |
| x1 x2 | -280,27 | 169,60 | -567,77 | -120,00 |
| x1^2 | -118,91 | 158,69 | -351,29 | 81,48 |
| x0 x1 | -195,17 | 157,65 | -364,48 | 51,94 |
| x1 | 276,53 | 156,68 | 61,92 | 482,79 |

**Importância por permutação no teste** (no treino, um modelo flexível consegue explorar ruído e toda feature parece importante):

| Feature | Importância média | Desvio |
| --- | --- | --- |
| numero_de_vendas | 0,0365 | 0,0833 |
| fator_sazonal | 0,0303 | 0,1136 |
| tempo_de_experiencia | -0,1019 | 0,1434 |

Os valores são compatíveis com zero — um deles negativo. Remover uma feature do modelo chega a **melhorar** a R² de teste, o que só acontece quando a feature não carrega informação.

**Resíduos do modelo entregue:** desvio de R$ 2.544,73, mínimo R$ -3.979,58 e máximo R$ 4.828,07. Shapiro-Wilk: rejeita-se a normalidade (p ≤ 0,05) (p = 0,0010). Faz sentido: com o baseline de média, o resíduo é o próprio alvo deslocado — uniforme, não normal. A suposição clássica não se verifica, e não importa: o modelo não faz inferência sobre coeficientes.

### Previsões comparadas

Para o vendedor do enunciado (80, 150, 8), que está fora do intervalo observado:

| Modelo | Previsão |
| --- | --- |
| Média (entregue) | R$ 5.112,94 |
| Grau 1 | R$ 5.912,77 |
| Grau 2 | R$ 3.546,05 |
| Grau 4 | R$ 81.732,78 |

O grau 4 responde R$ 81.732,78 para um vendedor cujo máximo observado na base é R$ 9.941,02. É a diferença entre interpolar e extrapolar — e a razão pela qual o modelo entregue não usa grau alto.

## 7. Extrapolação

Polinômio de grau alto fora do intervalo observado diverge. A referência prevê com 80 meses, 150 vendas e sazonalidade 8 — 150 vendas está **fora** do máximo observado. O efeito:

| Ponto (tempo, vendas, sazonal) | Fora do intervalo | Grau 1 | Grau 2 | Grau 4 | Média do alvo |
| --- | --- | --- | --- | --- | --- |
| 80, 150, 8 | sim | R$ 5.912,77 | R$ 3.546,05 | R$ 81.732,78 | R$ 5.112,94 |
| 120, 200, 10 | sim | R$ 6.254,65 | R$ -3.390,39 | R$ 671.940,99 | R$ 5.112,94 |
| 200, 300, 10 | sim | R$ 6.823,90 | R$ -22.056,29 | R$ 3.635.865,28 | R$ 5.112,94 |

O grau 4 chega a valores de ordem de grandeza absurda, enquanto o máximo observado é R$ 9.941,02. Um modelo que só viu até certo ponto não tem informação para dizer o que acontece depois dele.

## 8. O modelo escolhido e a entrega

Como nenhum grau supera o baseline, o modelo entregue é **Baseline (média)**: prevê a média histórica para qualquer vendedor. É o modelo com melhor R² de validação e o único cuja previsão não é ficção.

A entrega segue o enunciado com **API (FastAPI) + interface Streamlit**:

- `receita api` sobe `POST /prever` e `GET /modelo`
- `receita app` sobe a interface que consome a API
- `GET /modelo` devolve a comparação de graus e o aviso de que o modelo não tem poder preditivo — a transparência fica no contrato, não só na documentação

## 9. Limitações

- A conclusão vale para **este** dataset. Outro conjunto com relação real (preço, região, produto) teria outro resultado.
- Ausência de sinal foi testada com Pearson, Spearman, informação mútua, random forest e permutação. Nenhum método prova ausência absoluta; todos concordam aqui.
- A receita uniforme entre 1.000 e 10.000 sugere geração aleatória — vale confirmar com quem produziu a base antes de usar em produção.
- O modelo de média é honesto, mas inútil para decisão individual: para qualquer vendedor, a previsão é a mesma.

## 10. Figuras

### Distribuição das variáveis

![Distribuição das variáveis](distribuicoes.png)

### Correlação entre as variáveis

![Correlação entre as variáveis](heatmap.png)

### Receita contra cada feature

![Receita contra cada feature](dispersao_features.png)

### R² por modelo (0 = baseline)

![R² por modelo (0 = baseline)](r2_por_modelo.png)

### Real × previsto do modelo escolhido

![Real × previsto do modelo escolhido](real_previsto.png)

### Grau 4 dentro e fora do intervalo observado

![Grau 4 dentro e fora do intervalo observado](extrapolacao.png)

### Previsão comparada por modelo

![Previsão comparada por modelo](previsoes_comparadas.png)

### Coeficientes do grau 2 entre folds

![Coeficientes do grau 2 entre folds](coeficientes_entre_folds.png)

### Distribuição nula do teste de permutação

![Distribuição nula do teste de permutação](permutacao.png)

## 11. Como rodar

```bash
pip install -e ".[dev]"
receita resumo
receita relatorio
receita prever --tempo 80 --vendas 50 --sazonal 8
receita api        # http://localhost:8000/docs
receita app        # interface Streamlit
pytest
```

