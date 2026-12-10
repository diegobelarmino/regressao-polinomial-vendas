# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"
receita resumo
receita relatorio
receita prever --tempo 80 --vendas 50 --sazonal 8
receita api        # http://localhost:8000/docs
receita app        # Streamlit
pytest
ruff check .
```

## Regras

- **Nunca afirmar sinal que não existe.** Este dataset é ruído uniforme; qualquer
  R² alto é split sortudo ou overfitting. O relatório precisa continuar dizendo isso.
- **Baseline obrigatório** em qualquer comparação de modelo.
- **Nenhum número à mão** no relatório: tudo vem de `src/receita/`.
- O aviso de "modelo sem poder preditivo" faz parte do contrato da API — não
  remover de `/modelo` nem de `/prever`.
- Escala sempre antes do `PolynomialFeatures`.
- Coeficiente só é interpretável se sobrevive à troca de fold; reportar instabilidade.
- Importância por permutação é medida no teste, nunca no treino.
- Mudança de comportamento exige teste.

## Estrutura

```text
src/receita/dados.py        leitura e validação
src/receita/perfil.py       descritivas, correlação, MI, KS
src/receita/modelos.py      pipelines, CV, baseline, permutação
src/receita/extrapolacao.py previsão fora do intervalo
src/receita/graficos.py     7 figuras
src/receita/relatorio.py    Markdown
src/receita/api.py          FastAPI
src/receita/app.py          Streamlit
src/receita/cli.py          argparse
tests/                      pytest, incluindo TestClient da API
deploy/                     Dockerfiles + compose
```

## Armadilhas conhecidas

- `cross_validate` com `scoring="r2"` devolve a chave `test_score`, não `test_r2`.
- `PolynomialFeatures` sem escala gera valores na casa de 10^8.
- Grau 4 tem o melhor R² de treino e o pior de validação: não escolher pelo treino.
- O notebook é executado pela CI; mantenha-o executável e com saídas atualizadas.
