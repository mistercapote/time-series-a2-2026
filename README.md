# Task 1 e Task 2: Diagnóstico, Baselines, SARIMA/SARIMAX e Modelos com Covariáveis

**Grupo:** Isaías Gouvéa Gonçalves, Henrique Coelho Beltrão, Henrique Gabriel Gasparelo, José Thevez Gomes Guedes, Luiz Eduardo Bravin

---

Este repositório contém a entrega da **Task 1 + Task 2** da disciplina de Séries Temporais. O projeto contempla análise exploratória e diagnóstica, implementação de quatro modelos *baseline*, SARIMA/SARIMAX, regressão linear, árvores, *boosting* e redes neurais em PyTorch (`MLP`, `LSTM`, `GRU`, `RNN` e `Transformer`), em horizonte de 28 dias, além de backtest e geração automatizada das previsões e métricas de desempenho para três séries temporais diárias da loja Walmart (`store_total`, `FOODS` e `HOBBIES`).

---

## 1. Instalação e Ambiente
Recomenda-se o uso de um ambiente virtual (venv ou conda) com Python 3.10+.

A partir da raiz do repositório, instale todas as dependências necessárias:

```bash
python -m pip install -r requirements.txt
```
A rede neural usa PyTorch (`torch`, já incluído no `requirements.txt`) e roda apenas em CPU; não é necessária GPU.

Reprodução Automatizada das Métricas (metricas.csv)
Para recalcular os erros e regerar o arquivo `metricas.csv`, execute:
```bash
python run.py
```


Seleção de covariáveis (stepwise por grupos no backtest dentro do treino; os conjuntos escolhidos já estão em `src/config.py`, em `COVARIAVEIS_DICT`). Para refazer as tabelas `resultados/selecao_covariaveis_<familia>.csv`:
```bash
python selecao_covariaveis.py linear arvore boosting
```
```bash
python selecao_covariaveis.py sarimax --k 6
```
O `sarimax` leva cerca de 1 hora; as outras famílias, cerca de 30 minutos no total.

## 2. Análise Interativa
O fluxo completo de modelagem, diagnósticos de autocorrelação (ACF/PACF) e inspeção visual das previsões pode ser executado diretamente no Jupyter Notebook:

```bash
jupyter notebook main.ipynb
```


### 3. Verificação da Submissão (Checks)
Para rodar os testes parciais de conformidade fornecidos, execute a partir da raiz:

```bash
python checks/check_task1.py --submission .
python checks/check_task2.py --submission . --ate linear
python checks/check_task2.py --submission . --ate arvore
python checks/check_task2.py --submission . --ate rede
```
