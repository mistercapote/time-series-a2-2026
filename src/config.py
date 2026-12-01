"""Constantes compartilhadas pelo notebook, pelo run.py e pelos módulos de src/.

Tudo que descreve o recorte do problema mora aqui, em um lugar só. Antes estes
valores estavam repetidos no run.py, no main.ipynb e no src/features.py: mudar
a origem da previsão em um deles e esquecer os outros faria o ajuste e a
previsão discordarem sem levantar erro.
"""

CAMINHO_TRAIN = "dados/treino.csv"
CAMINHO_VAL = "dados/validacao.csv"
CAMINHO_COVARIAVEIS = "dados/covariaveis.csv"

DATA_FIM_TRAIN = "2016-03-27"
DATA_INICIO_VAL = "2016-03-28"
DATA_FIM_VAL = "2016-04-24"

SERIES = ["store_total", "FOODS", "HOBBIES"]

SARIMA_DICT = {
    "store_total": ((1, 0, 0), (0, 1, 1, 7)),
    "FOODS": ((1, 0, 0), (0, 1, 1, 7)),
    "HOBBIES": ((1, 0, 0), (0, 1, 1, 7)),
}

SARIMAX_DICT = {
    "store_total": ((1, 0, 1), (2, 1, 1, 7)),
    "FOODS": ((1, 0, 2), (1, 1, 1, 7)),
    "HOBBIES": ((1, 0, 1), (0, 1, 1, 7)),
}

# Configurações (tipo, alpha, estrategia) selecionadas na validação interna (até 2016-03-27)
LINEAR_DICT = {
    "store_total": ("lasso", 25.0, "recursiva"),
    "FOODS": ("lasso", 50.0, "recursiva"),
    "HOBBIES": ("ridge", 500.0, "recursiva"),
}

ARVORE_DICT = {
    "store_total": ("arvore", 10, 5, 100, "recursiva"),
    "FOODS": ("rf", 5, 5, 100, "recursiva"),
    "HOBBIES": ("arvore", 10, 5, 100, "recursiva"),
}

BOOSTING_DICT = {
    "store_total": ("gbr", 100, 0.1, 3, "recursiva"),
    "FOODS": ("hist", 50, 0.1, 3, "recursiva"),
    "HOBBIES": ("gbr", 100, 0.1, 3, "direta"),
}

# Configurações (tipo, neuronios, camadas, lr, weight_decay, janela, estrategia) da rede
# Selecionadas entre ('mlp', 'lstm', 'gru', 'transformer') na validação interna (até 2016-03-27)
REDE_DICT = {
    "store_total": ("transformer", 64, 1, 1e-3, 0.0, 28, "recursiva"),
    "FOODS": ("transformer", 16, 1, 1e-3, 0.0, 28, "recursiva"),
    "HOBBIES": ("transformer", 64, 1, 1e-3, 0.0, 28, "recursiva"),
}

# Configurações (tipo, neuronios, camadas, lr, weight_decay, janela, estrategia) da LSTM
# Selecionadas isoladamente na validação interna (até 2016-03-27)
LSTM_DICT = {
    "store_total": ("lstm", 64, 1, 1e-2, 0.0, 28, "recursiva"),
    "FOODS": ("lstm", 16, 1, 1e-2, 0.0, 14, "recursiva"),
    "HOBBIES": ("lstm", 64, 1, 1e-2, 0.0, 14, "recursiva"),
}
# Seleção de covariáveis (stepwise por grupo no backtest): um grupo só entra se
# reduzir o MASE médio das janelas em mais que esta margem. Regra fixada antes de
# olhar as famílias além do linear; diferenças menores são tratadas como ruído.
TOL_SELECAO_COVARIAVEIS = 0.005

# Grupos de covariáveis (ver features.grupos_de_covariaveis) escolhidos por série
# no stepwise do backtest dentro do treino (selecao_covariaveis.py). Linear, árvore
# e boosting com 12 janelas; SARIMAX com 6 por custo. O conjunto completo também
# concorre no fim (model_checking.aplicar_regra_conjunto_completo).
# A rede fica fora: usa todas as 46 colunas.
_TODOS_OS_GRUPOS = [
    "dia_da_semana", "snap", "preco", "calendario_numerico", "event_type", "event_name",
]
COVARIAVEIS_DICT = {
    "linear": {
        "store_total": ["dia_da_semana", "snap", "preco", "event_name"],
        "FOODS": ["dia_da_semana", "snap", "event_name"],
        "HOBBIES": ["dia_da_semana", "calendario_numerico", "event_name"],
    },
    "sarimax": {
        "store_total": ["snap", "event_name"],
        "FOODS": list(_TODOS_OS_GRUPOS),
        "HOBBIES": ["event_name"],
    },
    "arvore": {
        "store_total": ["dia_da_semana", "snap", "calendario_numerico", "event_type"],
        "FOODS": ["dia_da_semana", "snap", "event_type"],
        "HOBBIES": ["dia_da_semana", "calendario_numerico"],
    },
    "boosting": {
        "store_total": list(_TODOS_OS_GRUPOS),
        "FOODS": list(_TODOS_OS_GRUPOS),
        "HOBBIES": ["dia_da_semana", "preco", "calendario_numerico", "event_name"],
    },
}
