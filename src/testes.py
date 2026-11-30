import pandas as pd


def verificar_tipo_data(df: pd.DataFrame) -> bool:
    """
    Verifica se todos os elementos da coluna data são do tipo datetime

    Args:
        df (pd.DataFrame): Dataframe

    Returns:
        bool: True se todos forem do tipo datetime, False se algum não for do tipo datetime.
    """
    return pd.api.types.is_datetime64_any_dtype(df["date"])


def verificar_ordenacao_por_data(df: pd.DataFrame) -> bool:
    """
    Verifica se os dados estão ordenados por data.

    Args:
        df (pd.DataFrame): Dataframe

    Returns:
        bool: True se estiverem ordenados, False caso contrário.
    """
    return df["date"].is_monotonic_increasing


def verificar_unicidade_por_data(df: pd.DataFrame) -> bool:
    """
    Verifica se cada data é única.

    Args:
        df (pd.DataFrame): Dataframe

    Returns:
        bool: True se as datas forem únicas. False caso contrário.
    """
    return df["date"].is_unique


def verificar_intervalo_data(
    df: pd.DataFrame, data_inicio: str = None, data_fim: str = None
) -> bool:
    """
    Verifica se todas as datas estão no intervalo determinado.
    Se data_inicio ou data_fim não forem fornecidos, o limite correspondente não é aplicado.

    Args:
        df (pd.DataFrame): Dataframe
        data_inicio (str, optional): Data de início. Padrão é None.
        data_fim (str, optional): Data de fim. Padrão é None.

    Returns:
        bool: True se todas as datas estiverem no intervalo. False caso contrário.
    """
    maior_que_inicio = True
    menor_que_fim = True

    if data_inicio is not None:
        maior_que_inicio = (df["date"] >= data_inicio).all()

    if data_fim is not None:
        menor_que_fim = (df["date"] <= data_fim).all()

    return maior_que_inicio & menor_que_fim


def verificar_vazamento(df1: pd.DataFrame, df2: pd.DataFrame) -> bool:
    """
    Verifica se os dois dataframes não compartilham nenhuma data.

    Args:
        df1 (pd.DataFrame): Primeiro dataframe
        df2 (pd.DataFrame): Segundo dataframe

    Returns:
        bool: True se os períodos são disjuntos, ou seja, se NÃO há vazamento.
          False se alguma data aparece nos dois.
    """
    return set(df1["date"]).isdisjoint(df2["date"])


def verificar_consistencia(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    data_inicio1: str = None,
    data_fim1: str = None,
    data_inicio2: str = None,
    data_fim2: str = None,
):
    """
    Verifica se os dados são consistentes, ou seja, se são do tipo correto, ordenados por data,
    com datas únicas, no intervalo determinado e sem vazamentos.
    Se falhar em alguma verificação, avisa qual falhou.
    Se passar em todas as verificações, envia uma mensagem de sucesso.

    Args:
        df1 (pd.DataFrame): Primeiro dataframe
        df2 (pd.DataFrame): Segundo dataframe
        data_inicio1 (str, optional): Data de início do primeiro dataframe. Padrão é None.
        data_fim1 (str, optional): Data de fim do primeiro dataframe. Padrão é None.
        data_inicio2 (str, optional): Data de início do segundo dataframe. Padrão é None.
        data_fim2 (str, optional): Data de fim do segundo dataframe. Padrão é None.
    """
    tudo_ok = True
    if not (verificar_tipo_data(df1) and verificar_tipo_data(df2)):
        print("FALHA: Algum elemento não é do tipo datetime")
        tudo_ok = False

    if not (verificar_ordenacao_por_data(df1) and verificar_ordenacao_por_data(df2)):
        print("FALHA: Os dados não estão ordenados por data")
        tudo_ok = False

    if not (verificar_unicidade_por_data(df1) and verificar_unicidade_por_data(df2)):
        print("FALHA: Existe algum dia com dados repetidos")
        tudo_ok = False

    if not (
        verificar_intervalo_data(df1, data_inicio=data_inicio1, data_fim=data_fim1)
        and verificar_intervalo_data(df2, data_inicio=data_inicio2, data_fim=data_fim2)
    ):
        print("FALHA: Os dados não estão no intervalo correto")
        tudo_ok = False

    if not verificar_vazamento(df1, df2):
        print("FALHA: Há vazamento nos dados")
        tudo_ok = False

    if tudo_ok:
        print(
            "SUCESSO: Os dados estão consistentes (Do tipo correto, ordenados, com datas únicas, no intervalo correto e sem vazamentos)"
        )

def verificar_padronizacao_rede(X, y) -> bool:
    """
    Verifica se a média e o desvio guardados pela MLPTorch vêm só dos dados passados ao fit.

    Args:
        X: Matriz de covariáveis passada ao fit
        y: Alvo passado ao fit

    Returns:
        bool: True se mu/sd do objeto batem com os de X e y. False caso contrário.
    """
    
    import numpy as np
    import src.nets as nets
    
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).ravel()
    m = nets.MLPTorch(epocas=1).fit(X, y)
    
    sd_x = X.std(axis=0)
    sd_x[sd_x == 0] = 1.0
    
    return (
        np.allclose(m.mu_x_, X.mean(axis=0))
        and np.allclose(m.sd_x_, sd_x)
        and np.isclose(m.mu_y_, y.mean())
        and np.isclose(m.sd_y_, y.std())
    )
    
def verificar_fatia_es_rede(X, y, n_es: int = 28) -> bool:
    """
    Verifica se a fatia de early stopping da MLPTorch é a cauda dos dados do fit.

    Args:
        X: Matriz de covariáveis passada ao fit
        y: Alvo passado ao fit
        n_es (int, optional): Tamanho da fatia. Padrão é 28.

    Returns:
        bool: True se a fatia são as últimas n_es linhas e o treino é o resto. False caso contrário.
    """
    
    import numpy as np
    import src.nets as nets
    
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).ravel()

    capturado = {}
    original = nets._treinar
    
    def espiao(rede, 
               X_tr, y_tr, 
               X_es, y_es, 
               *args, **kwargs):
        
        capturado.update(X_tr=X_tr, X_es=X_es, y_es=y_es)
        
        return original(rede, X_tr, y_tr, X_es, y_es, *args, **kwargs)

    nets._treinar = espiao
    
    try:
        m = nets.MLPTorch(epocas=1, n_es=n_es).fit(X, y)
    finally:
        nets._treinar = original  # restaura mesmo se o fit quebrar

    cauda_x = (X[-n_es:] - m.mu_x_) / m.sd_x_
    cauda_y = (y[-n_es:] - m.mu_y_) / m.sd_y_
    return (
        len(capturado["X_es"]) == n_es
        and len(capturado["X_tr"]) + n_es == len(X)
        and np.allclose(capturado["X_es"], cauda_x)
        and np.allclose(capturado["y_es"], cauda_y)
    )
    
def _capturar_y_dos_fits(chamada) -> list:
    """Roda chamada() registrando o y recebido por cada MLPTorch.fit."""
    import numpy as np
    import src.nets as nets
    
    registros = []
    fit_original = nets.MLPTorch.fit
    
    def espiao(self, X, y):
        registros.append(np.asarray(y, dtype=float).ravel())
        return fit_original(self, X, y)
    
    nets.MLPTorch.fit = espiao
    
    try: 
        chamada()
    finally:
        nets.MLPTorch.fit = fit_original
        
    return registros

def verificar_ajuste_final_rede(
    tabela_treino: pd.DataFrame,
    tabela_validacao: pd.DataFrame,
    serie: str = "store_total",
    estrategia: str = "direta",
) -> bool:
    """
    Verifica se o ajuste final da rede usa só dados anteriores a config.DATA_INICIO_VAL.

    Args:
        tabela_treino (pd.DataFrame): Tabela de treino
        tabela_validacao (pd.DataFrame): Tabela de validação
        serie (str, optional): Série prevista. Padrão é 'store_total'.
        estrategia (str, optional): 'direta' ou 'recursiva'. Padrão é 'direta'.

    Returns:
        bool: True se todo y passado ao fit é cauda do y de treino. False caso contrário.
    """
        
    import numpy as np
    import src.config as config
    import src.models as models
    import src.nets as nets
    
    if (tabela_treino["date"] >= config.DATA_INICIO_VAL).any():
        return False
    
    y_ref = tabela_treino[serie].to_numpy(dtype=float)
    registros = _capturar_y_dos_fits(
        lambda: models.prever_modelo(
            serie,
            tabela_treino=tabela_treino,
            tabela_validacao=tabela_validacao,
            modelo=nets.MLPTorch(epocas=1),
            estrategia=estrategia
        )
    )    
    
    return len(registros) > 0 and all(
        len(y) < len(y_ref) and np.allclose(y, y_ref[-len(y):]) for y in registros
    )
    
def verificar_validacao_interna_rede(
    tabela_treino: pd.DataFrame, serie: str = "store_total", n_val_interna: int = 28
) -> bool:
    """
    Verifica se, na validação interna (comparar_estrategias), a rede só ajusta com tabela_treino.iloc[:-n_val_interna].

    Args:
        tabela_treino (pd.DataFrame): Tabela de treino completa
        serie (str, optional): Série avaliada. Padrão é 'store_total'.
        n_val_interna (int, optional): Dias da validação interna. Padrão é 28.

    Returns:
        bool: True se todo y passado ao fit é cauda do treino interno. False caso contrário.
    """
    import numpy as np
    import src.model_checking as mc
    import src.nets as nets

    y_ref = tabela_treino[serie].to_numpy(dtype=float)[:-n_val_interna]
    registros = _capturar_y_dos_fits(
        lambda: mc.comparar_estrategias(
            {"rede": nets.MLPTorch(epocas=1)},
            tabela_treino,
            labels=[serie],
            n_val_interna=n_val_interna,
        )
    )
    return len(registros) > 0 and all(
        len(y) < len(y_ref) and np.allclose(y, y_ref[-len(y):]) for y in registros
    )
    
def verificar_escala_rede(
    tabela_treino: pd.DataFrame, tabela_validacao: pd.DataFrame, serie: str = "store_total"
) -> bool:
    """
    Verifica se o predict da rede devolve valores na ordem de grandeza da venda.

    Args:
        tabela_treino (pd.DataFrame): Tabela de treino
        tabela_validacao (pd.DataFrame): Tabela de validação
        serie (str, optional): Série prevista. Padrão é 'store_total'.

    Returns:
        bool: True se as previsões são finitas e na escala da venda. False caso contrário.
    """
    import numpy as np
    import src.models as models
    import src.nets as nets

    y_pred = models.prever_modelo(
        serie,
        tabela_treino=tabela_treino,
        tabela_validacao=tabela_validacao,
        modelo=nets.MLPTorch(epocas=5),
        estrategia="recursiva",  # 1 fit só: rápido
    )
    media = float(tabela_treino[serie].mean())
    return bool(np.all(np.isfinite(y_pred)) and 0.1 * media < np.mean(y_pred) < 10 * media)


def verificar_rede(
    tabela_treino: pd.DataFrame, tabela_validacao: pd.DataFrame, serie: str = "store_total"
) -> bool:
    """
    Roda todas as verificações anti-vazamento da rede e avisa qual falhou.

    Args:
        tabela_treino (pd.DataFrame): Tabela de treino
        tabela_validacao (pd.DataFrame): Tabela de validação
        serie (str, optional): Série usada nas verificações. Padrão é 'store_total'.

    Returns:
        bool: True se todas passarem. False caso contrário.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    X, y = rng.random((100, 5)), rng.random(100)

    checagens = {
        "mu/sd não vêm só dos dados do fit": lambda: verificar_padronizacao_rede(X, y),
        "fatia de early stopping não é a cauda": lambda: verificar_fatia_es_rede(X, y),
        "ajuste final viu dados de validação": lambda: verificar_ajuste_final_rede(
            tabela_treino, tabela_validacao, serie
        ),
        "validação interna viu os últimos 28 dias": lambda: verificar_validacao_interna_rede(
            tabela_treino, serie
        ),
        "predict fora da escala de venda": lambda: verificar_escala_rede(
            tabela_treino, tabela_validacao, serie
        ),
    }

    tudo_ok = True
    for falha, checar in checagens.items():
        if not checar():
            print(f"FALHA: {falha}")
            tudo_ok = False

    if tudo_ok:
        print("SUCESSO: a rede não vaza dados de validação")
    return tudo_ok


def verificar_janelas_lstm(n_obs: int = 50, n_features: int = 5, L: int = 14) -> bool:
    """Verifica shapes e alinhamento de montar_janelas(X, y, L) sem cruzar a origem."""
    import numpy as np
    import src.nets as nets

    rng = np.random.default_rng(0)
    X_tr = rng.random((n_obs, n_features), dtype=np.float32)
    y_tr = np.arange(n_obs, dtype=np.float32)

    Xj, yj = nets.montar_janelas(X_tr, y_tr, L=L)
    esperado_n = n_obs - L + 1

    return (
        Xj.shape == (esperado_n, L, n_features)
        and yj.shape == (esperado_n,)
        and np.allclose(Xj[0], X_tr[:L])
        and np.allclose(Xj[-1], X_tr[-L:])
        and np.allclose(yj, y_tr[L - 1 :])
    )


def verificar_lstm_recursivo_seq(
    tabela_treino: pd.DataFrame,
    tabela_validacao: pd.DataFrame,
    serie: str = "HOBBIES",
    L: int = 14,
    modelo_cls: type | None = None,
) -> bool:
    """Verifica estimador sequencial (LSTM/GRU/RNN/Transformer) e prever_recursivo_seq sem y_val."""
    import numpy as np
    from sklearn.base import clone
    import src.config as config
    import src.models as models
    import src.nets as nets

    cls = nets.LSTMTorch if modelo_cls is None else modelo_cls
    base = cls(neuronios=16, camadas=1, epocas=2, paciencia=2, janela=L, seed=0)
    clonado = clone(base)
    if clonado.get_params() != base.get_params():
        return False

    registros = []
    fit_original = nets.LSTMTorch.fit

    def espiao(self, X, y):
        registros.append((X.shape, np.asarray(y, dtype=float).ravel()))
        return fit_original(self, X, y)

    nets.LSTMTorch.fit = espiao
    try:
        # Remove todas as colunas-alvo da validação para provar que y_val nunca é recebido
        val_sem_y = tabela_validacao.drop(columns=[c for c in config.SERIES if c in tabela_validacao.columns])
        y_pred = models.prever_recursivo_seq(
            serie,
            base,
            L=L,
            n=28,
            tabela_treino=tabela_treino,
            tabela_validacao=val_sem_y,
        )
    finally:
        nets.LSTMTorch.fit = fit_original

    y_ref = tabela_treino[serie].to_numpy(dtype=float)[L:]
    media = float(tabela_treino[serie].mean())
    shape_ok = (
        len(registros) == 1
        and registros[0][0][0] == len(y_ref)
        and registros[0][0][1] == L
        and np.allclose(registros[0][1], y_ref)
    )
    escala_ok = (
        len(y_pred) == 28
        and bool(np.all(np.isfinite(y_pred)))
        and 0.1 * media < float(np.mean(y_pred)) < 10 * media
    )
    return shape_ok and escala_ok


def verificar_lstm(
    tabela_treino: pd.DataFrame,
    tabela_validacao: pd.DataFrame,
    serie: str = "HOBBIES",
) -> bool:
    """Roda as verificações de montar_janelas, modelos sequenciais e prever_recursivo_seq."""
    import src.nets as nets

    checagens = {
        "montar_janelas com shape ou alinhamento incorreto": verificar_janelas_lstm,
        "LSTMTorch ou prever_recursivo_seq falhou/vazou y_val": lambda: verificar_lstm_recursivo_seq(
            tabela_treino, tabela_validacao, serie=serie, modelo_cls=nets.LSTMTorch
        ),
        "GRUTorch ou prever_recursivo_seq falhou/vazou y_val": lambda: verificar_lstm_recursivo_seq(
            tabela_treino, tabela_validacao, serie=serie, modelo_cls=nets.GRUTorch
        ),
        "TransformerTorch ou prever_recursivo_seq falhou/vazou y_val": lambda: verificar_lstm_recursivo_seq(
            tabela_treino, tabela_validacao, serie=serie, modelo_cls=nets.TransformerTorch
        ),
    }
    tudo_ok = True
    for falha, checar in checagens.items():
        if not checar():
            print(f"FALHA: {falha}")
            tudo_ok = False
    if tudo_ok:
        print("SUCESSO: montar_janelas, modelos sequenciais e prever_recursivo_seq validados sem vazamento")
    return tudo_ok


def verificar_residuos(
    tabela_treino: pd.DataFrame,
    tabela_validacao: pd.DataFrame,
    val_data: pd.DataFrame,
    serie: str = "HOBBIES",
    caminho_prev: str = "previsoes_validacao.csv",
) -> bool:
    """Verifica o cálculo de resíduos in-sample e de validação para todos os modelos sem vazamento."""
    import numpy as np
    import pandas as pd
    import src.config as config
    import src.model_checking as mc

    esperados = {
        "media",
        "naive",
        "naive_sazonal",
        "drift",
        "sarima",
        "sarimax",
        "linear",
        "arvore",
        "boosting",
        "rede",
    }

    # Remove colunas-alvo da validação para provar que o cálculo in-sample não lê y_val
    val_sem_y = tabela_validacao.drop(
        columns=[c for c in config.SERIES if c in tabela_validacao.columns]
    )
    res_tr = mc.calcular_residuos_treino(
        serie=serie,
        tabela_treino=tabela_treino,
        tabela_validacao=val_sem_y,
        sarima_dict=config.SARIMA_DICT,
        linear_dict=config.LINEAR_DICT,
        sarimax_dict=config.SARIMAX_DICT,
        arvore_dict=config.ARVORE_DICT,
        boosting_dict=config.BOOSTING_DICT,
        rede_dict=config.REDE_DICT,
        covariaveis_dict=config.COVARIAVEIS_DICT,
    )
    if set(res_tr.keys()) != esperados:
        print(f"FALHA: modelos in-sample inesperados: {set(res_tr.keys())}")
        return False

    for nome, s_res in res_tr.items():
        arr = np.asarray(s_res, dtype=float)
        if len(arr) < 100 or not np.all(np.isfinite(arr)):
            print(f"FALHA: resíduos in-sample inválidos em {nome}")
            return False

    df_prev = pd.read_csv(caminho_prev)
    res_val = mc.calcular_residuos_validacao(df_prev, val_data, [serie]).get(serie, {})
    if set(res_val.keys()) != esperados:
        print(f"FALHA: modelos na validação inesperados: {set(res_val.keys())}")
        return False

    for nome, s_res in res_val.items():
        arr = np.asarray(s_res, dtype=float)
        if len(arr) != len(val_data) or not np.all(np.isfinite(arr)):
            print(f"FALHA: resíduos de validação inválidos em {nome}")
            return False

    print("SUCESSO: análise de resíduos validada para todos os modelos sem vazamento")
    return True