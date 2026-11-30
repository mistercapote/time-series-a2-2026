import warnings
import numpy as np
import pandas as pd
import pmdarima as pm
import src.metrics as metrics
import src.config as config
import src.features as features
import src.models as models
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import EstimationWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

def KPSS(serie: pd.Series, alpha: float = 0.05) -> pd.DataFrame:
    """Executa o teste KPSS (regression='c', nlags='auto') e retorna um DataFrame resumo."""
    res = kpss(serie, regression="c", nlags="auto", result_object=True)
    estacionaria = res.pvalue >= alpha

    return pd.DataFrame(
        [
            {
                "estatistica_kpss": res.statistic,
                "p_valor": res.pvalue,
                "alpha": alpha,
                "nlags": res.lags,
                "estacionaria": estacionaria
            }
        ]
    )

def ljungbox_sarima(
    residuos: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    alpha: float = 0.05
) -> pd.DataFrame:
    """Aplica Ljung-Box nos resíduos do SARIMA com lags=[7, 14, 21, 28] e model_df ajustado."""
    p, _, q = order
    P, _, Q, _ = seasonal_order
    model_df = p + q + P + Q

    lags = [7, 14, 21, 28]

    df = acorr_ljungbox(
        residuos,
        lags=lags,
        model_df=model_df,
        return_df=True,
    )
    df["alpha"] = alpha
    df["sem_autocorrelacao"] = df["lb_pvalue"] >= alpha
    return df

def comparar_sarima(
    modelos: list[tuple[tuple, tuple]],
    train_data: pd.DataFrame,
    val_data: pd.DataFrame | None = None,
    labels: list[str] | None = None,
    maxiter: int = 200,
) -> pd.DataFrame:
    """
    Compara AIC e BIC no conjunto de treino para ordens candidatas do SARIMA.

    Args:
        modelos (list[tuple[tuple, tuple]]): Lista com os parâmetros de cada modelo.
        train_data (pd.DataFrame): Dados de treino.
        val_data (pd.DataFrame | None, optional): Mantido apenas por compatibilidade.
        labels (list[str] | None): Lista com os nomes das colunas.
        maxiter (int, optional): Número máximo de iterações da otimização. Defaults to 200.

    Returns:
        pd.DataFrame: Tabela com AIC e BIC calculados no treino.
    """
    resultados_grid = []
    for label in labels:
        y_tr = train_data[label]

        for order, s_order in modelos:
            mod = SARIMAX(y_tr, order=order, seasonal_order=s_order)
            fit = mod.fit(disp=False, maxiter=maxiter)

            resultados_grid.append({
                "Série": label,
                "Ordem SARIMA": f"{order} x {s_order}",
                "AIC": round(fit.aic, 1),
                "BIC": round(fit.bic, 1),
            })

    return pd.DataFrame(resultados_grid)


def comparar_sarimax(
    modelos: list[tuple[tuple, tuple]],
    tabela_treino: pd.DataFrame,
    labels: list[str],
    maxiter: int = 500,
) -> pd.DataFrame:
    """Compara AIC e BIC entre ordens candidatas do SARIMAX com covariáveis em cada série."""
    resultados_grid = []
    for label in labels:
        X_tr, y_tr, _, _, _ = models._obter_dados_serie(
            label, tabela_treino=tabela_treino, tabela_validacao=tabela_treino.iloc[-28:]
        )
        scaler = StandardScaler()
        X_tr_norm = pd.DataFrame(
            scaler.fit_transform(X_tr), columns=X_tr.columns, index=X_tr.index
        )
        for order, s_order in modelos:
            mod = SARIMAX(
                y_tr,
                exog=X_tr_norm,
                order=order,
                seasonal_order=s_order,
                mle_regression=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", EstimationWarning)
                fit = mod.fit(disp=False, maxiter=maxiter, method="powell")
            resultados_grid.append({
                "Série": label,
                "Ordem SARIMAX": f"{order} x {s_order}",
                "AIC": round(fit.aic, 1),
                "BIC": round(fit.bic, 1),
            })

    return pd.DataFrame(resultados_grid)

def grid_search_sarimax(
    tabela_treino: pd.DataFrame,
    labels: list[str],
    p_values: tuple = (0,0),
    d: int = 0,
    q_values: tuple = (0,0),
    P_values: tuple = (0,0),
    D: int = 0,
    Q_values: tuple = (0,0),
    m: int = None
) -> dict:
    """Encontra as melhores ordens para o SARIMAX usando grid search"""
    # Se colocar um valor para o periodo de sazonalidade então é sazonal
    if m is not None:
        seasonal = True

    resultados_grid = {}
    for label in labels:
        X_tr, y_tr, _, _, _ = models._obter_dados_serie(
            label, tabela_treino=tabela_treino, tabela_validacao=tabela_treino.iloc[-28:]
        )
        scaler = StandardScaler()
        X_tr_norm = pd.DataFrame(
            scaler.fit_transform(X_tr), columns=X_tr.columns, index=X_tr.index
        )
        modelo_auto = pm.auto_arima(
                    y=y_tr,              
                    exog=X_tr_norm,           
                    start_p=p_values[0], max_p=p_values[1],     
                    start_q=q_values[0], max_q=q_values[1],     
                    d=d,                    
                    seasonal=seasonal,          
                    m=m,                    
                    start_P=P_values[0], max_P=P_values[1],    
                    start_Q=Q_values[0], max_Q=Q_values[1],     
                    D=D,                    
                    trace=True,             
                    error_action='ignore',  
                    suppress_warnings=True, 
                    stepwise=True
        )
        resultados_grid[label] = modelo_auto

    return resultados_grid

def comparar_previsoes(modelos: dict, train_data: pd.DataFrame, datas_val: pd.Series, labels: list[str]) -> list[dict]:
    """
    Calcula a previsão de cada modelo e coloca tudo em uma tabela.

    Args:
        modelos (dict): Dicionário com os modelos.
        train_data (pd.DataFrame): Dados de treino.
        datas_val (pd.Series): Datas de cada valor previsto.
        labels (list[str]): Lista com os nomes das colunas.

    Returns:
        list[dict]: Tabela com as previsões.
    """
    registros = []
    n_val = len(datas_val)

    for label in labels:
        y_train = train_data[label]
        for modelo_nome, func_modelo in modelos.items():
            y_pred = func_modelo(y_train, n_val)
            for data_obs, pred in zip(datas_val, y_pred):
                registros.append({
                    "date": data_obs,
                    "series": label,
                    "modelo": modelo_nome,
                    "yhat": float(pred),
                })

    return registros

def comparar_metricas(
    modelos: dict,
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    labels: list[str],
    registros: list[dict] | None = None,
) -> list[dict]:
    """
    Compara métricas entre modelos.

    Args:
        modelos (dict): Dicionário com os modelos.
        train_data (pd.DataFrame): Dados de treino.
        val_data (pd.DataFrame): Dados de validação.
        labels (list[str]): Lista com os nomes das colunas.
        registros (list[dict] | None, optional): Previsões já geradas por
            `comparar_previsoes`, evitando reajustar os modelos. Defaults to None.

    Returns:
        list[dict]: Tabela com as métricas.
    """
    resultados = []
    n_val = len(val_data)
    df_registros = pd.DataFrame(registros) if registros is not None else None

    for label in labels:
        y_train = train_data[label]
        y_val = val_data[label].values

        for nome_modelo, func_modelo in modelos.items():
            if df_registros is not None:
                filtro = (df_registros["series"] == label) & (
                    df_registros["modelo"] == nome_modelo
                )
                y_pred = df_registros.loc[filtro, "yhat"].to_numpy()
            else:
                # Gera a previsão out-of-sample na janela de validação
                y_pred = func_modelo(y_train, n_val)

            # Cálculo das métricas
            val_mae = metrics.mae(y_val, y_pred)
            val_rmse = metrics.rmse(y_val, y_pred)
            val_mase = metrics.mase(y_train, y_val, y_pred, m=7)

            resultados.append({
                "series": label,
                "modelo": nome_modelo,
                "mae": val_mae,
                "rmse": val_rmse,
                "mase": val_mase,
            })

    return resultados


def comparar_estrategias(
    candidatos: dict[str, object] | object,
    tabela_treino: pd.DataFrame,
    labels: list[str],
    n_val_interna: int = 28,
    incluir_referencias: bool = False,
    sarima_dict: dict | None = None,
    estrategias: tuple[str, ...] = ("direta", "recursiva"),
    **kwargs,
) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    """Compara as estratégias 'direta' e 'recursiva' para qualquer modelo na validação interna (até 2016-03-27)."""
    if not isinstance(candidatos, dict):
        candidatos = {candidatos.__class__.__name__.lower(): candidatos}

    tab_tr_int = tabela_treino.iloc[:-n_val_interna].reset_index(drop=True)
    tab_val_int = tabela_treino.iloc[-n_val_interna:].reset_index(drop=True)

    linhas = []
    for label in labels:
        y_tr_int = tab_tr_int[label]
        y_val_int = tab_val_int[label].values

        if incluir_referencias:
            refs = {
                "media": models.mean(y_tr_int, n=n_val_interna),
                "naive": models.naive(y_tr_int, n=n_val_interna),
                "naive_sazonal": models.naive_sazonal(y_tr_int, m=7, n=n_val_interna),
                "drift": models.drift(y_tr_int, n=n_val_interna),
            }
            if sarima_dict is not None and label in sarima_dict:
                refs["sarima"] = models.sarima(
                    y_tr_int,
                    order=sarima_dict[label][0],
                    seasonal_order=sarima_dict[label][1],
                    n=n_val_interna,
                )
            for nome_ref, y_pred_ref in refs.items():
                linhas.append({
                    "series": label,
                    "candidato": nome_ref,
                    "estrategia": "referencia",
                    "mae": metrics.mae(y_val_int, y_pred_ref),
                    "rmse": metrics.rmse(y_val_int, y_pred_ref),
                    "mase": metrics.mase(y_tr_int, y_val_int, y_pred_ref, m=7),
                })

        for estrategia in estrategias:
            for nome_cand, estimador in candidatos.items():
                y_pred = models.prever_modelo(
                    label,
                    n=n_val_interna,
                    tabela_treino=tab_tr_int,
                    tabela_validacao=tab_val_int,
                    modelo=estimador,
                    estrategia=estrategia,
                    **kwargs,
                )
                linhas.append({
                    "series": label,
                    "candidato": nome_cand,
                    "estrategia": estrategia,
                    "mae": metrics.mae(y_val_int, y_pred),
                    "rmse": metrics.rmse(y_val_int, y_pred),
                    "mase": metrics.mase(y_tr_int, y_val_int, y_pred, m=7),
                })

    df_busca = pd.DataFrame(linhas)
    df_modelos = df_busca[df_busca["estrategia"].isin(("direta", "recursiva", "recursiva_seq"))]
    melhores = df_modelos.sort_values("mase").groupby("series", as_index=False).first()
    melhores_dict = {
        row["series"]: (row["candidato"], row["estrategia"])
        for _, row in melhores.iterrows()
    }
    return df_busca, melhores_dict


def selecionar_linear(
    tabela_treino: pd.DataFrame,
    labels: list[str],
    alphas: tuple[float, ...] = (1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0),
    n_val_interna: int = 28,
) -> tuple[pd.DataFrame, dict[str, tuple[str, float | None, str]]]:
    """Seleciona tipo ('padrao', 'ridge', 'lasso'), alpha e estratégia usando comparar_estrategias."""
    candidatos = {"padrao": models.criar_modelo_linear("padrao", None)}
    meta = {"padrao": ("padrao", None)}
    for tipo in ("ridge", "lasso"):
        for a in alphas:
            chave = f"{tipo}_{float(a)}"
            candidatos[chave] = models.criar_modelo_linear(tipo, float(a))
            meta[chave] = (tipo, float(a))

    df_busca, melhores_dict = comparar_estrategias(
        candidatos, tabela_treino, labels, n_val_interna=n_val_interna
    )
    df_busca["tipo"] = df_busca["candidato"].map(lambda c: meta[c][0])
    df_busca["alpha"] = df_busca["candidato"].map(lambda c: meta[c][1])
    df_busca = df_busca[["series", "tipo", "alpha", "estrategia", "mae", "rmse", "mase"]]

    linear_dict = {
        serie: (meta[cand][0], meta[cand][1], estr)
        for serie, (cand, estr) in melhores_dict.items()
    }
    return df_busca, linear_dict



def selecionar_arvore(
    tabela_treino: pd.DataFrame,
    labels: list[str],
    max_depths: tuple[int | None, ...] = (3, 5, 10, None),
    min_samples_leafs: tuple[int, ...] = (1, 5, 10),
    n_estimators_tuple: tuple[int, ...] = (50, 100),
    n_val_interna: int = 28,
) -> tuple[pd.DataFrame, dict[str, tuple[str, int | None, int, int, str]]]:
    """Seleciona tipo ('arvore', 'rf'), hiperparâmetros e estratégia usando comparar_estrategias."""
    candidatos = {}
    meta = {}

    for d in max_depths:
        for leaf in min_samples_leafs:
            # Árvore de decisão simples (n_estimators fixo em 100 apenas para manter a tupla padrão)
            chave_dt = f"arvore_d{d}_l{leaf}"
            candidatos[chave_dt] = models.criar_modelo_arvore(
                tipo="arvore", max_depth=d, min_samples_leaf=leaf, n_estimators=100
            )
            meta[chave_dt] = ("arvore", d, int(leaf), 100)

            # Random Forest
            for n_est in n_estimators_tuple:
                chave_rf = f"rf_d{d}_l{leaf}_n{n_est}"
                candidatos[chave_rf] = models.criar_modelo_arvore(
                    tipo="rf", max_depth=d, min_samples_leaf=leaf, n_estimators=int(n_est)
                )
                meta[chave_rf] = ("rf", d, int(leaf), int(n_est))

    df_busca, melhores_dict = comparar_estrategias(
        candidatos, tabela_treino, labels, n_val_interna=n_val_interna
    )
    df_busca["tipo"] = df_busca["candidato"].map(lambda c: meta[c][0])
    df_busca["max_depth"] = df_busca["candidato"].map(lambda c: meta[c][1])
    df_busca["min_samples_leaf"] = df_busca["candidato"].map(lambda c: meta[c][2])
    df_busca["n_estimators"] = df_busca["candidato"].map(lambda c: meta[c][3])
    df_busca = df_busca[
        ["series", "tipo", "max_depth", "min_samples_leaf", "n_estimators", "estrategia", "mae", "rmse", "mase"]
    ]

    arvore_dict = {
        serie: (meta[cand][0], meta[cand][1], meta[cand][2], meta[cand][3], estr)
        for serie, (cand, estr) in melhores_dict.items()
    }
    return df_busca, arvore_dict


def selecionar_boosting(
    tabela_treino: pd.DataFrame,
    labels: list[str],
    tipos: tuple[str, ...] = ("gbr", "hist", "ada"),
    n_estimators_tuple: tuple[int, ...] = (50, 100),
    learning_rates: tuple[float, ...] = (0.05, 0.1),
    max_depths: tuple[int | None, ...] = (3, 5),
    n_val_interna: int = 28,
) -> tuple[pd.DataFrame, dict[str, tuple[str, int, float, int | None, str]]]:
    """Seleciona tipo ('gbr', 'hist', 'ada'), hiperparâmetros e estratégia usando comparar_estrategias."""
    candidatos = {}
    meta = {}

    for tipo in tipos:
        for n_est in n_estimators_tuple:
            for lr in learning_rates:
                if tipo == "ada":
                    chave = f"{tipo}_n{n_est}_lr{lr}"
                    candidatos[chave] = models.criar_modelo_boosting(
                        tipo=tipo, n_estimators=int(n_est), learning_rate=float(lr), max_depth=None
                    )
                    meta[chave] = (tipo, int(n_est), float(lr), None)
                else:
                    for d in max_depths:
                        chave = f"{tipo}_n{n_est}_lr{lr}_d{d}"
                        candidatos[chave] = models.criar_modelo_boosting(
                            tipo=tipo, n_estimators=int(n_est), learning_rate=float(lr), max_depth=d
                        )
                        meta[chave] = (tipo, int(n_est), float(lr), d)

    df_busca, melhores_dict = comparar_estrategias(
        candidatos, tabela_treino, labels, n_val_interna=n_val_interna
    )
    df_busca["tipo"] = df_busca["candidato"].map(lambda c: meta[c][0])
    df_busca["n_estimators"] = df_busca["candidato"].map(lambda c: meta[c][1])
    df_busca["learning_rate"] = df_busca["candidato"].map(lambda c: meta[c][2])
    df_busca["max_depth"] = df_busca["candidato"].map(lambda c: meta[c][3])
    df_busca = df_busca[
        ["series", "tipo", "n_estimators", "learning_rate", "max_depth", "estrategia", "mae", "rmse", "mase"]
    ]

    boosting_dict = {
        serie: (meta[cand][0], meta[cand][1], meta[cand][2], meta[cand][3], estr)
        for serie, (cand, estr) in melhores_dict.items()
    }
    return df_busca, boosting_dict

def selecionar_rede(
    tabela_treino: pd.DataFrame,
    labels: list[str],
    neuronios_tuple: tuple[int, ...] = (16, 64),
    lrs: tuple[float, ...] = (1e-3, 1e-2),
    weight_decays: tuple[float, ...] = (0.0, 1e-3),
    seq_weight_decays: tuple[float, ...] = (0.0,),
    camadas: int | None = None,
    estrategias: tuple[str, ...] = ("recursiva",),
    n_val_interna: int = 28,
    tipo: str | None = None,
    tipos: tuple[str, ...] = ("mlp", "lstm", "gru", "transformer"),
    janelas: tuple[int, ...] = (14, 28),
) -> tuple[pd.DataFrame, dict[str, tuple]]:
    """Seleciona arquitetura ('mlp', 'lstm', 'gru', 'rnn', 'transformer') e hiperparâmetros na validação interna.

    Por padrão busca só na estratégia recursiva, devido ao alto custo computacional da estratégia direta.
    """
    tipos_busca = (tipo.lower(),) if tipo is not None else tuple(t.lower() for t in tipos)
    candidatos = {}
    meta = {}

    for t in tipos_busca:
        if t == "mlp":
            cam = 2 if camadas is None else int(camadas)
            for neur in neuronios_tuple:
                for lr in lrs:
                    for wd in weight_decays:
                        chave = f"mlp_n{neur}_lr{lr}_wd{wd}"
                        candidatos[chave] = models.criar_modelo_rede(
                            tipo="mlp", neuronios=neur, camadas=cam, lr=lr, weight_decay=wd
                        )
                        meta[chave] = ("mlp", int(neur), cam, float(lr), float(wd), None)
        elif t in ("lstm", "gru", "rnn", "transformer"):
            cam = 1 if camadas is None else int(camadas)
            wds_seq = weight_decays if tipo is not None else seq_weight_decays
            for L in janelas:
                for neur in neuronios_tuple:
                    for lr in lrs:
                        for wd in wds_seq:
                            chave = f"{t}_L{L}_n{neur}_lr{lr}_wd{wd}"
                            candidatos[chave] = models.criar_modelo_rede(
                                tipo=t,
                                neuronios=neur,
                                camadas=cam,
                                lr=lr,
                                weight_decay=wd,
                                janela=int(L),
                            )
                            meta[chave] = (t, int(neur), cam, float(lr), float(wd), int(L))
        else:
            raise ValueError(
                f"Tipo de rede inválido: '{t}'. Use 'mlp', 'lstm', 'gru', 'rnn' ou 'transformer'."
            )

    df_busca, melhores_dict = comparar_estrategias(
        candidatos, tabela_treino, labels, n_val_interna=n_val_interna, estrategias=estrategias
    )

    colunas_meta = ("tipo", "neuronios", "camadas", "lr", "weight_decay", "janela")
    for idx, col in enumerate(colunas_meta):
        df_busca[col] = df_busca["candidato"].map(lambda c, i=idx: meta[c][i])

    colunas = ["series", *colunas_meta, "estrategia", "mae", "rmse", "mase"]
    df_busca = df_busca[colunas]

    rede_dict = {
        serie: (*meta[cand], estr)
        for serie, (cand, estr) in melhores_dict.items()
    }

    return df_busca, rede_dict


def selecionar_lstm(
    tabela_treino: pd.DataFrame,
    labels: list[str],
    janelas: tuple[int, ...] = (14, 28),
    neuronios_tuple: tuple[int, ...] = (16, 32),
    lrs: tuple[float, ...] = (1e-3, 1e-2),
    weight_decays: tuple[float, ...] = (0.0,),
    camadas: int = 1,
    n_val_interna: int = 28,
) -> tuple[pd.DataFrame, dict[str, tuple[str, int, int, float, float, int, str]]]:
    """Seleciona janela L, estado oculto (neuronios) e lr da LSTM na validação interna."""
    return selecionar_rede(
        tabela_treino=tabela_treino,
        labels=labels,
        neuronios_tuple=neuronios_tuple,
        lrs=lrs,
        weight_decays=weight_decays,
        camadas=camadas,
        estrategias=("recursiva",),
        n_val_interna=n_val_interna,
        tipo="lstm",
        janelas=janelas,
    )


def construir_modelos_backtest(
    sarima_dict: dict,
    linear_dict: dict[str, tuple[str, float | None, str]],
    sarimax_dict: dict | None = None,
    arvore_dict: dict[str, tuple | dict] | None = None,
    boosting_dict: dict[str, tuple | dict] | None = None,
    rede_dict: dict[str, tuple] | None = None,
    covariaveis_dict: dict[str, dict[str, list[str]]] | None = None,
) -> dict:
    """Retorna `{nome: f(tab_tr, tab_val) -> func(s, h)}` usando `models.construir_modelos`."""
    nomes = list(
        models.construir_modelos(
            None,
            None,
            sarima_dict=sarima_dict,
            linear_dict=linear_dict,
            sarimax_dict=sarimax_dict,
            arvore_dict=arvore_dict,
            boosting_dict=boosting_dict,
            rede_dict=rede_dict,
        ).keys()
    )
    return {
        nome: (
            lambda tr, val, nm=nome: models.construir_modelos(
                tr,
                val,
                sarima_dict=sarima_dict,
                linear_dict=linear_dict,
                sarimax_dict=sarimax_dict,
                arvore_dict=arvore_dict,
                boosting_dict=boosting_dict,
                rede_dict=rede_dict,
                covariaveis_dict=covariaveis_dict,
            )[nm]
        )
        for nome in nomes
    }


def backtest_modelo(
    construir_modelo,
    tabela_treino: pd.DataFrame,
    labels: list[str],
    k: int = 10,
    n_janela: int = 28,
) -> pd.DataFrame:
    """Executa backtest expansivo nas últimas `k` janelas consecutivas de tamanho `n_janela`.

    `construir_modelo(tab_tr, tab_val)` retorna uma função `func(s, h)` vinculada ao fold.
    Reserva as últimas `k * n_janela` observações de `tabela_treino` para avaliação em `k`
    janelas de `n_janela` dias, começando com todo o restante como treino e incorporando
    cada janela avaliada ao treino antes de avançar para a próxima.
    """
    inicio_base = len(tabela_treino) - k * n_janela
    linhas = []

    for j in range(k):
        corte = inicio_base + j * n_janela
        fim = corte + n_janela
        tab_tr = tabela_treino.iloc[:corte].reset_index(drop=True)
        tab_val = tabela_treino.iloc[corte:fim].reset_index(drop=True)
        func_modelo = construir_modelo(tab_tr, tab_val)

        for label in labels:
            y_tr = tab_tr[label]
            y_val = tab_val[label].to_numpy()
            y_pred = np.asarray(func_modelo(y_tr, n_janela), dtype=float)

            linhas.append(
                {
                    "series": label,
                    "mae": metrics.mae(y_val, y_pred),
                    "rmse": metrics.rmse(y_val, y_pred),
                    "mase": metrics.mase(y_tr, y_val, y_pred, m=7),
                }
            )

    df = pd.DataFrame(linhas)
    return df.groupby("series", sort=False, as_index=False)[["mae", "rmse", "mase"]].mean()


def comparar_backtest(
    modelos: dict,
    tabela_treino: pd.DataFrame,
    labels: list[str],
    k: int = 10,
    n_janela: int = 28,
) -> pd.DataFrame:
    """Avalia via backtest todos os modelos de `{nome: f(tab_tr, tab_val) -> func(s, h)}` nas séries."""
    tabelas = []

    for nome_modelo, construir_modelo in modelos.items():
        df_mod = backtest_modelo(construir_modelo, tabela_treino, labels, k=k, n_janela=n_janela)
        df_mod.insert(0, "modelo", nome_modelo)
        tabelas.append(df_mod)

    return pd.concat(tabelas, ignore_index=True)

def selecionar_covariaveis(
    construir_modelo,
    tabela_treino: pd.DataFrame,
    labels: list[str],
    grupos: dict[str, list[str]] | None = None,
    base: tuple[str, ...] = (),
    k: int = 6,
    n_janela: int = 28,
    tol: float = config.TOL_SELECAO_COVARIAVEIS,
    incluir_todas: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Escolhe, por série, os grupos de covariáveis por stepwise para frente no backtest.

    `construir_modelo(tab_tr, tab_val, excluir)` devolve `func(s, h)` já vinculada ao
    fold e ao conjunto de colunas (`excluir` segue `features.colunas_do_modelo`).

    Cada série começa nos grupos de `base` (vazio: só o lag do y) e, a cada passo,
    testa acrescentar cada grupo restante. Entra o grupo que mais reduz o MASE médio
    das `k` janelas do backtest expansivo dentro de `tabela_treino` (até 2016-03-27);
    o processo para quando nenhum grupo reduz o MASE em mais que `tol`. A validação
    (2016-03-28 a 2016-04-24) não participa. Com `incluir_todas`, a tabela traz
    também o conjunto completo, como referência.

    Returns:
        tuple[pd.DataFrame, dict[str, list[str]]]: Todas as avaliações e os grupos
        escolhidos por série.
    """
    if grupos is None:
        grupos = features.grupos_de_covariaveis(tabela_treino)

    linhas = []

    for label in labels:
        cache = {}

        def avaliar(conjunto: list[str]) -> dict:
            chave = frozenset(conjunto)
            if chave not in cache:
                excluir = features.excluir_fora_de(list(conjunto), grupos)
                df = backtest_modelo(
                    lambda tr, val, exc=excluir: construir_modelo(tr, val, exc),
                    tabela_treino,
                    [label],
                    k=k,
                    n_janela=n_janela,
                )
                cache[chave] = {
                    "n_colunas": len(features.colunas_do_modelo(tabela_treino, label, excluir)),
                    **df.iloc[0][["mae", "rmse", "mase"]].astype(float).to_dict(),
                }
            return cache[chave]

        def registrar(passo, testado, conjunto, res, aceito):
            ordenados = [g for g in grupos if g in conjunto]
            linhas.append({
                "series": label,
                "passo": passo,
                "grupo_testado": testado,
                "grupos": "+".join(ordenados) if ordenados else "(nenhum)",
                **res,
                "aceito": aceito,
            })
            if verbose:
                marca = "*" if aceito else " "
                print(f"{marca} {label:12s} passo {passo} {testado:22s} mase={res['mase']:.4f}")

        atual = list(base)
        res_atual = avaliar(atual)
        registrar(0, "(base)", atual, res_atual, True)

        passo = 1
        restantes = [g for g in grupos if g not in atual]
        while restantes:
            candidatos = {g: avaliar(atual + [g]) for g in restantes}
            melhor = min(candidatos, key=lambda g: candidatos[g]["mase"])
            aceito = candidatos[melhor]["mase"] < res_atual["mase"] - tol

            for g, res in candidatos.items():
                registrar(passo, g, atual + [g], res, aceito and g == melhor)

            if not aceito:
                break

            atual.append(melhor)
            res_atual = candidatos[melhor]
            restantes.remove(melhor)
            passo += 1

        if incluir_todas:
            registrar(-1, "(todas)", list(grupos), avaliar(list(grupos)), False)

    df = pd.DataFrame(linhas)
    if incluir_todas:
        df = aplicar_regra_conjunto_completo(df, tol)

    escolhidos_por_serie = {}
    for label in labels:
        final = df[(df["series"] == label) & df["aceito"]].iloc[-1]
        escolhidos_por_serie[label] = [] if final["grupos"] == "(nenhum)" else final["grupos"].split("+")

    return df, escolhidos_por_serie


def aplicar_regra_conjunto_completo(
    df: pd.DataFrame, tol: float = config.TOL_SELECAO_COVARIAVEIS
) -> pd.DataFrame:
    """Deixa o conjunto completo concorrer com o fim do stepwise, série a série.

    O stepwise para frente é guloso: pode parar porque nenhum grupo sozinho reduz o
    MASE em mais que `tol`, embora vários juntos reduzam. Por isso, se a linha
    '(todas)' tiver MASE menor que o do último passo aceito por mais que `tol`, ela
    passa a ser a escolha (aceito=True); senão, fica o resultado do stepwise.
    Recebe e devolve a tabela de `selecionar_covariaveis`.
    """
    df = df.copy()
    for label in df["series"].unique():
        da_serie = df["series"] == label
        linha_todas = df.index[da_serie & (df["passo"] == -1)]
        if len(linha_todas) == 0:
            continue
        mase_stepwise = df.loc[da_serie & df["aceito"] & (df["passo"] >= 0), "mase"].iloc[-1]
        df.loc[linha_todas, "aceito"] = bool(df.loc[linha_todas[0], "mase"] < mase_stepwise - tol)
    return df
