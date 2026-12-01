import warnings
import numpy as np
import pandas as pd
import pmdarima as pm
import src.metrics as metrics
import src.config as config
import src.features as features
import src.models as models
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import EstimationWarning, ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy import stats
from sklearn.linear_model import LinearRegression
from pathlib import Path
import time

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

def ljungbox_residuos(
    residuos: pd.Series | np.ndarray,
    lags: tuple[int, ...] | list[int] = (7, 14, 21, 28),
    model_df: int = 0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Aplica o teste de Ljung-Box nos resíduos, filtrando lags válidos para o tamanho da amostra."""
    s = pd.Series(residuos).dropna()
    lags_validos = [int(lag) for lag in lags if int(lag) < len(s) and int(lag) > model_df]
    if not lags_validos:
        return pd.DataFrame(columns=["lb_stat", "lb_pvalue", "alpha", "sem_autocorrelacao"])

    df = acorr_ljungbox(
        s,
        lags=lags_validos,
        model_df=model_df,
        return_df=True,
    )
    df["alpha"] = alpha
    df["sem_autocorrelacao"] = df["lb_pvalue"] >= alpha
    return df


def ljungbox_sarima(
    residuos: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Aplica Ljung-Box nos resíduos do SARIMA com lags=[7, 14, 21, 28] e model_df ajustado."""
    p, _, q = order
    P, _, Q, _ = seasonal_order
    model_df = p + q + P + Q
    return ljungbox_residuos(residuos, lags=[7, 14, 21, 28], model_df=model_df, alpha=alpha)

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



def _ordenar_modelos(modelos: list[str] | set[str]) -> list[str]:
    ordem_padrao = [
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
    ]
    presentes = list(modelos)
    ordenados = [m for m in ordem_padrao if m in presentes]
    ordenados.extend(m for m in presentes if m not in ordenados)
    return ordenados


def calcular_residuos_treino(
    serie: str,
    tabela_treino: pd.DataFrame,
    tabela_validacao: pd.DataFrame,
    sarima_dict: dict,
    linear_dict: dict,
    sarimax_dict: dict,
    arvore_dict: dict,
    boosting_dict: dict,
    rede_dict: dict,
    covariaveis_dict: dict[str, dict[str, list[str]]] | None = None,
) -> dict[str, pd.Series]:
    """Calcula resíduos in-sample (1 passo à frente) estritamente dentro de `tabela_treino` para todos os modelos.

    `covariaveis_dict[familia][serie]` lista os grupos de covariáveis de cada família
    (como em `models.construir_modelos`); família ausente, ou None, usa todas.
    """
    import src.nets as nets

    def excluir_da(familia: str) -> list[str] | None:
        if covariaveis_dict is None or familia not in covariaveis_dict:
            return None
        return features.excluir_fora_de(
            covariaveis_dict[familia][serie], features.grupos_de_covariaveis(tabela_treino)
        )

    y = tabela_treino[serie].astype(float)
    datas = pd.to_datetime(tabela_treino["date"])

    residuos: dict[str, pd.Series] = {}
    residuos["media"] = pd.Series((y - y.mean()).to_numpy(), index=datas.to_numpy(), name=serie)
    residuos["naive"] = pd.Series(
        y.iloc[1:].to_numpy() - y.iloc[:-1].to_numpy(),
        index=datas.iloc[1:].to_numpy(),
        name=serie,
    )
    residuos["naive_sazonal"] = pd.Series(
        y.iloc[7:].to_numpy() - y.iloc[:-7].to_numpy(),
        index=datas.iloc[7:].to_numpy(),
        name=serie,
    )
    c_drift = float(y.iloc[-1] - y.iloc[0]) / (len(y) - 1)
    residuos["drift"] = pd.Series(
        y.iloc[1:].to_numpy() - (y.iloc[:-1].to_numpy() + c_drift),
        index=datas.iloc[1:].to_numpy(),
        name=serie,
    )

    r_sarima = models.sarima(y, sarima_dict[serie][0], sarima_dict[serie][1], resid=True)
    residuos["sarima"] = pd.Series(
        r_sarima.to_numpy(dtype=float),
        index=datas.loc[r_sarima.index].to_numpy(),
        name=serie,
    )

    r_sarimax = models.sarimax(
        serie,
        sarimax_dict[serie][0],
        sarimax_dict[serie][1],
        tabela_treino=tabela_treino,
        tabela_validacao=tabela_validacao,
        excluir=excluir_da("sarimax"),
        resid=True,
    )
    residuos["sarimax"] = pd.Series(
        r_sarimax.to_numpy(dtype=float),
        index=datas.loc[r_sarimax.index].to_numpy(),
        name=serie,
    )

    def tabela_recursiva(familia: str) -> tuple[pd.DataFrame, np.ndarray]:
        X_tr, y_tr, _, _, _ = models._obter_dados_serie(
            serie, tabela_treino=tabela_treino, tabela_validacao=tabela_validacao,
            excluir=excluir_da(familia),
        )
        X_rec = X_tr.iloc[1:].copy()
        X_rec["y_anterior"] = y_tr.iloc[:-1].values
        return X_rec, y_tr.iloc[1:].to_numpy(dtype=float)

    cfg_lin = linear_dict[serie]
    cfg_arv = arvore_dict[serie]
    cfg_bst = boosting_dict[serie]
    cfg_red = rede_dict[serie]

    estimadores = {
        "linear": models.criar_modelo_linear(tipo=cfg_lin[0], alpha=cfg_lin[1]),
        "arvore": models.criar_modelo_arvore(
            tipo=cfg_arv[0], max_depth=cfg_arv[1], min_samples_leaf=cfg_arv[2], n_estimators=cfg_arv[3]
        ),
        "boosting": models.criar_modelo_boosting(
            tipo=cfg_bst[0], n_estimators=cfg_bst[1], learning_rate=cfg_bst[2], max_depth=cfg_bst[3]
        ),
        "rede": models.criar_modelo_rede(
            tipo=cfg_red[0],
            neuronios=cfg_red[1],
            camadas=cfg_red[2],
            lr=cfg_red[3],
            weight_decay=cfg_red[4],
            janela=cfg_red[5] if len(cfg_red) > 6 and cfg_red[5] is not None else 14,
        ),
    }

    for nome, estimador in estimadores.items():
        X_rec, y_rec = tabela_recursiva(nome)
        if isinstance(estimador, nets.SEQ_ESTIMATORS):
            L = int(getattr(estimador, "janela", 14))
            X_win, y_win = nets.montar_janelas(X_rec, y_rec, L=L)
            fit_est = clone(estimador).fit(X_win, y_win)
            yhat = np.asarray(fit_est.predict(X_win), dtype=float).ravel()
            residuos[nome] = pd.Series(
                y_win - yhat, index=datas.iloc[L:].to_numpy(), name=serie
            )
        else:
            fit_est = clone(estimador).fit(X_rec, y_rec)
            yhat = np.asarray(fit_est.predict(X_rec), dtype=float).ravel()
            residuos[nome] = pd.Series(
                y_rec - yhat, index=datas.iloc[1:].to_numpy(), name=serie
            )

    return residuos


def calcular_residuos_validacao(
    registros_ou_df: list[dict] | pd.DataFrame,
    val_data: pd.DataFrame,
    labels: list[str],
) -> dict[str, dict[str, pd.Series]]:
    """Calcula resíduos out-of-sample (y_real - yhat) na janela de validação para cada série e modelo."""
    df_prev = pd.DataFrame(registros_ou_df).copy()
    df_prev["date"] = pd.to_datetime(df_prev["date"])

    val_idx = val_data.copy()
    val_idx["date"] = pd.to_datetime(val_idx["date"])
    val_idx = val_idx.set_index("date")

    ordem_modelos = _ordenar_modelos(df_prev["modelo"].dropna().astype(str).unique().tolist())
    residuos_por_serie: dict[str, dict[str, pd.Series]] = {}

    for label in labels:
        y_real = val_idx[label].astype(float)
        residuos_serie: dict[str, pd.Series] = {}
        for modelo in ordem_modelos:
            sub = df_prev[(df_prev["series"] == label) & (df_prev["modelo"] == modelo)]
            if sub.empty:
                continue
            yhat = sub.set_index("date")["yhat"].reindex(y_real.index).astype(float)
            residuos_serie[modelo] = pd.Series(
                (y_real - yhat).to_numpy(dtype=float),
                index=y_real.index,
                name=label,
            )
        residuos_por_serie[label] = residuos_serie

    return residuos_por_serie


def _autocorrelacao_lag(arr: np.ndarray, lag: int) -> float:
    if len(arr) <= lag:
        return float("nan")
    a, b = arr[:-lag], arr[lag:]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def resumo_residuos(
    residuos_por_serie: dict[str, dict[str, pd.Series]],
    lags: tuple[int, ...] = (7, 14, 21, 28),
    alpha: float = 0.05,
    sarima_dict: dict | None = None,
    sarimax_dict: dict | None = None,
) -> pd.DataFrame:
    """Resume estatísticas descritivas, ACF nos lags 1 e 7 e testes de Ljung-Box dos resíduos."""
    linhas = []
    for serie, modelos_res in residuos_por_serie.items():
        for modelo, serie_res in modelos_res.items():
            arr = pd.Series(serie_res).dropna().to_numpy(dtype=float)

            model_df = 0
            if modelo == "sarima" and sarima_dict and serie in sarima_dict:
                order, s_order = sarima_dict[serie]
                model_df = int(order[0] + order[2] + s_order[0] + s_order[2])
            elif modelo == "sarimax" and sarimax_dict and serie in sarimax_dict:
                order, s_order = sarimax_dict[serie]
                model_df = int(order[0] + order[2] + s_order[0] + s_order[2])

            lb = ljungbox_residuos(arr, lags=lags, model_df=model_df, alpha=alpha)

            linha = {
                "series": serie,
                "modelo": modelo,
                "n": int(len(arr)),
                "media": float(np.mean(arr)),
                "desvio_padrao": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "mediana": float(np.median(arr)),
                "max_abs": float(np.max(np.abs(arr))),
                "acf_1": _autocorrelacao_lag(arr, 1),
                "acf_7": _autocorrelacao_lag(arr, 7),
            }
            for lag in lags:
                p_val = float(lb.loc[lag, "lb_pvalue"]) if lag in lb.index else float("nan")
                linha[f"lb_p{lag}"] = p_val

            if 7 in lags:
                p7 = linha["lb_p7"]
                linha["sem_autocorrelacao_lag7"] = bool(p7 >= alpha) if not np.isnan(p7) else False
            ultimo_lag = lags[-1]
            p_ult = linha[f"lb_p{ultimo_lag}"]
            linha[f"sem_autocorrelacao_lag{ultimo_lag}"] = (
                bool(p_ult >= alpha) if not np.isnan(p_ult) else False
            )
            linhas.append(linha)

    return pd.DataFrame(linhas)


def erros_regressao_covariaveis(
    serie: str,
    tabela_treino: pd.DataFrame,
    tabela_validacao: pd.DataFrame,
    excluir: list[str] | None = None,
    m: int = 7,
) -> dict[str, pd.Series | list[str]]:
    """Calcula os erros de regressão (eta_t em nível e na diferença sazonal m) para diagnóstico SARIMAX.

    Também identifica colunas anuladas pela diferenciação sazonal (ex.: dia_da_semana com m=7).
    """
    X_tr, y_tr, _, _, _ = models._obter_dados_serie(
        serie, tabela_treino=tabela_treino, tabela_validacao=tabela_validacao, excluir=excluir
    )
    datas = pd.to_datetime(tabela_treino.loc[y_tr.index, "date"])

    # 1) Regressão em nível: y_t = X_t beta + eta_t
    if X_tr.shape[1] > 0:
        ols_nivel = LinearRegression().fit(X_tr, y_tr)
        eta_nivel = y_tr.to_numpy(dtype=float) - ols_nivel.predict(X_tr)
    else:
        eta_nivel = y_tr.to_numpy(dtype=float) - float(y_tr.mean())

    # 2) Regressão após diferenciação sazonal: nabla_m y_t = (nabla_m X_t) beta + eta_saz_t
    y_diff = y_tr.diff(m).dropna()
    X_diff = X_tr.diff(m).loc[y_diff.index]

    colunas_zeradas = [c for c in X_diff.columns if float(X_diff[c].std()) == 0.0]
    X_diff_valid = X_diff.drop(columns=colunas_zeradas)

    if X_diff_valid.shape[1] > 0:
        ols_diff = LinearRegression().fit(X_diff_valid, y_diff)
        eta_diff = y_diff.to_numpy(dtype=float) - ols_diff.predict(X_diff_valid)
    else:
        eta_diff = y_diff.to_numpy(dtype=float) - float(y_diff.mean())

    return {
        "y_nivel": pd.Series(y_tr.to_numpy(dtype=float), index=datas.to_numpy(), name=serie),
        "y_diff": pd.Series(y_diff.to_numpy(dtype=float), index=datas.loc[y_diff.index].to_numpy(), name=serie),
        "eta_nivel": pd.Series(eta_nivel, index=datas.to_numpy(), name=serie),
        "eta_diff": pd.Series(eta_diff, index=datas.loc[y_diff.index].to_numpy(), name=serie),
        "colunas_anuladas_diff_sazonal": colunas_zeradas,
    }


def ccf_residuo_covariavel(
    residuo: pd.Series,
    covariavel: pd.Series,
    max_lag: int = 14,
) -> pd.DataFrame:
    """Calcula a correlação cruzada Corr(e_t, X_{t-k}) para k em [-max_lag, +max_lag].

    Convenção:
      k > 0: erro hoje correlacionado com covariável PASSADA (efeito pós-evento/defasado).
      k = 0: correlação contemporânea.
      k < 0: erro hoje correlacionado com covariável FUTURA (efeito véspera/antecipação).
    """
    alinhado = pd.concat(
        [pd.Series(residuo, name="e"), pd.Series(covariavel, name="x")], axis=1
    ).dropna()
    e = alinhado["e"].to_numpy(dtype=float)
    x = alinhado["x"].to_numpy(dtype=float)
    T = len(e)
    ic = 1.96 / np.sqrt(T) if T > 0 else float("nan")

    linhas = []
    for k in range(-max_lag, max_lag + 1):
        if k > 0:
            a, b = e[k:], x[:-k]
        elif k < 0:
            m = -k
            a, b = e[:-m], x[m:]
        else:
            a, b = e, x

        if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
            corr = float("nan")
        else:
            corr = float(np.corrcoef(a, b)[0, 1])

        linhas.append({"lag": k, "ccf": corr, "ic": ic, "significativo": abs(corr) > ic})

    return pd.DataFrame(linhas)


def diagnostico_erro_covariaveis(
    residuo: pd.Series,
    X_alinhado: pd.DataFrame,
    grupos_incluidos: list[str] | None = None,
    grupos_map: dict[str, list[str]] | None = None,
    max_lag_ccf: int = 7,
) -> pd.DataFrame:
    """Resume correlação (Pearson/Spearman), heterocedasticidade (|e_t|) e maior pico de CCF por covariável."""
    e = pd.Series(residuo).dropna()
    X = X_alinhado.loc[e.index]

    col_para_grupo = {}
    if grupos_map is not None:
        for g, cols in grupos_map.items():
            for c in cols:
                col_para_grupo[c] = g

    linhas = []
    for col in X.columns:
        x = X[col].astype(float)
        if x.std() == 0:
            continue

        r_p, p_p = stats.pearsonr(e, x)
        r_s, p_s = stats.spearmanr(e, x)
        r_abs, p_abs = stats.spearmanr(np.abs(e), x)

        df_ccf = ccf_residuo_covariavel(e, x, max_lag=max_lag_ccf).dropna(subset=["ccf"])
        idx_max = df_ccf["ccf"].abs().idxmax()
        melhor_lag = int(df_ccf.loc[idx_max, "lag"])
        melhor_ccf = float(df_ccf.loc[idx_max, "ccf"])
        ic = float(df_ccf.loc[idx_max, "ic"])

        grupo = col_para_grupo.get(col, "outro")
        linhas.append({
            "covariavel": col,
            "grupo": grupo,
            "no_sarimax": (grupo in grupos_incluidos) if grupos_incluidos is not None else True,
            "pearson_r": r_p,
            "pearson_p": p_p,
            "spearman_r": r_s,
            "spearman_abs_e": r_abs,
            "p_heteroced": p_abs,
            "lag_pico_ccf": melhor_lag,
            "ccf_pico": melhor_ccf,
            "ccf_significativa": abs(melhor_ccf) > ic,
        })

    df = pd.DataFrame(linhas)
    return df.sort_values(by="ccf_pico", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def _ajustar_residuos_sarimax(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    datas_treino: pd.Series,
    serie: str,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    mle_regression: bool,
    maxiter: int = 500,
) -> tuple[pd.Series, int, list[str]]:
    """Ajusta SARIMAX com `mle_regression` escolhido e retorna (resíduos indexados por data, n_exog, colunas_zeradas)."""
    D, m = seasonal_order[1], seasonal_order[3]
    colunas_zeradas: list[str] = []

    if mle_regression and D >= 1 and m > 1 and X_tr.shape[1] > 0:
        X_diff = X_tr.diff(m).dropna()
        colunas_zeradas = [c for c in X_diff.columns if float(X_diff[c].std()) == 0.0]

    X_uso = X_tr.drop(columns=colunas_zeradas) if colunas_zeradas else X_tr
    if X_uso.shape[1] > 0:
        scaler = StandardScaler()
        X_norm = pd.DataFrame(
            scaler.fit_transform(X_uso),
            columns=X_uso.columns,
            index=X_uso.index,
        )
    else:
        X_norm = None

    mod = SARIMAX(
        y_tr,
        exog=X_norm,
        order=order,
        seasonal_order=seasonal_order,
        mle_regression=mle_regression,
    )
    metodo = "lbfgs" if mle_regression else "powell"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EstimationWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = mod.fit(disp=False, maxiter=maxiter, method=metodo)

    r_raw = fit.resid.iloc[fit.loglikelihood_burn :]
    res = pd.Series(
        r_raw.to_numpy(dtype=float),
        index=pd.DatetimeIndex(datas_treino.loc[r_raw.index]),
        name=serie,
    )
    return res, int(X_uso.shape[1]), colunas_zeradas


def comparar_residuos_sarimax_mle(
    tabela_treino: pd.DataFrame,
    tabela_validacao: pd.DataFrame,
    series: list[str] | None = None,
    sarimax_dict: dict | None = None,
    covariaveis_sarimax: dict[str, list[str]] | None = None,
    maxiter: int = 500,
    max_lag_ccf: int = 14,
    top_k_ccf: int = 6,
) -> tuple[dict[str, dict], pd.DataFrame]:
    """Compara resíduos do SARIMAX com mle_regression=False vs. True e diagnostica relação com covariáveis.

    Usa o filtro explícito de `mle_regression` internamente para que o comparativo continue
    reprodutível mesmo após alterar o padrão de `models.sarimax`.

    Returns:
        tuple[dict[str, dict], pd.DataFrame]:
            - detalhes por série (resíduos, colunas removidas, tabela de diagnóstico, CCFs e matriz X alinhada);
            - DataFrame comparativo consolidado de métricas dos resíduos.
    """
    series = config.SERIES if series is None else series
    sarimax_dict = config.SARIMAX_DICT if sarimax_dict is None else sarimax_dict
    covariaveis_sarimax = (
        config.COVARIAVEIS_DICT["sarimax"]
        if covariaveis_sarimax is None
        else covariaveis_sarimax
    )

    grupos_map = features.grupos_de_covariaveis(tabela_treino)
    datas_treino = pd.to_datetime(tabela_treino["date"])

    detalhes: dict[str, dict] = {}
    comparacao_mle: list[dict] = []

    for serie in series:
        grupos_sarimax = covariaveis_sarimax[serie]
        excluir_sarimax = features.excluir_fora_de(grupos_sarimax, grupos_map)
        order, s_order = sarimax_dict[serie]
        D, m = s_order[1], s_order[3]
        model_df = int(order[0] + order[2] + s_order[0] + s_order[2])

        X_tr, y_tr, _, _, _ = models._obter_dados_serie(
            serie,
            tabela_treino=tabela_treino,
            tabela_validacao=tabela_validacao,
            excluir=excluir_sarimax,
        )

        res_false, n_exog_false, _ = _ajustar_residuos_sarimax(
            X_tr, y_tr, datas_treino, serie, order, s_order,
            mle_regression=False, maxiter=maxiter,
        )
        res_mle, n_exog_mle, colunas_zeradas = _ajustar_residuos_sarimax(
            X_tr, y_tr, datas_treino, serie, order, s_order,
            mle_regression=True, maxiter=maxiter,
        )

        for metodo, s_res, n_exog in [
            ("mle_regression=False", res_false, n_exog_false),
            ("mle_regression=True", res_mle, n_exog_mle),
        ]:
            arr = s_res.to_numpy(dtype=float)
            lb = ljungbox_residuos(arr, lags=[7, 14, 28], model_df=model_df)
            comparacao_mle.append({
                "series": serie,
                "metodo": metodo,
                "n_exog": n_exog,
                "burn_in": len(y_tr) - len(arr),
                "desvio_padrao": float(np.std(arr, ddof=1)),
                "max_abs": float(np.max(np.abs(arr))),
                "acf_1": _autocorrelacao_lag(arr, 1),
                "acf_7": _autocorrelacao_lag(arr, 7),
                "acf_9": _autocorrelacao_lag(arr, 9),
                "lb_p7": float(lb.loc[7, "lb_pvalue"]) if 7 in lb.index else float("nan"),
                "lb_p28": float(lb.loc[28, "lb_pvalue"]) if 28 in lb.index else float("nan"),
            })

        X_full, _, _, _, _ = models._obter_dados_serie(
            serie,
            tabela_treino=tabela_treino,
            tabela_validacao=tabela_validacao,
            excluir=None,
        )
        X_full_dt = X_full.copy()
        X_full_dt.index = pd.DatetimeIndex(datas_treino.loc[X_full.index])

        grupos_incluidos_mle = [
            g for g in grupos_sarimax if not (D >= 1 and m == 7 and g == "dia_da_semana")
        ]
        df_diag_mle = diagnostico_erro_covariaveis(
            res_mle,
            X_full_dt,
            grupos_incluidos=grupos_incluidos_mle,
            grupos_map=grupos_map,
            max_lag_ccf=max_lag_ccf,
        )

        top_cols = df_diag_mle["covariavel"].head(top_k_ccf).tolist()
        ccfs_mle = {
            c: ccf_residuo_covariavel(res_mle, X_full_dt[c], max_lag=max_lag_ccf)
            for c in top_cols
        }

        detalhes[serie] = {
            "res_false": res_false,
            "res_mle": res_mle,
            "m": m,
            "colunas_zeradas": colunas_zeradas,
            "df_diag_mle": df_diag_mle,
            "ccfs_mle": ccfs_mle,
            "X_full_dt": X_full_dt,
            "col_preco": f"preco_{serie}",
            "col_snap": grupos_map["snap"][0] if grupos_map.get("snap") else None,
        }

    return detalhes, pd.DataFrame(comparacao_mle)


def _rodar_backtest_sarimax_warm_start(
    tabela_treino: pd.DataFrame,
    serie: str,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    excluir: list[str] | None,
    mle_regression: bool,
    k: int = 6,
    n_janela: int = 28,
    maxiter: int = 100,
    verbose: bool = True,
) -> dict[str, float]:
    """Executa backtest expansivo do SARIMAX com warm-start entre janelas."""
    D, m = seasonal_order[1], seasonal_order[3]
    inicio_base = len(tabela_treino) - k * n_janela

    prev_params = None
    prev_names = None
    linhas = []

    for j in range(k):
        t_fold = time.time()
        corte = inicio_base + j * n_janela
        fim = corte + n_janela
        tab_tr = tabela_treino.iloc[:corte].reset_index(drop=True)
        tab_val = tabela_treino.iloc[corte:fim].reset_index(drop=True)

        X_tr, y_tr, X_pr, _, _ = models._obter_dados_serie(
            serie, n_janela, tab_tr, tab_val, excluir=excluir
        )

        # Remove colunas constantes no fold e (se mle_regression=True) anuladas por nabla_m
        remover = [c for c in X_tr.columns if float(X_tr[c].std()) == 0.0]
        if mle_regression and D >= 1 and m > 1 and X_tr.shape[1] > 0:
            X_diff = X_tr.diff(m).dropna()
            remover.extend(
                c for c in X_diff.columns
                if c not in remover and float(X_diff[c].std()) == 0.0
            )

        X_tr_ok = X_tr.drop(columns=remover)
        X_pr_ok = X_pr.drop(columns=remover)

        if X_tr_ok.shape[1] == 0:
            X_tr_norm, X_pr_norm = None, None
        else:
            scaler = StandardScaler()
            X_tr_norm = pd.DataFrame(
                scaler.fit_transform(X_tr_ok), columns=X_tr_ok.columns, index=X_tr_ok.index
            )
            X_pr_norm = pd.DataFrame(
                scaler.transform(X_pr_ok), columns=X_pr_ok.columns, index=X_pr_ok.index
            )

        mod = SARIMAX(
            y_tr,
            exog=X_tr_norm,
            order=order,
            seasonal_order=seasonal_order,
            mle_regression=mle_regression,
        )

        usar_warm = prev_params is not None and list(mod.param_names) == prev_names
        metodo_otim = "lbfgs" if mle_regression else "powell"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", EstimationWarning)
            warnings.simplefilter("ignore", ConvergenceWarning)
            fit = mod.fit(
                start_params=prev_params if usar_warm else None,
                disp=False,
                maxiter=maxiter,
                method=metodo_otim,
            )

        prev_params = fit.params.to_numpy(dtype=float)
        prev_names = list(mod.param_names)

        y_val = tab_val[serie].to_numpy(dtype=float)
        y_pred = fit.get_forecast(steps=n_janela, exog=X_pr_norm).predicted_mean.to_numpy(dtype=float)

        linhas.append({
            "mae": metrics.mae(y_val, y_pred),
            "rmse": metrics.rmse(y_val, y_pred),
            "mase": metrics.mase(y_tr, y_val, y_pred, m=7),
        })
        if verbose:
            print(
                f"  [{serie}] mle={mle_regression} | janela {j + 1}/{k} | "
                f"MASE={linhas[-1]['mase']:.4f} ({time.time() - t_fold:.1f}s)",
                flush=True,
            )

    return pd.DataFrame(linhas).mean().to_dict()


def comparar_backtest_sarimax_mle(
    tabela_treino: pd.DataFrame,
    series: list[str] | None = None,
    sarimax_dict: dict | None = None,
    covariaveis_sarimax: dict[str, list[str]] | None = None,
    caminho_csv_false: str | Path = "resultados/selecao_covariaveis_sarimax.csv",
    k_padrao: int = 3,
    n_janela: int = 28,
    maxiter_true: int = 100,
    maxiter_false: int = 150,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compara o backtest expansivo do SARIMAX entre mle_regression=False e mle_regression=True.

    Se `caminho_csv_false` existir, reaproveita as métricas do `mle_regression=False` já
    salvas pela seleção de covariáveis; caso contrário, executa ambos com warm-start.
    """
    series = config.SERIES if series is None else series
    sarimax_dict = config.SARIMAX_DICT if sarimax_dict is None else sarimax_dict
    covariaveis_sarimax = (
        config.COVARIAVEIS_DICT["sarimax"]
        if covariaveis_sarimax is None
        else covariaveis_sarimax
    )

    grupos_map = features.grupos_de_covariaveis(tabela_treino)
    excluir_por_serie = {
        s: features.excluir_fora_de(covariaveis_sarimax[s], grupos_map)
        for s in series
    }

    csv_false = Path(caminho_csv_false)
    res_false: dict[str, dict[str, float]] = {}

    if csv_false.exists():
        df_csv = pd.read_csv(csv_false)
        k = int(df_csv["k"].iloc[0])
        for s in series:
            sub = df_csv[(df_csv["series"] == s) & (df_csv["aceito"])]
            if not sub.empty:
                final = sub.iloc[-1]
                res_false[s] = {
                    "mae": float(final["mae"]),
                    "rmse": float(final["rmse"]),
                    "mase": float(final["mase"]),
                }
        if verbose:
            print(f"Reaproveitando mle_regression=False de {csv_false} (k={k} janelas).")
    else:
        k = k_padrao
        if verbose:
            print(f"{csv_false} não encontrado; rodando ambos os métodos em k={k} janelas.")

    t0 = time.time()
    linhas_resumo = []

    for serie in series:
        if verbose:
            print(f"\n--- {serie} ---", flush=True)

        order, s_order = sarimax_dict[serie]
        excluir = excluir_por_serie[serie]

        m_false = (
            res_false[serie]
            if serie in res_false
            else _rodar_backtest_sarimax_warm_start(
                tabela_treino, serie, order, s_order, excluir,
                mle_regression=False, k=k, n_janela=n_janela,
                maxiter=maxiter_false, verbose=verbose,
            )
        )
        m_true = _rodar_backtest_sarimax_warm_start(
            tabela_treino, serie, order, s_order, excluir,
            mle_regression=True, k=k, n_janela=n_janela,
            maxiter=maxiter_true, verbose=verbose,
        )

        linhas_resumo.append({
            "series": serie,
            "k": k,
            "mase_False": m_false["mase"],
            "mase_True": m_true["mase"],
            "delta_mase": m_true["mase"] - m_false["mase"],
            "mae_False": m_false["mae"],
            "mae_True": m_true["mae"],
            "delta_mae": m_true["mae"] - m_false["mae"],
            "rmse_False": m_false["rmse"],
            "rmse_True": m_true["rmse"],
            "delta_rmse": m_true["rmse"] - m_false["rmse"],
        })

    if verbose:
        print(f"\nConcluído em {time.time() - t0:.1f}s")

    return pd.DataFrame(linhas_resumo).set_index("series")