import warnings
import numpy as np
import pandas as pd
import src.features as features
from sklearn.base import clone
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tools.sm_exceptions import EstimationWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, AdaBoostRegressor

def mean(serie: pd.Series, n: int = 28) -> np.ndarray:
    """
    Calcula a previsão usando o método da média.

    Args:
        serie (pd.Series): Série temporal com os dados.
        n (int): Número de períodos futuros a serem previstos. Defaults to 28.

    Returns:
        np.ndarray: Previsões para os períodos futuros.
    """
    return np.full(shape=n, fill_value=serie.mean())


def naive(serie: pd.Series, n: int = 28) -> np.ndarray:
    """
    Calcula a previsão usando o método naive.

    Args:
        serie (pd.Series): Série temporal com os dados.
        n (int, optional): Número de períodos futuros a serem previstos. Defaults to 28.

    Returns:
        np.ndarray: Previsões para os períodos futuros.
    """
    last = serie.iloc[-1]
    return last * np.ones(n)


def naive_sazonal(serie: pd.Series, m: int = 7, n: int = 28) -> np.ndarray:
    """
    Calcula a previsão usando o método Naive Sazonal.

    Args:
        serie (pd.Series): Série temporal com os dados.
        m (int): Período da sazonalidade. Defaults to 7.
        n (int): Número de períodos futuros a serem previstos. Defaults to 28.
        
    Returns:
        np.ndarray: Previsões para os períodos futuros.
    """
    T = len(serie)
    Y_pred = []
    for h in np.arange(1, n + 1):
        k = (h - 1) // m
        i = (T + h) - m * (k + 1) - 1
        Y_pred.append(serie.iloc[i])
    return np.array(Y_pred)


def drift(serie: pd.Series, n: int = 28) -> np.ndarray:
    """
    Calcula a previsão usando o método Drift.

    Args:
        serie (pd.Series): Série temporal com os dados.
        n (int): Número de períodos futuros a serem previstos. Defaults to 28.
        
    Returns:
        np.ndarray: Previsões para os períodos futuros.
    """
    T = len(serie)
    y_T = serie.iloc[-1]
    y_1 = serie.iloc[0]
    C = (y_T - y_1) / (T-1)
    h =  np.arange(1, n + 1)
    return y_T + h * C

def classificar_parametro(nome: str) -> tuple[str, str]:
    """Identifica o componente e o símbolo grego do parâmetro no SARIMAX."""
    if nome.startswith("ar.L"):
        return "AR (não sazonal)", "phi"
    if nome.startswith("ma.L"):
        return "MA (não sazonal)", "theta"
    if nome.startswith("ar.S."):
        return "AR (sazonal)", "Phi"
    if nome.startswith("ma.S."):
        return "MA (sazonal)", "Theta"
    return "Outros", "-"


def extrair_parametros_sarima(result) -> pd.DataFrame:
    """Retorna um DataFrame organizado com os parâmetros estimados do SARIMAX."""
    rows = []
    for nome, valor in result.params.items():
        componente, simbolo = classificar_parametro(nome)
        rows.append(
            {
                "parametro": nome,
                "componente": componente,
                "simbolo": simbolo,
                "valor": float(valor),
            }
        )

    df = pd.DataFrame(rows, columns=["parametro", "componente", "simbolo", "valor"])
    return df.set_index("parametro")

def sarima(
    serie: pd.Series,
    order: tuple[int],
    seasonal_order: tuple[int],
    n: int = 28,
    resid: bool = False,
    return_params: bool = False,
    maxiter: int = 200,
) -> np.ndarray | pd.Series:
    """
    Calcula a previsão usando o método SARIMA(p,d,q)(P,D,Q)m

    Args:
        serie (pd.Series): Série temporal com os dados.
        order (tuple[int]): Parâmetros (p,d,q).
        seasonal_order (tuple[int]): Parâmetros (P,D,Q)m
        n (int, optional): Número de períodos futuros a serem previstos. Defaults to 28.
        resid (bool, optional): Retorna os resíduos. Defaults to False.
        return_params (bool, optional): Retorna os parâmetros. Defaults to False.
        maxiter (int, optional): Número máximo de iterações da otimização. Defaults to 200.

    Returns:
        np.ndarray | pd.Series: Previsões para os períodos futuros ou série de resíduos.
    """
    model = SARIMAX(
        serie,
        order=order,
        seasonal_order=seasonal_order,
    )

    result = model.fit(disp=False, maxiter=maxiter)

    if return_params:
        return extrair_parametros_sarima(result)

    if resid:
        burn_in = result.loglikelihood_burn
        return result.resid.iloc[burn_in:]

    prediction = result.get_forecast(steps=n)
    return prediction.predicted_mean


def _obter_dados_serie(
    serie: str | pd.Series,
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    excluir: list[str] | None = None,
    padronizar_preco: bool = True,
    padronizar_y: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, float, float]:
    """Prepara matrizes X e y a partir de src.features e padroniza usando apenas o treino."""
    serie_nome = serie if isinstance(serie, str) else str(serie.name or "store_total")

    if tabela_treino is None or tabela_validacao is None:
        tab_tr, tab_val = features.montar_treino_e_validacao()
        tabela_treino = tabela_treino if tabela_treino is not None else tab_tr
        tabela_validacao = tabela_validacao if tabela_validacao is not None else tab_val

    X_treino, y_treino = features.separar_X_y(
        serie_nome, periodo="treino", excluir=excluir, tabela=tabela_treino
    )
    colunas_pred = features.colunas_do_modelo(tabela_validacao, serie_nome, excluir=excluir)
    X_pred = tabela_validacao[colunas_pred].iloc[:n].copy()

    preco_col = f"preco_{serie_nome}"
    if padronizar_preco and preco_col in X_treino.columns:
        p_mean = float(X_treino[preco_col].mean())
        p_std = float(X_treino[preco_col].std())
        if p_std > 0:
            X_treino = X_treino.copy()
            X_treino[preco_col] = (X_treino[preco_col] - p_mean) / p_std
            X_pred[preco_col] = (X_pred[preco_col] - p_mean) / p_std

    y_mean, y_std = float(y_treino.mean()), float(y_treino.std())
    if padronizar_y and y_std > 0:
        y_treino = (y_treino - y_mean) / y_std

    return X_treino, y_treino, X_pred, y_mean, y_std


def sarimax(
    serie: str | pd.Series,
    order: tuple[int],
    seasonal_order: tuple[int],
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    excluir: list[str] | None = None,
    resid: bool = False,
    maxiter: int = 500,
) -> np.ndarray | pd.Series:
    """Calcula a previsão (ou resíduos) usando SARIMAX(p,d,q)(P,D,Q)m com as covariáveis da série."""
    X_tr, y_tr, X_pr, _, _ = _obter_dados_serie(
        serie, n, tabela_treino, tabela_validacao, excluir=excluir
    )
    # Sem nenhuma covariável (passo base da seleção), o SARIMAX vira SARIMA.
    sem_exog = X_tr.shape[1] == 0
    scaler = StandardScaler()
    X_tr_norm = None if sem_exog else pd.DataFrame(
        scaler.fit_transform(X_tr), columns=X_tr.columns, index=X_tr.index
    )

    model = SARIMAX(
        y_tr,
        exog=X_tr_norm,
        order=order,
        seasonal_order=seasonal_order,
        mle_regression=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EstimationWarning)
        result = model.fit(disp=False, maxiter=maxiter, method="powell")

    if resid:
        burn_in = result.loglikelihood_burn
        return result.resid.iloc[burn_in:]

    X_pr_norm = None if sem_exog else pd.DataFrame(
        scaler.transform(X_pr), columns=X_pr.columns, index=X_pr.index
    )
    return result.get_forecast(steps=n, exog=X_pr_norm).predicted_mean.to_numpy()


def prever_recursivo(
    serie: str | pd.Series,
    modelo: object,
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    padronizar_preco: bool = True,
    padronizar_y: bool = False,
    excluir: list[str] | None = None,
) -> np.ndarray:
    """Previsão recursiva genérica: ajusta um único modelo e realimenta y_anterior."""
    X_tr, y_tr, X_pr, y_mean, y_std = _obter_dados_serie(
        serie, n, tabela_treino, tabela_validacao, excluir, padronizar_preco, padronizar_y
    )

    X_tr_rec = X_tr.iloc[1:].copy()
    X_tr_rec["y_anterior"] = y_tr.iloc[:-1].values
    y_tr_rec = y_tr.iloc[1:].values

    estimador = clone(modelo).fit(X_tr_rec, y_tr_rec)

    preds = []
    ultimo_y = float(y_tr.iloc[-1])
    for step in range(len(X_pr)):
        row = X_pr.iloc[step : step + 1].copy()
        row["y_anterior"] = ultimo_y
        y_hat = float(np.asarray(estimador.predict(row)).reshape(-1)[0])
        preds.append(y_hat)
        ultimo_y = y_hat

    resultado = np.asarray(preds)
    return resultado * y_std + y_mean if (padronizar_y and y_std > 0) else resultado


def prever_recursivo_seq(
    serie: str | pd.Series,
    modelo: object,
    L: int | None = None,
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    padronizar_preco: bool = True,
    padronizar_y: bool = False,
    excluir: list[str] | None = None,
) -> np.ndarray:
    """Previsão recursiva em sequência para RNN/LSTM com janelas deslizantes de tamanho L.

    Treina uma única vez sobre janelas construídas exclusivamente no treino e prevê a
    validação passo a passo: a cada dia, a janela desliza 1 dia e recebe o y_hat da
    própria rede (nunca o y da validação).
    """
    import src.nets as nets

    L = int(getattr(modelo, "janela", 14) if L is None else L)
    X_tr, y_tr, X_pr, y_mean, y_std = _obter_dados_serie(
        serie, n, tabela_treino, tabela_validacao, excluir, padronizar_preco, padronizar_y
    )

    X_tr_rec = X_tr.iloc[1:].copy()
    X_tr_rec["y_anterior"] = y_tr.iloc[:-1].values
    y_tr_rec = y_tr.iloc[1:].values

    X_win, y_win = nets.montar_janelas(X_tr_rec, y_tr_rec, L=L)
    estimador = clone(modelo).fit(X_win, y_win)

    n_features = X_tr_rec.shape[1]
    buffer = (
        X_tr_rec.iloc[-(L - 1) :].to_numpy(dtype=np.float32)
        if L > 1
        else np.empty((0, n_features), dtype=np.float32)
    )
    ultimo_y = float(y_tr.iloc[-1])
    preds = []

    for step in range(len(X_pr)):
        row = X_pr.iloc[step : step + 1].copy()
        row["y_anterior"] = ultimo_y
        row_arr = row.to_numpy(dtype=np.float32)
        janela = np.vstack([buffer, row_arr])[np.newaxis, ...]

        y_hat = float(np.asarray(estimador.predict(janela)).reshape(-1)[0])
        preds.append(y_hat)
        ultimo_y = y_hat
        if L > 1:
            buffer = janela[0, 1:, :]

    resultado = np.asarray(preds, dtype=float)
    return resultado * y_std + y_mean if (padronizar_y and y_std > 0) else resultado


def prever_direto(
    serie: str | pd.Series,
    modelo: object,
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    padronizar_preco: bool = True,
    padronizar_y: bool = False,
    excluir: list[str] | None = None,
) -> np.ndarray:
    """Previsão direta genérica: ajusta um modelo independente para cada horizonte h."""
    X_tr, y_tr, X_pr, y_mean, y_std = _obter_dados_serie(
        serie, n, tabela_treino, tabela_validacao, excluir, padronizar_preco, padronizar_y
    )

    ultimo_y_origem = float(y_tr.iloc[-1])
    previsoes = []
    for horizonte in range(1, len(X_pr) + 1):
        n_amostras = len(X_tr) - horizonte
        if n_amostras < 1:
            raise ValueError("O treino precisa conter mais observações que o horizonte.")

        X_horizonte = X_tr.iloc[horizonte : horizonte + n_amostras].copy()
        X_horizonte["y_origem"] = y_tr.iloc[:n_amostras].values
        y_horizonte = y_tr.iloc[horizonte : horizonte + n_amostras].values

        X_pred_h = X_pr.iloc[horizonte - 1 : horizonte].copy()
        X_pred_h["y_origem"] = ultimo_y_origem

        estimador = clone(modelo).fit(X_horizonte, y_horizonte)
        previsoes.append(float(np.asarray(estimador.predict(X_pred_h)).reshape(-1)[0]))

    resultado = np.asarray(previsoes)
    return resultado * y_std + y_mean if (padronizar_y and y_std > 0) else resultado


def prever_modelo(
    serie: str | pd.Series,
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    modelo: object = None,
    estrategia: str = "direta",
    **kwargs,
) -> np.ndarray:
    """Executa a previsão de qualquer modelo com covariáveis na estratégia escolhida."""
    import src.nets as nets

    if estrategia == "recursiva_seq" or (
        estrategia == "recursiva" and isinstance(modelo, nets.SEQ_ESTIMATORS)
    ):
        L = kwargs.pop("L", getattr(modelo, "janela", 14))
        return prever_recursivo_seq(
            serie, modelo, L=L, n=n, tabela_treino=tabela_treino, tabela_validacao=tabela_validacao, **kwargs
        )
    if estrategia == "recursiva":
        return prever_recursivo(
            serie, modelo, n=n, tabela_treino=tabela_treino, tabela_validacao=tabela_validacao, **kwargs
        )
    if estrategia == "direta":
        return prever_direto(
            serie, modelo, n=n, tabela_treino=tabela_treino, tabela_validacao=tabela_validacao, **kwargs
        )
    raise ValueError(f"Estratégia inválida: '{estrategia}'. Use 'direta', 'recursiva' ou 'recursiva_seq'.")


def criar_modelo_linear(tipo: str = "ridge", alpha: float | None = 10.0) -> object:
    """Cria o estimador linear ('padrao', 'ridge' ou 'lasso') com normalização no Ridge/Lasso."""
    tipo = tipo.lower()
    if tipo in ("padrao", "ols", "linear"):
        return LinearRegression()
    if tipo == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
    if tipo == "lasso":
        return make_pipeline(StandardScaler(), Lasso(alpha=float(alpha), max_iter=10000))
    raise ValueError(f"Tipo linear inválido: '{tipo}'. Use 'padrao', 'ridge' ou 'lasso'.")


def linear(
    serie: str | pd.Series,
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    tipo: str = "ridge",
    alpha: float | None = 10.0,
    estrategia: str = "direta",
    **kwargs,
) -> np.ndarray:
    """Modelo linear ('padrao', 'ridge' ou 'lasso') usando o fluxo genérico direto ou recursivo."""
    estimador = criar_modelo_linear(tipo=tipo, alpha=alpha)
    return prever_modelo(
        serie=serie,
        n=n,
        tabela_treino=tabela_treino,
        tabela_validacao=tabela_validacao,
        modelo=estimador,
        estrategia=estrategia,
        **kwargs,
    )

def criar_modelo_arvore(
    tipo: str = "arvore",
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    n_estimators: int = 100,
    random_state: int = 42,
) -> object:
    """Cria o estimador baseado em árvore ('arvore' ou 'rf')."""
    tipo = tipo.lower()
    if tipo == "arvore":
        return DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
    if tipo == "rf":
        return RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
    raise ValueError(f"Tipo de árvore inválido: '{tipo}'. Use 'arvore' ou 'rf'.")


def arvore(
    serie: str | pd.Series,
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    tipo: str = "arvore",
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    n_estimators: int = 100,
    random_state: int = 42,
    estrategia: str = "direta",
    **kwargs,
) -> np.ndarray:
    """Modelo de árvore ('arvore' ou 'rf') usando o fluxo genérico direto ou recursivo."""
    estimador = criar_modelo_arvore(
        tipo=tipo,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    return prever_modelo(
        serie=serie,
        n=n,
        tabela_treino=tabela_treino,
        tabela_validacao=tabela_validacao,
        modelo=estimador,
        estrategia=estrategia,
        **kwargs,
    )


def criar_modelo_boosting(
    tipo: str = "gbr",
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int | None = 3,
    random_state: int = 42,
) -> object:
    """Cria o estimador de boosting ('gbr', 'hist' ou 'ada')."""
    tipo = tipo.lower()
    if tipo == "gbr":
        return GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth if max_depth is not None else 3,
            random_state=random_state,
        )
    if tipo == "hist":
        return HistGradientBoostingRegressor(
            max_iter=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
        )
    if tipo == "ada":
        return AdaBoostRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
        )
    raise ValueError(f"Tipo de boosting inválido: '{tipo}'. Use 'gbr', 'hist' ou 'ada'.")


def boosting(
    serie: str | pd.Series,
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    tipo: str = "gbr",
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int | None = 3,
    random_state: int = 42,
    estrategia: str = "direta",
    **kwargs,
) -> np.ndarray:
    """Modelo de boosting ('gbr', 'hist' ou 'ada') usando o fluxo genérico direto ou recursivo."""
    estimador = criar_modelo_boosting(
        tipo=tipo,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )
    return prever_modelo(
        serie=serie,
        n=n,
        tabela_treino=tabela_treino,
        tabela_validacao=tabela_validacao,
        modelo=estimador,
        estrategia=estrategia,
        **kwargs,
    )
    
def criar_modelo_rede(
    tipo: str = "mlp",
    neuronios: int = 64,
    camadas: int | None = None,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    epocas: int = 200,
    paciencia: int = 20,
    n_es: int = 28,
    janela: int | None = 14,
    seed: int = 42,
) -> object:
    """Cria o estimador de rede neural ('mlp', 'lstm', 'gru', 'rnn' ou 'transformer')."""
    tipo = tipo.lower()
    jan = 14 if janela is None else int(janela)
    import src.nets as nets

    if tipo == "mlp":
        return nets.MLPTorch(
            neuronios=neuronios,
            camadas=2 if camadas is None else camadas,
            lr=lr,
            weight_decay=weight_decay,
            epocas=epocas,
            paciencia=paciencia,
            n_es=n_es,
            seed=seed,
        )

    seq_classes = {
        "lstm": nets.LSTMTorch,
        "gru": nets.GRUTorch,
        "rnn": nets.RNNTorch,
        "transformer": nets.TransformerTorch,
    }
    if tipo in seq_classes:
        return seq_classes[tipo](
            neuronios=neuronios,
            camadas=1 if camadas is None else camadas,
            lr=lr,
            weight_decay=weight_decay,
            epocas=epocas,
            paciencia=paciencia,
            n_es=n_es,
            janela=jan,
            seed=seed,
        )

    raise ValueError(
        f"Tipo de rede inválido: '{tipo}'. Use 'mlp', 'lstm', 'gru', 'rnn' ou 'transformer'."
    )


def rede(
    serie: str | pd.Series,
    n: int = 28,
    tabela_treino: pd.DataFrame | None = None,
    tabela_validacao: pd.DataFrame | None = None,
    tipo: str = "mlp",
    neuronios: int = 64,
    camadas: int | None = None,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    epocas: int = 200,
    paciencia: int = 20,
    n_es: int = 28,
    janela: int | None = 14,
    seed: int = 42,
    estrategia: str = "recursiva",
    **kwargs,
) -> np.ndarray:
    """Rede neural ('mlp', 'lstm', 'gru', 'rnn' ou 'transformer') usando o fluxo padrão."""
    estimador = criar_modelo_rede(
        tipo=tipo,
        neuronios=neuronios,
        camadas=camadas,
        lr=lr,
        weight_decay=weight_decay,
        epocas=epocas,
        paciencia=paciencia,
        n_es=n_es,
        janela=janela,
        seed=seed,
    )

    return prever_modelo(
        serie=serie,
        n=n,
        tabela_treino=tabela_treino,
        tabela_validacao=tabela_validacao,
        modelo=estimador,
        estrategia=estrategia,
        **kwargs,
    )


    
def construir_modelos(
    tabela_treino: pd.DataFrame,
    tabela_validacao: pd.DataFrame,
    sarima_dict: dict,
    linear_dict: dict[str, tuple[str, float | None, str]],
    sarimax_dict: dict | None = None,
    arvore_dict: dict[str, tuple | dict] | None = None,
    boosting_dict: dict[str, tuple | dict] | None = None,
    rede_dict: dict[str, tuple] | None = None,
    covariaveis_dict: dict[str, dict[str, list[str]]] | None = None,
) -> dict:
    
    """Monta o dicionário de modelos usado na reprodução das previsões.

    `covariaveis_dict[familia][serie]` lista os grupos de covariáveis que entram
    (ver features.grupos_de_covariaveis); família ausente, ou None, usa todas.
    """

    def excl(familia: str, serie: str) -> list[str] | None:
        if covariaveis_dict is None or familia not in covariaveis_dict:
            return None
        return features.excluir_fora_de(
            covariaveis_dict[familia][serie], features.grupos_de_covariaveis(tabela_treino)
        )

    if sarimax_dict is None:
        sarimax_dict = sarima_dict

    return {
        "media": lambda s, n: mean(s, n=n),
        "naive": lambda s, n: naive(s, n=n),
        "naive_sazonal": lambda s, n: naive_sazonal(s, m=7, n=n),
        "drift": lambda s, n: drift(s, n=n),
        "sarima": lambda s, n: sarima(
            s,
            order=sarima_dict[s.name][0],
            seasonal_order=sarima_dict[s.name][1],
            n=n,
        ),
        "sarimax": lambda s, n: sarimax(
            s,
            order=sarimax_dict[s.name][0],
            seasonal_order=sarimax_dict[s.name][1],
            n=n,
            tabela_treino=tabela_treino,
            tabela_validacao=tabela_validacao,
            excluir=excl("sarimax", s.name),
        ),
        "linear": lambda s, n: linear(
            s,
            n,
            tabela_treino,
            tabela_validacao,
            tipo=linear_dict[s.name][0],
            alpha=linear_dict[s.name][1],
            estrategia=linear_dict[s.name][2],
            excluir=excl("linear", s.name),
        ),
        "arvore": lambda s, n: arvore(
            s,
            n,
            tabela_treino,
            tabela_validacao,
            tipo=arvore_dict[s.name][0],
            max_depth=arvore_dict[s.name][1],
            min_samples_leaf=arvore_dict[s.name][2],
            n_estimators=arvore_dict[s.name][3],
            estrategia=arvore_dict[s.name][4],
            excluir=excl("arvore", s.name),
        ),
        "boosting": lambda s, n: boosting(
            s,
            n,
            tabela_treino,
            tabela_validacao,
            tipo=boosting_dict[s.name][0],
            n_estimators=boosting_dict[s.name][1],
            learning_rate=boosting_dict[s.name][2],
            max_depth=boosting_dict[s.name][3],
            estrategia=boosting_dict[s.name][4],
            excluir=excl("boosting", s.name),
        ),
        "rede": lambda s, n: rede(
            s,
            n,
            tabela_treino,
            tabela_validacao,
            tipo=rede_dict[s.name][0],
            neuronios=rede_dict[s.name][1],
            camadas=rede_dict[s.name][2],
            lr=rede_dict[s.name][3],
            weight_decay=rede_dict[s.name][4],
            janela=(
                rede_dict[s.name][5]
                if len(rede_dict[s.name]) > 6 and rede_dict[s.name][5] is not None
                else 14
            ),
            estrategia=rede_dict[s.name][-1],
        )
    }