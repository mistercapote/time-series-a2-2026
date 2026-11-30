import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import numpy as np

from src.data import filtrar_intervalo_data

_NOMES_MODELOS = {
    "media": "Média",
    "naive": "Naive",
    "naive_sazonal": "Naive sazonal",
    "drift": "Drift",
    "sarima": "SARIMA",
    "sarimax": "SARIMAX",
    "linear": "Linear",
    "arvore": "Árvore",
    "boosting": "Boosting",
    "rede": "Rede",
}


def _acf_amostral(serie: pd.Series | np.ndarray, nlags: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Calcula lags, função de autocorrelação amostral e banda de confiança 95%."""
    y = pd.Series(serie).dropna().to_numpy(dtype=float)
    T = len(y)
    nlags = min(int(nlags), T - 1)
    y_diff = y - np.mean(y)
    Hs = np.arange(nlags + 1)
    gamma_H = np.array([
        np.sum(y_diff * y_diff) / T if h == 0 else np.sum(y_diff[:-h] * y_diff[h:]) / T
        for h in Hs
    ])
    rho = gamma_H / gamma_H[0] if gamma_H[0] != 0 else np.zeros_like(gamma_H)
    ic = 1.96 / np.sqrt(T)
    return Hs, rho, float(ic)


def grafico_temporal(
    serie: pd.Series,
    datas: pd.Series,
    titulo: str = None,
    data_inicio: str = None,
    data_fim: str = None,
    y_max: int | float = None,
):
    """
    Plota o gráfico de uma coluna do dataframe ao longo do tempo.
    É possível definir o intervalo de tempo e altura máxima do gráfico para controlar a visualização.

    Args:
        serie (pd.Series): Série temporal a ser plotada.
        datas (pd.Series): Séries de datas correspondentes.
        titulo (str, optional): Título do gráfico. Defaults to None.
        data_inicio (str, optional): Data de início da visualização. Defaults to None.
        data_fim (str, optional): Data de fim da visualização. Defaults to None.
        y_max (int | float, optional): Altura máxima do gráfico. Defaults to None.
    """
    # FILTRO

    datas_filtradas, serie_filtrada = filtrar_intervalo_data(serie, datas, data_inicio, data_fim)

    # PLOT

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(datas_filtradas, serie_filtrada)

    if y_max is not None:
        ax.set_ylim(0, y_max)

    if titulo is not None:
        ax.set_title(titulo)

    plt.show()

def grafico_temporal_com_previsao(
    series_completo: pd.Series,
    datas_completo: pd.Series,
    previsoes: dict[str, pd.Series],
    datas_previsao: pd.Series,
    destaques: list[str] = None,
    titulo: str = None,
    data_inicio: str = None,
    data_fim: str = None,
    y_max: int | float = None,
):
    """
    Plota a série temporal real (em preto) junto com as previsões.
    Séries na lista 'destaques' ganham tons de azul; as demais ficam em cinza claro.
    """
    if destaques is None:
        destaques = []

    # FILTRO
    datas_filtradas, serie_filtrada = filtrar_intervalo_data(
        series_completo, datas_completo, data_inicio, data_fim
    )

    # Paleta simples com tons de azul bem distintos para os destaques
    tons_azul = ["#0052cc", "#00a3ff", "#002b80", "#66c2ff"]
    indice_azul = 0

    # PLOT
    fig, ax = plt.subplots(figsize=(12, 6))

    # Série real em preto
    ax.plot(
        datas_filtradas,
        serie_filtrada,
        label=r"$Y_t$ (Real)",
        color="black",
        linewidth=1.8,
        zorder=2,
    )

    # Previsões (destaques em azul por cima, secundárias em cinza ao fundo)
    for label, previsao in previsoes.items():
        if label in destaques:
            cor = tons_azul[indice_azul % len(tons_azul)]
            indice_azul += 1
            ax.plot(
                datas_previsao,
                previsao,
                label=label,
                color=cor,
                linewidth=2.2,
                zorder=3,
            )
        else:
            ax.plot(
                datas_previsao,
                previsao,
                label=label,
                color="gray",
                alpha=0.5,
                linewidth=1.2,
                zorder=1,
            )

    # Linha vertical separando treino e validação
    if len(datas_previsao) > 0:
        ax.axvline(
            x=datas_previsao.iloc[0],
            color="gray",
            alpha=0.6,
            linestyle="--",
            label="Início da Validação",
            zorder=0,
        )

    if y_max is not None:
        ax.set_ylim(0, y_max)

    if titulo is not None:
        ax.set_title(titulo, pad=35, fontsize=13)

    # Legenda posicionada logo acima do gráfico para não tampar os picos
    ax.legend(
        ncols=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        frameon=False,
    )

    plt.tight_layout()
    plt.show()


def grafico_ACF(
    serie: pd.Series,
    datas: pd.Series,
    titulo: str = None,
    data_inicio: str = None,
    data_fim: str = None,
    nlags: int = 30,
):
    """'
    Plota o gráfico de autocorrelação (ACF) de uma coluna do dataframe.

    Args:
        serie (pd.Series): Série temporal
        datas (pd.Series): Datas correspondentes à série
        titulo (str, optional): Título do gráfico. Defaults to None.
        data_inicio (str, optional): Data de início da visualização. Defaults to None.
        data_fim (str, optional): Data de fim da visualização. Defaults to None.
        nlags (int, optional): Número de lags a serem calculados. Defaults to 30.

    Returns:
        None
    """
    # FILTRO
    datas_filtradas, serie_filtrada = filtrar_intervalo_data(serie, datas, data_inicio, data_fim)

    # CÁLCULO DA ACF
    Hs, rho, intervalo_confianca = _acf_amostral(serie_filtrada, nlags)

    # Plotar o gráfico da ACF
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.stem(Hs, rho, basefmt="k-")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.fill_between(
        Hs, -intervalo_confianca, intervalo_confianca, color="blue", alpha=0.2
    )

    ax.set_title(titulo)
    ax.set_xlabel("Lag (h)")
    ax.set_ylabel(r"$\hat{\rho}(h)$")
    ax.set_ylim(-1.1, 1.1)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.show()


def grafico_PACF(
    serie: pd.Series,
    datas: pd.Series,
    titulo: str = None,
    data_inicio: str = None,
    data_fim: str = None,
    nlags: int = 30,
):
    """
    Plota o gráfico de autocorrelação parcial (PACF) de uma coluna do dataframe.

    Usa o algoritmo de Durbin-Levinson para calcular a PACF.

    Args:
        serie (pd.Series): Série temporal
        datas (pd.Series): Datas correspondentes à série
        titulo (str, optional): Título do gráfico. Defaults to None.
        data_inicio (str, optional): Data de início da visualização. Defaults to None.
        data_fim (str, optional): Data de fim da visualização. Defaults to None.
        nlags (int, optional): Número de lags a serem calculados. Defaults to 30.

    Returns:
        None
    """
    # FILTRO
    datas_filtradas, serie_filtrada = filtrar_intervalo_data(serie, datas, data_inicio, data_fim)

    # CÁLCULO DA PACF
    y = np.array(serie_filtrada.dropna())
    T = len(y)

    nlags = min(nlags, T - 1)
    y_diff = y - np.mean(y)

    Hs = np.arange(nlags + 1)
    gamma_H = []

    # Loop para calcular a autocovariância para cada lag
    for h in Hs:
        if h == 0:
            cov_h = np.sum(y_diff * y_diff) / T
        else:
            cov_h = np.sum(y_diff[:-h] * y_diff[h:]) / T
        gamma_H.append(cov_h)

    gamma_H = np.array(gamma_H)

    # Calcular a autocorrelação
    rho = gamma_H / gamma_H[0]

    # Algoritmo de Durbin-Levinson para obter o PACF
    pacf = np.zeros(nlags + 1)
    phi = np.zeros((nlags + 1, nlags + 1))

    pacf[0] = 1.0
    if nlags >= 1:
        pacf[1] = rho[1]
        phi[1, 1] = rho[1]

    for k in range(2, nlags + 1):
        # Cálculo da PACF para o lag k
        num = rho[k] - np.sum(phi[k - 1, 1:k] * rho[k - 1 : 0 : -1])
        den = 1.0 - np.sum(phi[k - 1, 1:k] * rho[1:k])
        phi[k, k] = num / den
        pacf[k] = phi[k, k]

        # Atualização dos coeficientes intermediários
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]

    # Ou pode ser usado o da biblioteca statsmodels
    # from statsmodels.tsa.stattools import pacf as sm_pacf
    # pacf = sm_pacf(y, nlags=nlags, method='ywm')

    # Plotar o gráfico da PACF
    intervalo_confianca = 1.96 / np.sqrt(T)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.stem(Hs, pacf, basefmt="k-")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.fill_between(
        Hs,
        -intervalo_confianca,
        intervalo_confianca,
        color="blue",
        alpha=0.2,
    )

    ax.set_title(titulo)
    ax.set_xlabel("Lag (h)")
    ax.set_ylabel(r"$\hat{\alpha}(h)$")
    ax.set_ylim(-1.1, 1.1)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.show()

def grafico_comparativo_metricas_por_modelo(resultados: list[dict]):
    """
    Gera um gráfico que compara as métricas de cada modelo em cada série.

    Args:
        resultados (list[dict]): Resultados com as métricas.
    """
    metricas_grafico = pd.DataFrame(resultados)
    ordem_preferida = [
        "media",
        "naive",
        "naive_sazonal",
        "drift",
        "sarima",
        "sarimax",
        "linear",
    ]
    modelos_presentes = set(metricas_grafico["modelo"].dropna())
    ordem_modelos = [
        modelo for modelo in ordem_preferida if modelo in modelos_presentes
    ]
    ordem_modelos.extend(
        modelo for modelo in metricas_grafico["modelo"].dropna().unique()
        if modelo not in ordem_modelos
    )
    nomes_modelos = [
        _NOMES_MODELOS.get(modelo, str(modelo)) for modelo in ordem_modelos
    ]
    series_grafico = ["store_total", "FOODS", "HOBBIES"]
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    fig.subplots_adjust(top=0.79, hspace=0.5, wspace=0.35)
    for linha, serie in enumerate(series_grafico):
        dados_serie = metricas_grafico.loc[
            metricas_grafico["series"] == serie
        ].set_index("modelo").reindex(ordem_modelos)
        for coluna, metrica in enumerate(["mae", "rmse", "mase"]):
            ax = axes[linha, coluna]
            valores = dados_serie[metrica].to_numpy()
            ordem_melhores = np.argsort(valores)
            cores = np.full(len(valores), "#94a3b8", dtype=object)
            if len(ordem_melhores) >= 1:
                cores[ordem_melhores[0]] = "#16827c"
            if len(ordem_melhores) >= 2:
                cores[ordem_melhores[1]] = "#d97706"

            barras = ax.barh(nomes_modelos, valores, color=cores)
            ax.invert_yaxis()
            ax.set_xlim(0, valores.max() * 1.25)
            ax.bar_label(barras, fmt="%.3f" if metrica == "mase" else "%.2f", padding=4)
            ax.set_title(f"{serie} — {metrica.upper()}", loc="left", fontweight="bold")
            ax.set_xlabel("Erro escalonado" if metrica == "mase" else "Vendas/dia")
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Erros de previsão na validação de 28 dias",
        fontsize=15,
        y=0.96,
    )
    POSICAO_SUBTITULO = 0.875
    legenda_subtitulo = [
        ("Menor é melhor • ", "#475569", "normal"),
        ("Verde", "#16827c", "bold"),
        (" = melhor • ", "#475569", "normal"),
        ("laranja", "#d97706", "bold"),
        (" = segundo melhor • ", "#475569", "normal"),
        ("cinza", "#94a3b8", "bold"),
        (" = demais • escalas próprias em cada painel", "#475569", "normal"),
    ]
    textos_subtitulo = [
        fig.text(
            0,
            POSICAO_SUBTITULO,
            texto,
            color=cor,
            fontweight=peso,
            fontsize=11,
        )
        for texto, cor, peso in legenda_subtitulo
    ]
    fig.canvas.draw()
    largura_total = sum(
        texto.get_window_extent(fig.canvas.get_renderer()).width
        for texto in textos_subtitulo
    )
    largura_figura = fig.bbox.width
    x_atual = (largura_figura - largura_total) / (2 * largura_figura)
    for texto in textos_subtitulo:
        texto.set_position((x_atual, POSICAO_SUBTITULO))
        x_atual += (
            texto.get_window_extent(fig.canvas.get_renderer()).width / largura_figura
        )
    Path("resultados").mkdir(exist_ok=True)
    fig.savefig("resultados/comparacao_metricas.png", dpi=160, bbox_inches="tight")
    plt.show()


def grafico_acf_residuos_modelos(
    residuos_serie: dict[str, pd.Series],
    titulo: str | None = None,
    nlags: int = 28,
):
    """Plota a ACF dos resíduos em grade 2x5 (um painel por modelo) com banda de 95%."""
    modelos = list(residuos_serie.keys())
    ncols = 5
    nrows = int(np.ceil(len(modelos) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows), sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, modelo in enumerate(modelos):
        ax = axes_flat[idx]
        Hs, rho, ic = _acf_amostral(residuos_serie[modelo], nlags)
        ax.stem(Hs, rho, basefmt="k-")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.fill_between(Hs, -ic, ic, color="blue", alpha=0.18)
        ax.set_title(_NOMES_MODELOS.get(modelo, modelo), fontweight="bold", fontsize=10)
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Lag (h)")
        if idx % ncols == 0:
            ax.set_ylabel(r"$\hat{\rho}(h)$")

    for ax in axes_flat[len(modelos) :]:
        ax.set_visible(False)

    if titulo is not None:
        fig.suptitle(titulo, fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()


def grafico_residuos_validacao_tempo(
    residuos_serie: dict[str, pd.Series],
    titulo: str | None = None,
):
    """Plota os resíduos out-of-sample (28 dias) ao longo do tempo em 2 painéis com escalas próprias."""
    baselines_e_sarima = ("media", "naive", "naive_sazonal", "drift", "sarima")
    covariaveis = ("sarimax", "linear", "arvore", "boosting", "rede")
    extras = [m for m in residuos_serie if m not in baselines_e_sarima and m not in covariaveis]

    grupos = [
        ("Baselines e SARIMA", [m for m in baselines_e_sarima if m in residuos_serie]),
        ("Modelos com covariáveis", [m for m in (*covariaveis, *extras) if m in residuos_serie]),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(13, 6.8), sharex=True)
    for ax, (subtitulo, lista_modelos) in zip(axes, grupos):
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        for modelo in lista_modelos:
            res = residuos_serie[modelo]
            ax.plot(
                res.index,
                res.to_numpy(dtype=float),
                marker="o",
                markersize=3.5,
                linewidth=1.5,
                label=_NOMES_MODELOS.get(modelo, modelo),
            )
        ax.set_title(subtitulo, loc="left", fontweight="bold", fontsize=11)
        ax.set_ylabel(r"Resíduo ($y_t - \hat{y}_t$)")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(ncols=min(len(lista_modelos), 5), loc="upper right", fontsize=9, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].tick_params(axis="x", rotation=25)
    if titulo is not None:
        fig.suptitle(titulo, fontsize=13, y=0.99)
    plt.tight_layout()
    plt.show()


def grafico_distribuicao_residuos_modelos(
    residuos_por_serie: dict[str, dict[str, pd.Series]],
    titulo: str = "Distribuição dos resíduos na validação (28 dias)",
):
    """Plota boxplots horizontais dos resíduos de validação por série (um painel por série)."""
    series = [s for s in ("store_total", "FOODS", "HOBBIES") if s in residuos_por_serie]
    if not series:
        series = list(residuos_por_serie.keys())

    fig, axes = plt.subplots(1, len(series), figsize=(5.2 * len(series), 5.2))
    axes_list = np.atleast_1d(axes).ravel()

    for ax, serie in zip(axes_list, series):
        modelos_res = residuos_por_serie[serie]
        modelos = list(modelos_res.keys())
        dados = [pd.Series(modelos_res[m]).dropna().to_numpy(dtype=float) for m in modelos]
        ax.boxplot(dados, vert=False, patch_artist=True, boxprops={"facecolor": "#cbd5e1"})
        ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.8)
        ax.set_yticks(range(1, len(modelos) + 1))
        ax.set_yticklabels([_NOMES_MODELOS.get(m, m) for m in modelos])
        ax.invert_yaxis()
        ax.set_title(serie, loc="left", fontweight="bold")
        ax.set_xlabel(r"Resíduo ($y_t - \hat{y}_t$)")
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(titulo, fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()
    
    
def grafico_comparacao_acf_pacf_erro_regressao(
    y_diff: pd.Series,
    eta_diff: pd.Series,
    res_sarimax: pd.Series,
    serie: str,
    nlags: int = 28,
):
    """Compara a ACF em 3 estágios: (1) nabla_7 y_t (SARIMA), (2) nabla_7 eta_t (após X_t), (3) resíduo SARIMAX."""
    paineis = [
        (r"1. $\nabla_7 y_t$ (sem covariáveis)", y_diff),
        (r"2. $\nabla_7 \hat{\eta}_t$ (erro após regressão em $X_t$)", eta_diff),
        (r"3. $\hat{\varepsilon}_t$ (resíduo final do SARIMAX)", res_sarimax),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for ax, (subtitulo, s) in zip(axes, paineis):
        Hs, rho, ic = _acf_amostral(s, nlags)
        ax.stem(Hs, rho, basefmt="k-")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.fill_between(Hs, -ic, ic, color="blue", alpha=0.18)
        ax.set_title(subtitulo, fontweight="bold", fontsize=10)
        ax.set_xlabel("Lag (h)")
        ax.set_ylim(-1.05, 1.05)
    axes[0].set_ylabel(r"$\hat{\rho}(h)$")
    fig.suptitle(f"{serie} — Dependência temporal: série vs. erro com covariáveis vs. SARIMAX", fontsize=12)
    plt.tight_layout()
    plt.show()


def grafico_residuo_com_covariaveis_tempo(
    residuo: pd.Series,
    X_alinhado: pd.DataFrame,
    serie: str,
    col_continua: str | None = None,
    col_snap: str | None = None,
    cols_evento: list[str] | None = None,
    ultimos_dias: int = 180,
):
    """Plota o resíduo do SARIMAX ao longo do tempo destacando covariáveis binárias e alinhando uma contínua."""
    e = pd.Series(residuo).dropna().iloc[-ultimos_dias:]
    X = X_alinhado.loc[e.index]

    tem_continua = col_continua is not None and col_continua in X.columns
    nrows = 2 if tem_continua else 1
    fig, axes = plt.subplots(
        nrows, 1, figsize=(14, 3.8 * nrows), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]} if tem_continua else None,
    )
    ax0 = axes[0] if tem_continua else axes

    ax0.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
    ax0.plot(e.index, e.to_numpy(dtype=float), color="#1e293b", linewidth=1.2, label=r"Resíduo SARIMAX ($\hat{\varepsilon}_t$)")

    # Faixas verticais nos dias de SNAP
    if col_snap and col_snap in X.columns:
        dias_snap = X.index[X[col_snap] > 0]
        for i, d in enumerate(dias_snap):
            ax0.axvspan(d, d + pd.Timedelta(days=1), color="#38bdf8", alpha=0.15, label="SNAP ativo" if i == 0 else None)

    # Marcadores nos dias de evento
    if cols_evento:
        cols_ok = [c for c in cols_evento if c in X.columns]
        if cols_ok:
            ativo_ev = X[cols_ok].sum(axis=1) > 0
            ax0.scatter(
                e.index[ativo_ev],
                e.loc[ativo_ev],
                color="#dc2626",
                s=36,
                zorder=4,
                label="Dia com evento",
            )

    ax0.set_title(f"{serie} — Resíduo do SARIMAX junto com covariáveis (últimos {len(e)} dias do treino)", fontweight="bold")
    ax0.set_ylabel(r"Resíduo ($\hat{\varepsilon}_t$)")
    ax0.legend(loc="upper right", frameon=False, ncols=3)

    if tem_continua:
        ax1 = axes[1]
        ax1.plot(X.index, X[col_continua].to_numpy(dtype=float), color="#0f766e", linewidth=1.4)
        ax1.set_ylabel(col_continua)
        ax1.set_title(f"Covariável contínua: {col_continua}", loc="left", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.show()


def grafico_ccf_residuo_covariaveis(
    df_ccfs: dict[str, pd.DataFrame],
    titulo: str = "Correlação cruzada (CCF) entre resíduo do SARIMAX e covariáveis",
):
    """Plota grade de CCF(e_t, X_{t-k}) para várias covariáveis.

    k > 0: efeito passado da covariável | k < 0: efeito futuro (véspera).
    """
    nomes = list(df_ccfs.keys())
    ncols = min(3, len(nomes))
    nrows = int(np.ceil(len(nomes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.2 * nrows), sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, nome in zip(axes_flat, nomes):
        df = df_ccfs[nome]
        ax.stem(df["lag"], df["ccf"], basefmt="k-")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="#dc2626", linestyle=":", linewidth=1.0, alpha=0.7)
        ic = float(df["ic"].iloc[0])
        ax.fill_between(df["lag"], -ic, ic, color="blue", alpha=0.18)
        ax.set_title(nome, fontweight="bold", fontsize=10)
        ax.set_xlabel("Lag k (k>0: X passado | k<0: X futuro)")

    for ax in axes_flat[len(nomes):]:
        ax.set_visible(False)

    axes_flat[0].set_ylabel(r"$\mathrm{Corr}(\hat{\varepsilon}_t, X_{t-k})$")
    fig.suptitle(titulo, fontsize=12, y=1.02)
    plt.tight_layout()
    plt.show()


def grafico_erro_por_covariavel(
    residuo: pd.Series,
    X_alinhado: pd.DataFrame,
    serie: str,
    col_continua: str | None = None,
    col_binaria: str | None = None,
    cols_dia_semana: list[str] | None = None,
):
    """Plota a relação direta do resíduo com (1) variável contínua, (2) binária (ex. SNAP) e (3) dia da semana."""
    e = pd.Series(residuo).dropna()
    X = X_alinhado.loc[e.index]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    # 1) Dispersão contra covariável contínua + tendência por quantis
    if col_continua and col_continua in X.columns:
        x = X[col_continua].astype(float)
        axes[0].scatter(x, e, alpha=0.25, s=12, color="#334155")
        bins = pd.qcut(x, q=min(10, x.nunique()), duplicates="drop")
        medias = e.groupby(bins, observed=False).mean()
        centros = x.groupby(bins, observed=False).mean()
        axes[0].plot(centros, medias, color="#dc2626", marker="o", linewidth=2, label="Média por faixa")
        axes[0].axhline(0, color="black", linestyle="--", linewidth=0.9)
        axes[0].set_title(f"Erro vs. {col_continua}", fontweight="bold")
        axes[0].set_xlabel(col_continua)
        axes[0].set_ylabel(r"Resíduo ($\hat{\varepsilon}_t$)")
        axes[0].legend(frameon=False)

    # 2) Boxplot para variável binária (ex.: SNAP)
    if col_binaria and col_binaria in X.columns:
        g0 = e[X[col_binaria] == 0].to_numpy()
        g1 = e[X[col_binaria] == 1].to_numpy()
        axes[1].boxplot([g0, g1], tick_labels=[f"{col_binaria}=0", f"{col_binaria}=1"], patch_artist=True, boxprops={"facecolor": "#cbd5e1"})
        axes[1].axhline(0, color="#dc2626", linestyle="--", linewidth=1.0)
        axes[1].set_title(f"Erro por {col_binaria}", fontweight="bold")

    # 3) Erro médio por dia da semana (a partir do índice datetime do resíduo)
    dias_pt = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
    dow = pd.to_datetime(e.index).dayofweek
    grupos_dow = [e[dow == d].to_numpy() for d in range(7)]
    axes[2].boxplot(grupos_dow, tick_labels=dias_pt, patch_artist=True, boxprops={"facecolor": "#cbd5e1"})
    axes[2].axhline(0, color="#dc2626", linestyle="--", linewidth=1.0)
    axes[2].set_title("Erro por dia da semana", fontweight="bold")

    fig.suptitle(f"{serie} — Relação do resíduo do SARIMAX com covariáveis", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.show()
    
def grafico_comparacao_residuos_mle(
    res_false: pd.Series,
    res_mle: pd.Series,
    serie: str,
    nlags: int = 28,
):
    """Plota lado a lado a série de resíduos e a ACF para mle_regression=False vs. True."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 7))
    pares = [
        ("mle_regression=False (filtro de Kalman difuso)", res_false),
        ("mle_regression=True (estimação conjunta MLE)", res_mle),
    ]

    for col_idx, (titulo_col, s_res) in enumerate(pares):
        ax_ts = axes[0, col_idx]
        ax_ts.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
        ax_ts.plot(s_res.index, s_res.to_numpy(dtype=float), color="#1e293b", linewidth=0.9)
        ax_ts.set_title(f"{serie} — {titulo_col}", fontweight="bold", fontsize=10)
        ax_ts.set_ylabel(r"Resíduo ($\hat{\varepsilon}_t$)")
        ax_ts.grid(True, linestyle="--", alpha=0.3)

        ax_acf = axes[1, col_idx]
        Hs, rho, ic = _acf_amostral(s_res, nlags=nlags)
        ax_acf.stem(Hs, rho, basefmt="k-")
        ax_acf.axhline(0, color="black", linewidth=0.8)
        ax_acf.fill_between(Hs, -ic, ic, color="blue", alpha=0.18)
        ax_acf.set_xlabel("Lag (h)")
        ax_acf.set_ylabel(r"$\hat{\rho}(h)$")
        ax_acf.set_ylim(-1.05, 1.05)
        ax_acf.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.show()