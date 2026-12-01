"""Seleção de covariáveis por stepwise de grupos, no backtest dentro do treino.

Uso, a partir da raiz do repositório:

    python selecao_covariaveis.py linear [--k 12]
    python selecao_covariaveis.py sarimax arvore boosting --k 6

Para cada família, grava resultados/selecao_covariaveis_<familia>.csv com todas
as avaliações do stepwise (ver model_checking.selecionar_covariaveis). Os
hiperparâmetros de cada família ficam fixos nos valores de src/config.py
durante a seleção. A validação (2016-03-28 a 2016-04-24) não é usada.
"""

import argparse
import time
import warnings

import src.config as config
import src.features as features
import src.model_checking as model_checking
import src.models as models


def construtor(familia: str):
    """Devolve f(tab_tr, tab_val, excluir) -> func(s, h) para a família."""
    if familia == "linear":
        d = config.LINEAR_DICT
        return lambda tr, val, excluir: (
            lambda s, n: models.linear(
                s, n, tr, val,
                tipo=d[s.name][0], alpha=d[s.name][1], estrategia=d[s.name][2],
                excluir=excluir,
            )
        )
    if familia == "sarimax":
        d = config.SARIMAX_DICT
        return lambda tr, val, excluir: (
            lambda s, n: models.sarimax(
                s, order=d[s.name][0], seasonal_order=d[s.name][1], n=n,
                tabela_treino=tr, tabela_validacao=val, excluir=excluir,
            )
        )
    if familia == "arvore":
        d = config.ARVORE_DICT
        return lambda tr, val, excluir: (
            lambda s, n: models.arvore(
                s, n, tr, val,
                tipo=d[s.name][0], max_depth=d[s.name][1], min_samples_leaf=d[s.name][2],
                n_estimators=d[s.name][3], estrategia=d[s.name][4], excluir=excluir,
            )
        )
    if familia == "boosting":
        d = config.BOOSTING_DICT
        return lambda tr, val, excluir: (
            lambda s, n: models.boosting(
                s, n, tr, val,
                tipo=d[s.name][0], n_estimators=d[s.name][1], learning_rate=d[s.name][2],
                max_depth=d[s.name][3], estrategia=d[s.name][4], excluir=excluir,
            )
        )
    raise ValueError(f"família sem seleção de covariáveis: {familia!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("familias", nargs="+", choices=["linear", "sarimax", "arvore", "boosting"])
    parser.add_argument("--k", type=int, default=12, help="número de janelas do backtest")
    parser.add_argument(
        "--series", nargs="+", choices=config.SERIES, default=config.SERIES,
        help="séries a rodar; com uma só, o arquivo ganha o nome da série (para rodar em paralelo)",
    )
    args = parser.parse_args()

    tabela_treino, _ = features.montar_treino_e_validacao()
    sufixo = "" if args.series == config.SERIES else "_" + "_".join(args.series)

    for familia in args.familias:
        inicio = time.time()
        print(f"=== {familia} (k={args.k}, tol={config.TOL_SELECAO_COVARIAVEIS})", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df, escolhidos = model_checking.selecionar_covariaveis(
                construtor(familia), tabela_treino, args.series, k=args.k
            )
        df.insert(0, "k", args.k)
        df.to_csv(f"resultados/selecao_covariaveis_{familia}{sufixo}.csv", index=False)
        print(f"{familia}: {escolhidos} ({time.time() - inicio:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
