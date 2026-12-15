"""Backtest real (sin agentes todavía): ¿qué tan bien predicen las líneas de base
el voto presidencial 2023 por circuito en el departamento Río Cuarto?

Esto fija la vara que SimAR tiene que superar. Usa el mismo split congelado por hash.

    python scripts/backtest_dine.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from simar.evaluacion import congelar, split_test  # noqa: E402

NO_POSITIVOS = {"EN BLANCO", "BLANCO", "NULO", "RECURRIDO", "IMPUGNADO", "COMANDO"}
B23 = {"LA LIBERTAD AVANZA": "LLA", "HACEMOS POR NUESTRO PAIS": "HNP",
       "JUNTOS POR EL CAMBIO": "JxC", "UNION POR LA PATRIA": "UxP"}
B19 = {"JUNTOS POR EL CAMBIO": "JxC19", "FRENTE DE TODOS": "FdT19", "CONSENSO FEDERAL": "CF19"}
EPS = 1e-4


def shares(ruta, mapa):
    d = pd.read_csv(ruta, dtype={"circuito": str})
    d = d[~d["agrupacion_o_tipo"].isin(NO_POSITIVOS)]
    d["bloque"] = d["agrupacion_o_tipo"].map(mapa).fillna("Otros")
    t = d.pivot_table(index="circuito", columns="bloque", values="votos", aggfunc="sum", fill_value=0)
    electores = d.groupby("circuito")["electores"].first()
    return t.div(t.sum(axis=1), axis=0), electores, t.sum(axis=1)


def log_ratio(p):
    lp = np.log(p.clip(EPS).to_numpy())
    return lp[:, :-1] - lp[:, [-1]]


def desde_lr(z, cols, idx):
    z = np.column_stack([z, np.zeros(len(z))])
    e = np.exp(z - z.max(1, keepdims=True))
    return pd.DataFrame(e / e.sum(1, keepdims=True), columns=cols, index=idx)


def elegir_lambda(X, Z, grilla=(0.1, 1, 3, 10, 30, 100, 300)):
    def loo(lam):
        err = 0.0
        for i in range(len(X)):
            m = np.arange(len(X)) != i
            B = np.linalg.solve(X[m].T @ X[m] + lam * np.eye(X.shape[1]), X[m].T @ Z[m])
            err += ((X[i] @ B - Z[i]) ** 2).sum()
        return err
    return min(grilla, key=loo)


def mae(pred, real, w):
    err = (pred - real).abs().mean(axis=1) * 100
    return float(err.mean()), float(np.average(err, weights=w))


def main():
    s23, elect, votos23 = shares(RAIZ / "data/dine_rio_cuarto_2023.csv", B23)
    s19, _, _ = shares(RAIZ / "data/dine_rio_cuarto_2019.csv", B19)
    cols = ["LLA", "HNP", "JxC", "UxP", "Otros"]
    s23 = s23[cols]
    comunes = s23.index.intersection(s19.index)
    s23, s19 = s23.loc[comunes], s19.loc[comunes]

    test = split_test(list(comunes), sal="simar-rc-dine-v1")
    huella = congelar(test, RAIZ / "splits" / "test_dine_rio_cuarto.txt")
    train = [c for c in comunes if c not in test]
    test = sorted(test)
    w = votos23.loc[test]

    res = {}
    # 1) Promedio del departamento (ponderado) estimado en train.
    prom = (s23.loc[train].mul(votos23.loc[train], axis=0).sum() / votos23.loc[train].sum())
    res["Promedio del departamento (train)"] = pd.DataFrame([prom] * len(test), index=test)
    # 2) Transferencia ecológica 2019 -> 2023: ridge en log-ratios, ajustado en train.
    X = np.column_stack([np.ones(len(comunes)), log_ratio(s19[["JxC19", "FdT19", "CF19", "Otros"]])])
    X = pd.DataFrame(X, index=comunes)
    Z = log_ratio(s23)
    tr = comunes.isin(train)
    B = np.linalg.solve(X[tr].T @ X[tr] + 1e-2 * np.eye(X.shape[1]), X[tr].T @ Z[tr])
    res["Elección 2019 -> 2023 (regresión, train)"] = desde_lr(X.loc[test].to_numpy() @ B, cols, test)

    # 3) Regresión censal (Censo 2022 por circuito) y 4) censo + 2019. Ridge, train.
    censo = pd.read_csv(RAIZ / "data/censo_circuitos_rio_cuarto.csv", dtype={"circuito": str}).set_index("circuito")
    vars_c = ["p_superior", "nbi", "informalidad", "p_50+", "rural", "sin_cobertura"]
    C = censo.loc[comunes, vars_c]
    C = (C - C.loc[train].mean()) / C.loc[train].std()
    for nombre, M in {"Regresión censal 2022 (train)": C,
                      "Censo 2022 + elección 2019 (train)": pd.concat([C, X.iloc[:, 1:]], axis=1)}.items():
        Md = np.column_stack([np.ones(len(M)), M.to_numpy()])
        lam = elegir_lambda(Md[tr], Z[tr])  # validación cruzada dejando uno afuera, solo train
        Bc = np.linalg.solve(Md[tr].T @ Md[tr] + lam * np.eye(Md.shape[1]), Md[tr].T @ Z[tr])
        print(f"{nombre}: lambda elegido en train = {lam}")
        res[nombre] = desde_lr(Md[~tr] @ Bc, cols, comunes[~tr])

    print(f"Departamento Río Cuarto, presidente 2023 (generales, provisorio). "
          f"{len(comunes)} circuitos; test congelado {len(test)} (huella {huella}), train {len(train)}.\n")
    filas = {k: dict(zip(["MAE_pp", "MAE_ponderado_pp"], mae(v[cols], s23.loc[test], w))) for k, v in res.items()}
    tabla = pd.DataFrame(filas).T.round(2)
    print(tabla.to_string())
    print("\nResultado real en test (ponderado):")
    print((s23.loc[test].mul(w, axis=0).sum() / w.sum() * 100).round(1).to_string())
    (RAIZ / "resultados").mkdir(exist_ok=True)
    tabla.to_csv(RAIZ / "resultados" / "backtest_dine_bases.csv")


if __name__ == "__main__":
    main()
