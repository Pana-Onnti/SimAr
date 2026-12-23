"""La vara correcta para consumo: repetir el trimestre anterior de la EPH, no el mismo trimestre del año anterior. Sin API.

Arma la serie nacional de V13 a V17 desde 2016 y compara: (1) las dos varas, (2) el piloto "ancla-contraste" contra la vara
del trimestre anterior, (3) si el salario, los precios o el crédito mejoran esa vara (origen móvil, 21 trimestres).

    # data/raw/: eph/EPH_usu_*_txt.zip, serie_ipc_divisiones.csv, indice_salarios.csv, serie_supermercados.xlsx (INDEC); antes, preparar_credito_bcra.py
    python scripts/vara_trimestral.py            # evalúa con la serie ya guardada
    python scripts/vara_trimestral.py --armar    # rehace la serie desde los zips
"""
import json
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import openpyxl
import pandas as pd
from piloto_contraste import AJUSTE, EXAMEN, RAIZ, SALIDA, D, V, cambio
from preparar_contraste_eph import fila

RAW, SERIE = RAIZ / "data/raw", RAIZ / "data/contraste/eph_nacional_2016_2026.csv"
VS = list(V)
rng = np.random.default_rng(0)


def trimestre(f) -> dict:
    m = re.search(r"usu_(\d).*?(20\d\d)", f.name)
    z = zipfile.ZipFile(f)
    nombre = next(n for n in z.namelist() if "hogar_" in n.lower().split("/")[-1])
    with z.open(nombre) as g:
        h = pd.read_csv(g, sep=";", decimal=",", low_memory=False, encoding="latin-1")
    h.columns = [c.strip().upper() for c in h.columns]
    h = h[h.REALIZADA == 1]
    d = {"anio": int(m[2]), "trim": int(m[1]), "hogares": len(h)}
    for v in VS:
        r = fila(h, v)
        d[v], d[f"se_{v}"] = r["pct_si"], round(r["margen_pp"] / 1.96, 2)
    return d


def economia(cambios=True) -> pd.DataFrame:
    """Nivel o cambio trimestral del uso de tarjeta en supermercados (% de las ventas), del salario real y de la inflación mensual."""
    hoja = openpyxl.load_workbook(RAW / "serie_supermercados.xlsx", data_only=True, read_only=True)["Cuadro 4."]
    filas = [[c for c in x if c is not None] for x in hoja.iter_rows(values_only=True) if hasattr(x[0], "year")]
    s = pd.DataFrame(filas).set_index(0)  # 1 = ventas totales, 6 = tarjetas de crédito
    s = s.astype(float).groupby(pd.PeriodIndex(s.index, freq="Q")).sum()
    i = pd.read_csv(RAW / "serie_ipc_divisiones.csv", sep=";", encoding="latin-1", dtype=str)
    i = i[(i.Codigo == "0") & (i.Region == "Nacional")]
    ipc = pd.Series(i.Indice_IPC.str.replace(",", ".").astype(float).to_numpy(),
                    index=pd.PeriodIndex(i.Periodo.str[:4] + "-" + i.Periodo.str[4:], freq="M"))
    w = pd.read_csv(RAW / "indice_salarios.csv", sep=";", decimal=",")
    w = pd.Series(w.IS_total_registrado.to_numpy(float), index=pd.PeriodIndex(pd.to_datetime(w.periodo, dayfirst=True), freq="M"))
    q = lambda x: x.groupby(x.index.asfreq("Q")).mean()  # noqa: E731
    x = pd.DataFrame({"tarjeta": 100 * s[6] / s[1], "salario": q(100 * np.log((w / ipc).dropna())),
                      "precios": q(100 * np.log(ipc).diff())})
    if not cambios:
        return x
    x = x.diff()
    c = pd.read_csv(RAIZ / "data/contraste/credito_bcra.csv")  # el saldo ya viene como cambio; la tasa se diferencia
    c.index = pd.PeriodIndex([f"{a}Q{t}" for a, t in zip(c.anio, c.trim)], freq="Q")
    return x.assign(personales=c.personales_real_var, tasa=c.tasa_personales.diff())


def informe(nombre, e, ref):
    """Error medio y diferencia contra la vara, remuestreando trimestres enteros (filas)."""
    d = (np.abs(e) - np.abs(ref)).mean(axis=1)
    lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(axis=1), [2.5, 97.5])
    print(f"  {nombre:52s} error {np.abs(e).mean():.2f} | diferencia {d.mean():+.2f} [{lo:+.2f}; {hi:+.2f}]")


def main():
    if "--armar" in sys.argv:
        with ProcessPoolExecutor(4) as ex:
            d = pd.DataFrame(ex.map(trimestre, sorted((RAW / "eph").glob("*.zip"))))
        d.sort_values(["anio", "trim"]).to_csv(SERIE, index=False)
    h = pd.read_csv(SERIE)
    h.index = pd.PeriodIndex([f"{a}Q{t}" for a, t in zip(h.anio, h.trim)], freq="Q")
    y, dy = h[VS], h[VS].diff()
    print("Error medio de repetir: trimestre anterior / mismo trimestre del año anterior")
    for a in ("2017Q2", "2023Q1", "2025Q2"):
        print(f"  {a} a {y.index[-1]}: {dy[a:].abs().stack().mean():.2f} / {(y - y.shift(4))[a:].abs().stack().mean():.2f}")

    print("\nPiloto ancla-contraste en sus 5 trimestres de examen, contra repetir el trimestre anterior")
    q = [json.loads(x) for x in SALIDA.read_text(encoding="utf-8").splitlines()]
    c = pd.DataFrame([{"b": r["brazo"], "a": r["par"][0], "t": r["par"][1], **cambio({**r, "par": tuple(r["par"])}, r["r"])} for r in q])
    m = c.groupby(["b", "a", "t"])[VS].mean()
    previo = lambda p: (p[0] + 1, p[1] - 1) if p[1] > 1 else (p[0], 4)  # noqa: E731
    tabla = lambda ps, f: D.loc[[f(p) for p in ps], VS].to_numpy(float)  # noqa: E731
    (y0, q0, a0), (y1, q1, a1) = [[tabla(ps, f) for f in (lambda p: (p[0] + 1, p[1]), previo, lambda p: p)] for ps in (AJUSTE, EXAMEN)]
    informe("repetir el trimestre anterior", q1 - y1, q1 - y1)
    informe("repetir el mismo trimestre del año anterior", a1 - y1, q1 - y1)
    for b in ("contraste", "nivel"):
        l0, l1 = m.loc[b].loc[AJUSTE].to_numpy(), m.loc[b].loc[EXAMEN].to_numpy()
        lam = np.clip((l0 * (y0 - a0)).sum() / (l0**2).sum(), 0, 1)
        informe(f"{b}: año anterior + lambda x cambio", a1 + lam * l1 - y1, q1 - y1)
        z0, z1 = a0 + lam * l0 - q0, a1 + lam * l1 - q1
        k = np.clip((z0 * (y0 - q0)).sum() / (z0**2).sum(), 0, 1)
        informe(f"{b}: trimestre anterior corregido {100 * k:.0f}% hacia el modelo", q1 + k * z1 - y1, q1 - y1)

    print("\nSin modelo de lenguaje, 2T 2021 a 2T 2026: ¿los datos económicos mejoran la vara?")
    x = economia()
    prueba = dy.loc["2021Q2":].index
    for nombre, cols in {"salario y precios": ["salario", "precios"], "tarjeta": ["tarjeta"],
                         "saldo y tasa de personales": ["personales", "tasa"], "todos": list(x)}.items():
        e = []
        for p in prueba:
            tr = dy.index.intersection(x[cols].dropna().index)
            tr = tr[(tr < p) & (tr >= pd.Period("2017Q2"))]
            a, sd = x.loc[tr, cols].to_numpy(), x.loc[tr, cols].std(ddof=0).to_numpy()
            a = a / sd
            coef = np.linalg.solve(a.T @ a + len(tr) / 4 * np.eye(len(cols)), a.T @ dy.loc[tr].to_numpy())
            e.append(x.loc[p, cols].to_numpy() / sd @ coef - dy.loc[p].to_numpy())
        informe(nombre, np.array(e), dy.loc[prueba].to_numpy())


if __name__ == "__main__":
    main()
