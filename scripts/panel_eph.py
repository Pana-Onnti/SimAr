"""¿Lo que hizo un hogar hace un año predice lo que hace hoy? Panel de la EPH, sin llamar a la API.

La EPH vuelve a la misma vivienda un año después. Se entrena con pares 2024 -> 2025 de los 31 aglomerados y se examina con
pares 2025 -> 2026 (1T y 2T), sin viviendas compartidas. Todo lo que usa el modelo es del año anterior.

    python scripts/perfiles_eph.py --bajar   # una vez, baja los zips
    python scripts/panel_eph.py

Regla fijada antes de correr (23/12/2026): la conducta previa sirve si, sumando las 5 preguntas, baja el error cuadrático
(Brier) respecto de conocer solo la tasa local del año anterior, con todo el IC 95% (bootstrap por vivienda) sobre cero.
"""
import numpy as np
import pandas as pd
from perfiles_eph import CLAVE, CONSTRUCCION, EXAMEN, PREGUNTAS, RAIZ, RIO_CUARTO, cargar, dummies, logistica

V = list(PREGUNTAS)
PERFIL = ["sexo", "edad", "educ", "situacion", "cobertura", "dec", "inquilino", "ninos", "tam"]


def hogares(q) -> pd.DataFrame:
    d = cargar(*q)
    d = d[d.CH03 == 1].drop_duplicates(CLAVE).copy()
    d["dec"] = pd.cut(d.decil, [0, 2, 4, 6, 8, 10]).astype(str)
    d["ninos"], d["tam"] = d.IX_MEN10 > 0, d.IX_TOT.clip(upper=5)
    return d[d[V].isin([1, 2]).all(axis=1)]


def par(antes: pd.DataFrame, hoy: pd.DataFrame) -> pd.DataFrame:
    """Hogares presentes los dos años. Se pide el mismo jefe o jefa (sexo igual, edad +0 a +2) para no mezclar hogares."""
    for v in V:  # tasa local del año anterior, con todos los hogares del aglomerado
        r = (antes[v] == 1).mul(antes.PONDERA).groupby(antes.AGLOMERADO).sum() / antes.groupby("AGLOMERADO").PONDERA.sum()
        r = r.clip(0.005, 0.995)
        antes[f"tasa_{v}"] = antes.AGLOMERADO.map(r)
    m = antes.merge(hoy[CLAVE + V + ["PONDERA", "CH04", "CH06"]], on=CLAVE, suffixes=("", "_hoy"), validate="1:1")
    ok = (m.CH04 == m.CH04_hoy) & (m.CH06_hoy - m.CH06).between(0, 2)
    print(f"{antes.anio.iloc[0]}T{antes.trim.iloc[0]}: {len(m)} hogares en ambos años, {ok.mean():.0%} con el mismo jefe o jefa")
    return m[ok]


def main(reps=1000):
    rng = np.random.default_rng(20261223)
    H = {q: hogares(q) for q in CONSTRUCCION + EXAMEN}
    ex = pd.concat([par(H[(2025, t)], H[(2026, t)]) for t in (1, 2)], ignore_index=True)
    tr = pd.concat([par(H[(2024, t)], H[(2025, t)]) for t in (1, 2, 3, 4)], ignore_index=True)
    tr = tr[~tr.CODUSU.isin(set(ex.CODUSU))].reset_index(drop=True)
    print(f"entrenamiento {len(tr)} pares, examen {len(ex)} (Río Cuarto {(ex.AGLOMERADO == RIO_CUARTO).sum()})")

    lag = {i: pd.DataFrame({v: (d[v] == 1).astype(float) for v in V}) for i, d in (("tr", tr), ("ex", ex))}
    perf = {"tr": dummies(tr, PERFIL)}
    perf["ex"] = dummies(ex, PERFIL).reindex(columns=perf["tr"].columns, fill_value=0)
    pred, err, y = {}, {}, {}
    for v in V:
        ytr, yex = (tr[f"{v}_hoy"] == 1).to_numpy(float), (ex[f"{v}_hoy"] == 1).to_numpy(float)
        y[v] = yex
        lt = {i: np.log(d[f"tasa_{v}"] / (1 - d[f"tasa_{v}"])).to_numpy()[:, None] for i, d in (("tr", tr), ("ex", ex))}
        X = {"solo tasa local": lambda i: lt[i],
             "perfil": lambda i: np.c_[lt[i], perf[i]],
             "misma conducta hace un año": lambda i: np.c_[lt[i], lag[i][v]],
             "las 5 conductas": lambda i: np.c_[lt[i], lag[i]],
             "5 conductas + perfil": lambda i: np.c_[lt[i], lag[i], perf[i]]}
        pred["repetir tasa local", v] = ex[f"tasa_{v}"].to_numpy()
        for k, f in X.items():
            b = logistica(f("tr"), ytr, tr.PONDERA_hoy.to_numpy(float), l2=5.0)
            pred[k, v] = 1 / (1 + np.exp(-np.c_[np.ones(len(ex)), f("ex")] @ b))
        for k in ["repetir tasa local", *X]:
            err[k, v] = (pred[k, v] - yex) ** 2
    modelos = list(dict.fromkeys(k for k, _ in pred))

    filas = []
    for ambito, m in {"31 aglomerados": np.ones(len(ex), bool), "Río Cuarto": (ex.AGLOMERADO == RIO_CUARTO).to_numpy()}.items():
        w = ex.PONDERA_hoy.to_numpy(float)[m]
        viv = pd.factorize(ex.CODUSU[m])[0]
        n = viv.max() + 1
        W = np.stack([w] + [w * np.bincount(rng.integers(0, n, n), minlength=n)[viv] for _ in range(reps)])
        for preg in ["todas", *V]:
            vs = V if preg == "todas" else [preg]
            base = W @ sum(err["solo tasa local", v] for v in vs)[m]
            for k in modelos:
                s = 100 * (1 - (W @ sum(err[k, v] for v in vs)[m]) / base)
                filas.append({"ambito": ambito, "hogares": int(m.sum()), "pregunta": PREGUNTAS.get(preg, preg), "modelo": k,
                              "mejora_pct": s[0], "ic_lo": np.percentile(s[1:], 2.5), "ic_hi": np.percentile(s[1:], 97.5)})
    t = pd.DataFrame(filas).round(1)
    t.to_csv(RAIZ / "data/contraste/panel_eph_mejora.csv", index=False)
    print(t[t.pregunta == "todas"].to_string(index=False))
    print(t[t.modelo == "misma conducta hace un año"].to_string(index=False))

    print("\nPersistencia: % que dice sí hoy, según lo que dijo hace un año")
    pers = []
    for a, m in {"31 aglomerados": ex.AGLOMERADO > 0, "Río Cuarto": ex.AGLOMERADO == RIO_CUARTO}.items():
        for v in V:
            s = (ex[v] == 1) & m
            nn = (ex[v] == 2) & m
            pr = lambda q: 100 * np.average(y[v][q], weights=ex.PONDERA_hoy[q])  # noqa: E731, B023
            pers.append({"ambito": a, "pregunta": PREGUNTAS[v], "n_si_antes": int(s.sum()), "si_hoy_si_antes": pr(s), "si_hoy_no_antes": pr(nn)})
    pers = pd.DataFrame(pers).round(1)
    pers.to_csv(RAIZ / "data/contraste/panel_eph_persistencia.csv", index=False)
    print(pers.to_string(index=False))

    # Totales: 30 celdas (sexo x 3 edades x pregunta). IC de la diferencia contra repetir la celda del año anterior.
    G = pd.get_dummies(ex.sexo + " " + ex.edad).to_numpy(float)
    w0, w1 = ex.PONDERA.to_numpy(float), ex.PONDERA_hoy.to_numpy(float)
    viv = pd.factorize(ex.CODUSU)[0]
    n = viv.max() + 1
    M = np.stack([np.ones(len(ex))] + [np.bincount(rng.integers(0, n, n), minlength=n)[viv] for _ in range(reps)])
    cel = lambda x, w: np.stack([(M * (w * x)) @ g / ((M * w) @ g) * 100 for g in G.T])  # noqa: E731
    real = {v: cel(y[v], w1) for v in V}
    mae = lambda f, w: np.mean([np.abs(cel(f(v), w) - real[v]) for v in V], axis=(0, 1))  # noqa: E731
    ref = mae(lambda v: (ex[v] == 1).to_numpy(float), w0)
    tot = [{"modelo": "repetir la celda de hace un año", "error_pp": ref[0], "dif_lo": 0.0, "dif_hi": 0.0}]
    for k in modelos:
        e = mae(lambda v: pred[k, v], w1)  # noqa: B023
        lo, hi = np.percentile((e - ref)[1:], [2.5, 97.5])
        tot.append({"modelo": k, "error_pp": e[0], "dif_lo": lo, "dif_hi": hi})
    tot = pd.DataFrame(tot).round(2)
    tot.to_csv(RAIZ / "data/contraste/panel_eph_totales.csv", index=False)
    print("\nTotales: error medio en 30 celdas, 31 aglomerados")
    print(tot.to_string(index=False))


if __name__ == "__main__":
    main()
