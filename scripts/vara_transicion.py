"""¿La vara "elección anterior" es justa? Gratis: usa respuestas guardadas de `valores_opc2` y no toca el holdout limpio.

La base del repo es una regresión 2023 -> 2025 en log-ratios. Tiene dos problemas:
1. Aprende con resultados de 2025 de otros circuitos. Los agentes no ven ninguno. En octubre de 2027 tampoco va a
   haber ninguno antes de votar, así que mide cuánto se puede interpolar, no cuánto se puede pronosticar.
2. Se ajusta con todos los circuitos iguales y se evalúa ponderando por votos.

Acá se la compara con una tabla de transición 2023 -> 2025 ajustada con pesos por votos (misma información), y se separa el
error de los agentes en nivel (el total provincial) y reparto (qué circuito vota qué). Es un análisis exploratorio: no
había regla fijada antes de correrlo. Los 42 circuitos de test ya estaban gastados.

    python scripts/vara_transicion.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostico_identidades as D  # noqa: E402
from backtest_dine import desde_lr, elegir_lambda, log_ratio  # noqa: E402
from correr_claude_rio_cuarto import calibrar_nivel  # noqa: E402

PARTICIONES = 10
ag, censo, s25, v25, s23, train, _ = D.armar()
A = D.respuestas(D.CORRIDAS["valores_opc2"], ag)
test = (D.RAIZ / "splits/test_dine_cordoba_2025_m150.txt").read_text().split()


def agentes(ids):
    s = A[A.circuito.isin(ids)]
    s = s[D.C25].mul(s.peso, axis=0).groupby(s.circuito).sum()
    return s.div(s.sum(axis=1), axis=0)


def previa(ids):
    x = s23.loc[ids, D.C23]
    return x.div(x.sum(axis=1), axis=0)


def base(fit, pred):
    x = lambda i: np.column_stack([np.ones(len(i)), log_ratio(s23.loc[i, D.C23])])  # noqa: E731
    X, Z = x(fit), log_ratio(s25.loc[fit, D.C25])
    lam = elegir_lambda(X, Z)
    B = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Z)
    return desde_lr(x(pred) @ B, D.C25, pred)[D.C25]


def transicion(fit, pred):
    T = D.transiciones_ecologicas(previa(fit), s25.loc[fit, D.C25], v25.loc[fit])
    return pd.DataFrame(previa(pred).to_numpy() @ T.to_numpy(), index=pred, columns=D.C25)


def error(p):
    return (p[D.C25] - s25.loc[p.index, D.C25]).abs().mean(axis=1) * 100


def pond(e):
    return np.average(e, weights=v25.loc[e.index])


def ic(a, b):
    d, w = (a - b).to_numpy(), v25.loc[a.index].to_numpy(float)
    i = np.random.default_rng(0).integers(0, len(d), (4000, len(d)))
    x = (d[i] * w[i]).sum(axis=1) / w[i].sum(axis=1)
    return f"{np.average(d, weights=w):+.2f} [{np.percentile(x, 2.5):+.2f}; {np.percentile(x, 97.5):+.2f}]"


tr = pd.Index([c for c in train if c in agentes(train).index])
te = pd.Index([c for c in test if c in agentes(test).index])
e_base, e_tr = pd.Series(0.0, tr), pd.Series(0.0, tr)
for s in range(PARTICIONES):
    for f in np.array_split(np.random.default_rng(s).permutation(len(tr)), 5):
        fit, pred = tr.delete(f), tr[f]
        e_base[pred] += error(base(fit, pred)) / PARTICIONES
        e_tr[pred] += error(transicion(fit, pred)) / PARTICIONES

for nom, ids, eb, et in (("train, fuera del ajuste", tr, e_base, e_tr),
                         ("test ya gastado", te, error(base(tr, te)), error(transicion(tr, te)))):
    ea = error(agentes(ids))
    print(f"{nom}, {len(ids)} circuitos. Error ponderado (y simple), en puntos:")
    for k, e in (("agentes solos (no ven 2025)", ea), ("base del repo (ve 2025)", eb), ("transición ponderada (ve 2025)", et)):
        print(f"  {k:32s} {pond(e):.2f} ({e.mean():.2f})")
    print(f"  transición menos base: {ic(et, eb)} | agentes menos transición: {ic(ea, et)}")

real = s25.loc[tr, D.C25].mul(v25.loc[tr], axis=0).sum() / v25.loc[tr].sum()
sim = agentes(tr)
T = A[A.circuito.isin(tr)]
T = T[D.C25].mul(T.peso, axis=0).groupby(T.voto_previo).sum()
T = T.div(T.sum(axis=1), axis=0).loc[D.C23]
media = pd.DataFrame(previa(tr).to_numpy() @ T.to_numpy(), index=tr, columns=D.C25)
con_nivel = {"agentes": sim, "tabla promedio de los agentes": media}
print("\nSi se les regala el total provincial real (solo diagnóstico):")
e = {k: error(calibrar_nivel(p, real, v25.loc[tr])) for k, p in con_nivel.items()}
for k, p in con_nivel.items():
    print(f"  {k:32s} {pond(error(p)):.2f} -> {pond(e[k]):.2f}")
print(f"  agentes menos tabla promedio, con el nivel real: {ic(e['agentes'], e['tabla promedio de los agentes'])}")

for a, f in (("2023", "dine_2023.csv"), ("2025", "dine_2025_diputados.csv")):
    d = pd.read_csv(D.D / f, dtype={"circuito": str}).groupby("circuito").agg(e=("electores", "first"), v=("votos", "sum"))
    print(f"Participación en la provincia, {a}: {d.v.sum() / d.e.sum():.1%}")
