"""El punto de partida sale de la elección anterior y los agentes solo aportan el cambio. Gratis: usa las respuestas de
`valores_opc2` y solo circuitos de train.

Base: regresión 2023 -> 2025 en log-ratios, ajustada siempre sin el circuito que se predice.
Regla fijada antes de correr (23/12). Prueba principal, "desvío": al circuito se le suma beta * d, con
d = log-ratio(lo que votan sus agentes) - log-ratio(lo que votarían con la transición media de los agentes de cada voto 2023).
Así d es solo lo que los agentes saben del circuito por encima de su voto 2023 (edad, estudio, trabajo, valores, lugar).
Los agentes aportan si el error baja contra la base sola con todo el IC 95% bajo cero, y si baja más que en el 95% de los
controles con los d barajados entre circuitos.
Otras dos variantes, descriptivas: "mezcla" (peso w a los agentes enteros, nivel incluido) y "fidelidad" (una parte de cada
votante repite su línea de 2023 y el resto se mueve como los agentes, sin usar la base).
Agregada después de ver el resultado: la mezcla con el "agente promedio" (solo voto 2023 por transición media de los
agentes), para saber si lo que gana la mezcla viene de los perfiles o del promedio del modelo.
beta, w y la fidelidad se eligen con validación cruzada anidada. Se repite con 10 particiones en 5 grupos y se promedia.

    python scripts/base_mas_agentes.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostico_identidades as D  # noqa: E402
from backtest_dine import desde_lr, elegir_lambda, log_ratio  # noqa: E402

PARTICIONES, CONTROLES = 10, 100
BETAS = np.round(np.arange(-1, 2.01, 0.25), 2)  # incluye 0 (los agentes no aportan) y negativos (aportan al revés)
PESOS = np.round(np.arange(0, 1.01, 0.1), 1)
CONTINUIDAD = {"LLA": "LLA", "HNP": "PU", "UxP": "FP", "Otros": "Otros"}  # JxC no tuvo una lista heredera clara

ag, censo, s25, v25, s23, train, _ = D.armar()
A = D.respuestas(D.CORRIDAS["valores_opc2"], ag)
A = A[A.circuito.isin(train)]
sim = A[D.C25].mul(A.peso, axis=0).groupby(A.circuito).sum()
sim = sim.div(sim.sum(axis=1), axis=0)
tr = pd.Index([c for c in train if c in sim.index])
sim, real, w = sim.loc[tr], s25.loc[tr, D.C25].to_numpy(), v25.loc[tr].to_numpy(float)
T = A[D.C25].mul(A.peso, axis=0).groupby(A.voto_previo).sum()
T = T.div(T.sum(axis=1), axis=0).loc[D.C23]
previo = A.groupby(["circuito", "voto_previo"]).peso.sum().unstack(fill_value=0).loc[tr, D.C23]
previo = previo.div(previo.sum(axis=1), axis=0)  # mezcla de voto 2023 de los mismos agentes, sin los grupos omitidos
esperado = pd.DataFrame(previo.to_numpy() @ T.to_numpy(), index=tr, columns=D.C25)
X, Z = np.column_stack([np.ones(len(tr)), log_ratio(s23.loc[tr, D.C23])]), log_ratio(s25.loc[tr, D.C25])
Zs, d = log_ratio(sim), log_ratio(sim) - log_ratio(esperado)
n = len(tr)


def a_shares(z):
    return desde_lr(z, D.C25, pd.RangeIndex(len(z)))[D.C25].to_numpy()


def error(z, i):
    return np.abs(a_shares(z) - real[i]).mean(axis=1) * 100


def ajustar(fit, pred):
    lam = elegir_lambda(X[fit], Z[fit])
    return X[pred] @ np.linalg.solve(X[fit].T @ X[fit] + lam * np.eye(X.shape[1]), X[fit].T @ Z[fit])


def particiones():
    """(entrenamiento, examen, base en examen, base fuera de grupo dentro del entrenamiento)"""
    for s in range(PARTICIONES):
        for f in np.array_split(np.random.default_rng(s).permutation(n), 5):
            fit = np.setdiff1d(np.arange(n), f)
            dentro = np.zeros((len(fit), Z.shape[1]))
            for g in np.array_split(np.random.default_rng(s + 100).permutation(len(fit)), 5):
                dentro[g] = ajustar(np.delete(fit, g), fit[g])
            yield fit, f, ajustar(fit, f), dentro


P = list(particiones())
pond = lambda e, i: np.average(e, weights=w[i])  # noqa: E731


def correr(armar_z, grilla):
    e, elegidos = np.zeros(n), []
    for fit, f, bf, bd in P:
        k = min(grilla, key=lambda k: pond(error(armar_z(bd, fit, k), fit), fit))
        elegidos.append(k)
        e[f] += error(armar_z(bf, f, k), f) / PARTICIONES
    return e, elegidos


I = np.random.default_rng(0).integers(0, n, (4000, n))


def ic(a, b):
    x = ((a - b)[I] * w[I]).sum(axis=1) / w[I].sum(axis=1)
    return f"{np.average(a - b, weights=w):+.2f} [{np.percentile(x, 2.5):+.2f}; {np.percentile(x, 97.5):+.2f}]"


e_base = correr(lambda b, i, k: b, [0])[0]
e_sim = error(Zs, np.arange(n))
e_desvio, betas = correr(lambda b, i, k: b + k * d[i], BETAS)
e_mezcla, pesos = correr(lambda b, i, k: (1 - k) * b + k * Zs[i], PESOS)
Ze = log_ratio(esperado)
e_media, pesos_media = correr(lambda b, i, k: (1 - k) * b + k * Ze[i], PESOS)

Lo = np.zeros((5, 5))
for a, b in CONTINUIDAD.items():
    Lo[D.C23.index(a), D.C25.index(b)] = 1
Lo[D.C23.index("JxC")] = T.loc["JxC"]
S = s23.loc[tr, D.C23].to_numpy()
fid = {k: np.abs(S @ (k * Lo + (1 - k) * T.to_numpy()) - real).mean(axis=1) * 100 for k in PESOS}
e_fid, fieles = np.zeros(n), []
for fit, f, *_ in P:
    k = min(PESOS, key=lambda k: pond(fid[k][fit], fit))
    fieles.append(k)
    e_fid[f] += fid[k][f] / PARTICIONES

print(f"{n} circuitos de train, {len(A)} agentes; desvío medio de los agentes |d| = {np.abs(d).mean():.2f} (log-ratio)")
for nom, e, el in (("elección anterior sola (base)", e_base, None), ("agentes solos", e_sim, None),
                   ("base + desvío de los agentes", e_desvio, betas), ("mezcla base y agentes", e_mezcla, pesos),
                   ("mezcla base y agente promedio", e_media, pesos_media),
                   ("fidelidad + agentes, sin base", e_fid, fieles)):
    extra = "" if el is None else f" | elegido: mediana {np.median(el):.2f}, rango {min(el):.2f} a {max(el):.2f}"
    print(f"{nom:32s} {np.average(e, weights=w):.2f} | contra la base {ic(e, e_base)}{extra}")
print(f"mezcla con cada agente contra mezcla con el agente promedio: {ic(e_mezcla, e_media)}")

rng = np.random.default_rng(1)
control = []
P = P[:10]  # controles con 2 particiones, y el real recalculado igual para comparar
PARTICIONES = 2
b2 = correr(lambda b, i, k: b, [0])[0]
real2 = np.average(correr(lambda b, i, k: b + k * d[i], BETAS)[0] - b2, weights=w)
for _ in range(CONTROLES):
    dd = d[rng.permutation(n)]
    control.append(np.average(correr(lambda b, i, k: b + k * dd[i], BETAS)[0] - b2, weights=w))  # noqa: B023
print(f"Control barajado: el desvío real da {real2:+.2f} (2 particiones); barajado, media {np.mean(control):+.2f}, "
      f"percentil 5 {np.percentile(control, 5):+.2f}; gana al {100 * np.mean(real2 < np.array(control)):.0f}% de los barajados")
