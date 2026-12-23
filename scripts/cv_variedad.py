"""Cambio de enfoque, gratis (22/12): el modelo solo elige la opción MÁS PROBABLE de cada agente (argmax), y la
variedad entre personas sale de la mezcla de tipos de agente que ya da el padrón (Censo 2022 + voto 2023 por
circuito), no de las probabilidades tibias del modelo.

Usa las respuestas ya guardadas de `valores_opc2` (esfuerzo bajo), SOLO circuitos de train (108), y nada de 2025
como insumo salvo para elegir el único parámetro (lambda) en 4 folds y medir en el quinto. Test de 42 gastado y
holdout fuera de la muestra: no se tocan.

Variantes (por agente, después se agrega por circuito con los pesos del padrón):
- crudo: las probabilidades del modelo tal cual (referencia).
- argmax: 1 a la opción más probable del agente, 0 al resto.
- mezcla: (1 - lambda) * argmax + lambda * crudo, lambda por CV.
- tipo: para cada tipo de votante (voto 2023 x edad x educación x tipo de circuito) la proporción de agentes de ese
  tipo, en los 150 circuitos, cuyo argmax es cada opción. Variedad dentro del tipo sin usar 2025.
- tipo_mezcla: (1 - lambda) * tipo + lambda * crudo, lambda por CV.
- fidelidad: r al argmax y (1 - r) repartido como el resto de las probabilidades del modelo, con r = cuánto se
  concentró cada bloque de 2019 en su destino principal de 2023 (inferencia ecológica en toda Córdoba, sin 2025).

    python scripts/cv_variedad.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import diagnostico_identidades as D
from backtest_dine import desde_lr, elegir_lambda, log_ratio

ag, censo, s25, v25, s23, train, seccion = D.armar()
tr = pd.Index(train)
w = v25.loc[tr]
real = s25.loc[tr, D.C25]
folds = np.array_split(np.random.default_rng(0).permutation(len(tr)), 5)
GRILLA = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]

A = D.respuestas(D.CORRIDAS["valores_opc2"], ag)  # todos los circuitos de la muestra (sin usar su resultado 2025)
soft = A[D.C25]
arg = pd.get_dummies(soft.idxmax(axis=1)).reindex(columns=D.C25, fill_value=0).astype(float)
tipo = (A["voto_previo"] + "|" + A["edad"] + "|" + A["educ"] + "|"
        + [D.tipo_circuito(c, censo.loc[c], seccion) for c in A["circuito"]])
por_tipo = arg.groupby(tipo).transform("mean")


def circ(P):
    s = P.mul(A["peso"], axis=0).groupby(A["circuito"]).sum()
    return s.div(s.sum(axis=1), axis=0).reindex(tr)


def err(s):
    return (s - real).abs().mean(axis=1) * 100


def pond(e, idx=None):
    idx = tr if idx is None else idx
    return np.average(e.loc[idx], weights=w.loc[idx])


# Base: elección anterior en log-ratios con ridge, fuera de fold (la vara de 3,54).
X = np.column_stack([np.ones(len(tr)), log_ratio(s23.loc[tr, D.C23])])
Z = log_ratio(real)
pb = np.zeros_like(Z)
for f in folds:
    fit = np.setdiff1d(np.arange(len(tr)), f)
    lam = elegir_lambda(X[fit], Z[fit])
    B = np.linalg.solve(X[fit].T @ X[fit] + lam * np.eye(X.shape[1]), X[fit].T @ Z[fit])
    pb[f] = X[f] @ B
e_base = err(desde_lr(pb, D.C25, tr)[D.C25])


def con_cv(base_p):
    E = {l: err(circ((1 - l) * base_p + l * soft)) for l in GRILLA}
    e = pd.Series(index=tr, dtype=float)
    ls = []
    for f in folds:
        fit = tr[np.setdiff1d(np.arange(len(tr)), f)]
        l = min(GRILLA, key=lambda l: pond(E[l], fit))
        ls.append(l)
        e.loc[tr[f]] = E[l].loc[tr[f]]
    return e, ls


rng = np.random.default_rng(0)
ww = w.to_numpy()
muestras = [rng.integers(0, len(tr), len(tr)) for _ in range(2000)]


def ic(a, b):
    d = [np.average(a.to_numpy()[i], weights=ww[i]) - np.average(b.to_numpy()[i], weights=ww[i]) for i in muestras]
    return np.percentile(d, [2.5, 97.5]).round(2)


from backtest_dine import B19, shares
s19, _, _ = shares(D.D / "dine_2019.csv", B19)
_, _, v23 = shares(D.D / "dine_2023.csv", D.B23)
cc = s19.index.intersection(s23.index)
cc = cc[s19.loc[cc].notna().all(axis=1) & s23.loc[cc].notna().all(axis=1) & (v23.loc[cc] > 0)]
T1923 = D.transiciones_ecologicas(s19.loc[cc], s23.loc[cc, D.C23], v23.loc[cc])
pes = s19.loc[cc].mul(v23.loc[cc], axis=0).sum()
r = float((T1923.max(axis=1) * pes / pes.sum()).sum())
resto = soft * (1 - arg)
fidel = r * arg + (1 - r) * resto.div(resto.sum(axis=1), axis=0)
print(f"r (fidelidad 2019->2023, toda Córdoba): {r:.2f}; prob. media del argmax en el modelo: {soft.max(axis=1).mean():.2f}")

res = {"crudo": (err(circ(soft)), None), "argmax": (err(circ(arg)), None), "mezcla": con_cv(arg),
       "tipo": (err(circ(por_tipo)), None), "tipo_mezcla": con_cv(por_tipo),
       "fidelidad": (err(circ(fidel)), None)}
print(f"Train: {len(tr)} circuitos; {len(A)} agentes; {tipo.nunique()} tipos de votante")
print(f"base elección anterior (5 folds): {pond(e_base):.2f}")
for k, (e, ls) in res.items():
    print(f"{k:12s} {pond(e):.2f} | vs base IC95 {ic(e, e_base)}" + (f" | lambda por fold {ls}" if ls else ""))

# Transiciones que implica cada variante (promedio por voto 2023 en train, ponderado por padrón).
en_tr = A["circuito"].isin(tr)
for k, P in (("crudo", soft), ("argmax", arg), ("tipo", por_tipo), ("fidelidad", fidel)):
    T = P[en_tr].mul(A.loc[en_tr, "peso"], axis=0).groupby(A.loc[en_tr, "voto_previo"]).sum()
    print(f"Transiciones {k}:\n{(T.div(T.sum(axis=1), axis=0) * 100).round(0).to_string()}")
