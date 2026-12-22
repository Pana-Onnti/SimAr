"""Validación cruzada (5 folds, solo train) del afilado entre LLA y PU: g se elige en 4 folds y se mide en el quinto.
python scripts/cv_afilado.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import diagnostico_identidades as D
from backtest_dine import desde_lr, elegir_lambda, log_ratio

ag, censo, s25, v25, s23, train, seccion = D.armar()
tr = pd.Index(train); w = v25.loc[tr]; real = s25.loc[tr, D.C25]
GRILLA = [1, 1.25, 1.5, 2, 3, 5, 8]
folds = np.array_split(np.random.default_rng(0).permutation(len(tr)), 5)

def circ(A, g):
    P = A[D.C25].clip(lower=1e-6)
    big = P[["LLA", "PU"]]; m = big.sum(axis=1); bg = big ** g
    Q = P.copy(); Q[["LLA", "PU"]] = bg.div(bg.sum(axis=1), axis=0).mul(m, axis=0)
    s = Q.mul(A["peso"], axis=0).groupby(A["circuito"]).sum()
    return s.div(s.sum(axis=1), axis=0).loc[tr]

def err(s):
    return (s - real).abs().mean(axis=1) * 100

# Base: elección anterior, fuera de fold.
X = np.column_stack([np.ones(len(tr)), log_ratio(s23.loc[tr, D.C23])]); Z = log_ratio(real); pb = np.zeros_like(Z)
for f in folds:
    fit = np.setdiff1d(np.arange(len(tr)), f); lam = elegir_lambda(X[fit], Z[fit])
    B = np.linalg.solve(X[fit].T @ X[fit] + lam * np.eye(X.shape[1]), X[fit].T @ Z[fit]); pb[f] = X[f] @ B
e_base = err(desde_lr(pb, D.C25, tr)[D.C25])

for nombre, arch in D.CORRIDAS.items():
    A = D.respuestas(arch, ag); A = A[A.circuito.isin(tr)]
    E = {g: err(circ(A, g)) for g in GRILLA}
    e_cv = pd.Series(index=tr, dtype=float); gs = []
    for f in folds:
        fit = tr[np.setdiff1d(np.arange(len(tr)), f)]
        g = min(GRILLA, key=lambda g: np.average(E[g].loc[fit], weights=w.loc[fit])); gs.append(g)
        e_cv.loc[tr[f]] = E[g].loc[tr[f]]
    rng = np.random.default_rng(0); ww = w.to_numpy()
    def ic(a, b):
        d = [np.average(a.to_numpy()[i], weights=ww[i]) - np.average(b.to_numpy()[i], weights=ww[i])
             for i in (rng.integers(0, len(tr), len(tr)) for _ in range(2000))]
        return np.percentile(d, [2.5, 97.5]).round(2)
    print(f"{nombre:13s} crudo {np.average(E[1], weights=w):.2f} | afilado CV {np.average(e_cv, weights=w):.2f} (g por fold {gs}) "
          f"| base {np.average(e_base, weights=w):.2f} | afilado-crudo IC95 {ic(e_cv, E[1])} | afilado-base IC95 {ic(e_cv, e_base)}")
