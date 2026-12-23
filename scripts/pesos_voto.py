"""¿Cuánto tiene que pesar el voto de 2023? Combina dos pilotos con los mismos agentes, sin llamar a la API:
peso 1 (`perfil-eph`, el agente sabe qué votó) y peso 0 (`sin-voto-2023`). p_w es proporcional a p_con^w * p_sin^(1-w).
Criterio en pilotos/README.md. Solo circuitos de train.

    python scripts/pesos_voto.py [CON.jsonl SIN.jsonl]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostico_identidades as D  # noqa: E402
from backtest_dine import desde_lr, elegir_lambda, log_ratio  # noqa: E402

BASE = "respuestas_claude_2025_claude-opus-4-6_ancla_rama_swing_valores_opc2"
GRILLA = np.arange(0, 3.01, 0.25)
FILAS = ["HNP", "JxC", "LLA", "UxP"]


def leer(f: Path) -> pd.DataFrame:
    P = pd.DataFrame([{**{D.MAPA[k]: max(v, 0) for k, v in d["p"].items()}, "agente": d["agente"]}
                      for d in map(json.loads, f.read_text().splitlines()) if "p" in d]).set_index("agente")[D.C25]
    P = P.clip(lower=0.005)  # el modelo redondea a cero: sin piso, el logaritmo se va a infinito
    return P.div(P.sum(axis=1), axis=0)


def main(con: Path, sin: Path):
    _, _, s25, v25, s23, train, _ = D.armar()
    tr = pd.Index(train)
    real, w = s25.loc[tr, D.C25], v25.loc[tr].to_numpy()
    C, S = leer(con), leer(sin)
    ids = C.index.intersection(S.index)
    C, S = C.loc[ids], S.loc[ids]
    voto = ids.str.rsplit("-", n=1).str[1]
    O = leer(D.D / f"{BASE}_m150.jsonl")
    otros = O[O.index.str.endswith("-Otros")].mean()
    print(f"{len(ids)} agentes en los dos pilotos; {len(tr)} circuitos de train")

    def tabla(p):
        P = np.exp(p * np.log(C) + (1 - p) * np.log(S))
        T = P.div(P.sum(axis=1), axis=0).groupby(voto).mean()
        T.loc["Otros"] = otros
        return T.loc[D.C23]

    s = s23.loc[tr, D.C23]
    T = {p: tabla(p) for p in GRILLA}
    E = {p: np.abs(s.to_numpy() @ T[p].to_numpy() - real.to_numpy()).mean(axis=1) * 100 for p in GRILLA}
    pond = lambda e, i=slice(None): np.average(e[i], weights=w[i])  # noqa: E731
    Tr = pd.read_csv(D.D / "transicion_2023_2025_train.csv", index_col=0)[D.C25]
    print("peso  error_circuito  distancia_transiciones  HNP->PU  JxC->LLA  LLA->LLA  UxP->DC+FP")
    for p in GRILLA:
        t = T[p]
        dist = (t.loc[FILAS] - Tr.loc[FILAS]).abs().sum(axis=1).mean() * 50
        print(f"{p:4.2f} {pond(E[p]):10.2f} {dist:18.1f} {100 * t.PU.HNP:14.0f} {100 * t.LLA.JxC:9.0f} {100 * t.LLA.LLA:9.0f} "
              f"{100 * (t.DC.UxP + t.FP.UxP):9.0f}")

    folds = np.array_split(np.random.default_rng(0).permutation(len(tr)), 5)
    X, Z = np.column_stack([np.ones(len(tr)), log_ratio(s)]), log_ratio(real)
    e_cv, zb, elegidos = np.zeros(len(tr)), np.zeros_like(Z), []
    for f in folds:
        fit = np.setdiff1d(np.arange(len(tr)), f)
        p = min(GRILLA, key=lambda p: pond(E[p], fit))
        elegidos.append(float(p))
        e_cv[f] = E[p][f]
        lam = elegir_lambda(X[fit], Z[fit])
        zb[f] = X[f] @ np.linalg.solve(X[fit].T @ X[fit] + lam * np.eye(X.shape[1]), X[fit].T @ Z[fit])
    e_base = np.abs(desde_lr(zb, D.C25, tr)[D.C25].to_numpy() - real.to_numpy()).mean(axis=1) * 100
    rng = np.random.default_rng(0)
    I = rng.integers(0, len(tr), (2000, len(tr)))

    def ic(a, b):
        d = ((a - b)[I] * w[I]).sum(axis=1) / w[I].sum(axis=1)
        return f"{pond(a) - pond(b):+.2f} [{np.percentile(d, 2.5):+.2f}; {np.percentile(d, 97.5):+.2f}]"
    print(f"Peso elegido en cada grupo: {elegidos}")
    print(f"Error: peso elegido {pond(e_cv):.2f}; peso 1 {pond(E[1.0]):.2f}; peso 0 {pond(E[0.0]):.2f}; elección anterior {pond(e_base):.2f}")
    print("Peso elegido menos peso 1:", ic(e_cv, E[1.0]))
    # El IC que decide sortea circuitos y también agentes: con 300 agentes la tabla de transición tiene su propio ruido.
    grupos = [np.where(np.asarray(voto) == v)[0] for v in FILAS]
    lp = {p: np.exp(p * np.log(C) + (1 - p) * np.log(S)).pipe(lambda P: P.div(P.sum(axis=1), axis=0)).to_numpy()
          for p in {*elegidos, 1.0}}
    orden = [FILAS.index(v) for v in D.C23 if v in FILAS]
    X23, dif = s.to_numpy(), []
    for i in I[:1000]:
        ag = [g[rng.integers(0, len(g), len(g))] for g in grupos]
        e = {}
        for p, P in lp.items():
            t = np.vstack([*(P[ag[k]].mean(axis=0) for k in orden), otros.to_numpy()])
            e[p] = np.abs(X23 @ t - real.to_numpy()).mean(axis=1) * 100
        cv = np.zeros(len(tr))
        for f, p in zip(folds, elegidos):
            cv[f] = e[p][f]
        dif.append(np.average((cv - e[1.0])[i], weights=w[i]))
    print("  con ruido de agentes también: IC95% [{:+.2f}; {:+.2f}]".format(*np.percentile(dif, [2.5, 97.5])))
    print("Peso elegido menos elección anterior:", ic(e_cv, e_base))


if __name__ == "__main__":
    main(*(map(Path, sys.argv[1:3]) if len(sys.argv) > 2 else (D.D / f"{BASE}_eph_m150.jsonl", D.D / f"{BASE}_eph_sin23_m150.jsonl")))
