"""Diagnóstico gratis de las identidades de los agentes (Córdoba m150, 2025, Opus 4.6).

Usa solo respuestas cacheadas y SOLO circuitos de train (el test de 150 quedó gastado; el holdout
limpio son los ~390 circuitos fuera de la muestra, que acá no se tocan).

Preguntas:
1. Transiciones 2023 -> 2025: ¿los agentes se mueven como se movió la gente? La "verdad" por circuito
   no existe a nivel persona, así que se estima por inferencia ecológica: en cada circuito,
   share_2025_k = sum_j share_2023_j * T[j, k], con T >= 0 y filas que suman 1, ajustada en train.
2. Planitud: ¿cuánta probabilidad le da cada agente a su opción más probable?
3. ¿La identidad cambia la respuesta? Qué parte de la variación entre agentes explica el voto 2023
   y qué parte el resto de la biografía (edad, educación, trabajo, lugar).
4. ¿Dónde erra? Error de train por tipo de circuito (capital, ciudades, pueblos, rural).

    python scripts/diagnostico_identidades.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))
from simar.evaluacion import split_test  # noqa: E402
from backtest_dine import B23, shares  # noqa: E402
from correr_claude_rio_cuarto import B25, agregar_capas, poblacion  # noqa: E402

D = RAIZ / "data/cordoba"
C25 = ["LLA", "PU", "DC", "FP", "Otros"]
C23 = ["LLA", "HNP", "JxC", "UxP", "Otros"]
MAPA = dict(zip("ABCDE", C25))
CORRIDAS = {
    "swing": "respuestas_claude_2025_claude-opus-4-6_ancla_rama_swing_m150.jsonl",
    "valores": "respuestas_claude_2025_claude-opus-4-6_ancla_rama_swing_valores_m150.jsonl",
    "valores_opc2": "respuestas_claude_2025_claude-opus-4-6_ancla_rama_swing_valores_opc2_m150.jsonl",
}


def armar():
    """Reconstruye agentes, circuitos y split igual que correr_claude_rio_cuarto (ámbito cordoba, m150)."""
    import hashlib
    censo = pd.read_csv(D / "censo_circuitos.csv", dtype={"circuito": str}).set_index("circuito")
    s25, _, v25 = shares(D / "dine_2025_diputados.csv", B25)
    s23, _, v23 = shares(D / "dine_2023.csv", B23)
    s25 = s25[C25]
    seccion = pd.read_csv(D / "dine_2025_diputados.csv", dtype={"circuito": str}).groupby("circuito")["seccion"].first().to_dict()
    com = s25.index.intersection(s23.index).intersection(censo.index)
    com = com.intersection(censo.index[(censo["poblacion"] >= 200) & censo.notna().all(axis=1)])
    orden = sorted(com, key=lambda c: hashlib.sha256(f"simar-muestra-v1:{c}".encode()).hexdigest())
    com = pd.Index(sorted(orden[:150]))
    ag = poblacion(censo.loc[com], 2, seccion=seccion)
    ramas = pd.read_csv(D / "censo_ramas.csv", dtype={"circuito": str}).set_index("circuito")
    com = com.intersection(ramas.index)
    ag = agregar_capas(ag[ag.circuito.isin(com)], s23.loc[com, C23], ramas, minimo=0.03)
    validos = s25.notna().all(axis=1) & (v25 > 0)
    com = com[validos.reindex(com).fillna(False).to_numpy() & s23.reindex(com).notna().all(axis=1).to_numpy()]
    test = sorted(split_test(list(com), sal="simar-rc-dine-v1"))
    assert (RAIZ / "splits/test_dine_cordoba_2025_m150.txt").read_text().split() == test
    train = [c for c in com if c not in test]
    return ag, censo, s25, v25, s23, train, seccion


def respuestas(archivo: str, ag: pd.DataFrame) -> pd.DataFrame:
    filas = [json.loads(l) for l in (D / archivo).read_text().splitlines()]
    P = pd.DataFrame([{**{MAPA[k]: max(v, 0) for k, v in d["p"].items()}, "agente": d["agente"]}
                      for d in filas if "p" in d]).groupby("agente")[C25].mean()
    P = P.div(P.sum(axis=1), axis=0)
    return ag.set_index("agente").join(P, how="inner")


def transiciones_ecologicas(s_prev: pd.DataFrame, s_obj: pd.DataFrame, w: pd.Series, ridge: float = 0.0,
                            previa: np.ndarray | None = None) -> pd.DataFrame:
    """T[j,k] >= 0, filas suman 1, minimiza sum_c w_c ||s_prev_c T - s_obj_c||^2 (+ ridge hacia `previa`)."""
    X, Y, ww = s_prev.to_numpy(), s_obj.to_numpy(), (w / w.sum()).to_numpy()
    J, K = X.shape[1], Y.shape[1]

    def soft(theta):
        t = theta.reshape(J, K)
        e = np.exp(t - t.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def f(theta):
        T = soft(theta)
        r = X @ T - Y
        pen = ridge * ((T - previa) ** 2).sum() if previa is not None else 0.0
        return float((ww[:, None] * r ** 2).sum()) + pen

    mejor = None
    for s in range(5):  # varios arranques: el problema no es convexo en theta
        r = minimize(f, np.random.default_rng(s).normal(0, 0.5, J * K), method="L-BFGS-B")
        if mejor is None or r.fun < mejor.fun:
            mejor = r
    return pd.DataFrame(soft(mejor.x), index=s_prev.columns, columns=s_obj.columns)


def bootstrap_T(s_prev, s_obj, w, n=200):
    rng = np.random.default_rng(0)
    idx = s_prev.index.to_numpy()
    Ts = []
    for _ in range(n):
        b = rng.choice(idx, len(idx))
        Ts.append(transiciones_ecologicas(s_prev.loc[b].reset_index(drop=True), s_obj.loc[b].reset_index(drop=True),
                                          w.loc[b].reset_index(drop=True)).to_numpy())
    Ts = np.array(Ts)
    return np.percentile(Ts, 5, axis=0), np.percentile(Ts, 95, axis=0)


def tipo_circuito(cid, c, seccion):
    if str(seccion.get(cid, "")).upper() == "CAPITAL":
        return "capital"
    if c["poblacion"] > 40_000:
        return "ciudad"
    if c["rural"] > 0.3:
        return "rural"
    return "pueblo"


def main():
    ag, censo, s25, v25, s23, train, seccion = armar()
    tr = pd.Index(train)
    pd.set_option("display.width", 160)
    print(f"Train: {len(tr)} circuitos (el test de 42 no se usa en este diagnóstico)\n")

    # 1. Transiciones reales estimadas por inferencia ecológica en train.
    T_real = transiciones_ecologicas(s23.loc[tr, C23], s25.loc[tr, C25], v25.loc[tr])
    lo, hi = bootstrap_T(s23.loc[tr, C23], s25.loc[tr, C25], v25.loc[tr])
    print("== 1. Transiciones 2023 -> 2025 (filas: voto 2023; % que va a cada lista 2025) ==")
    print("Reales, estimadas por inferencia ecológica en train:")
    print((T_real * 100).round(0).to_string())
    print("Intervalo 90% bootstrap (bajo / alto):")
    print(pd.DataFrame(np.char.add(np.char.add(np.round(lo * 100).astype(int).astype(str), "-"),
                                   np.round(hi * 100).astype(int).astype(str)), index=C23, columns=C25).to_string())

    res = {}
    for nombre, arch in CORRIDAS.items():
        A = respuestas(arch, ag)
        A = A[A.circuito.isin(tr)]
        T_sim = A.groupby("voto_previo").apply(lambda g: np.average(g[C25], weights=g["peso"], axis=0))
        T_sim = pd.DataFrame(T_sim.tolist(), index=T_sim.index, columns=C25).loc[C23]
        sim_c = A[C25].mul(A["peso"], axis=0).groupby(A["circuito"]).sum()
        sim_c = sim_c.div(sim_c.sum(axis=1), axis=0)
        res[nombre] = (A, T_sim, sim_c)
        print(f"\nSimuladas, corrida '{nombre}' (promedio de agentes ponderado):")
        print((T_sim * 100).round(0).to_string())
        print("Diferencia simulada - real (pp):")
        print(((T_sim - T_real) * 100).round(0).to_string())

    A, T_sim, sim_c = res["valores_opc2"]

    # 2. Planitud.
    print("\n== 2. Planitud (corrida valores_opc2, train) ==")
    top = A[C25].max(axis=1)
    print(f"Probabilidad de la opción más probable: mediana {top.median():.2f}, p90 {top.quantile(.9):.2f}, "
          f"máx {top.max():.2f}")
    print(f"Probabilidad media a 'Otros' (E): {np.average(A['Otros'], weights=A['peso']):.2f}")
    fiel = {"LLA": "LLA", "HNP": "PU"}
    for j, k in fiel.items():
        g = A[A.voto_previo == j]
        print(f"  votó {j} 2023 -> p({k}): media {np.average(g[k], weights=g['peso']):.2f}; real ecológico {T_real.loc[j, k]:.2f}")

    # 3. ¿Cuánto explica la identidad, más allá del voto 2023?
    print("\n== 3. Qué explica la respuesta de cada agente (R² ponderado, corrida valores_opc2) ==")
    A2 = A.copy()
    A2["tipo"] = [tipo_circuito(c, censo.loc[c], seccion) for c in A2.circuito]
    A2["rama"] = A2["rama"].fillna("jubilado")
    def r2(cols):
        out = {}
        for k in C25:
            y, w = A2[k], A2["peso"]
            Xd = pd.get_dummies(A2[cols].astype(str), drop_first=True).astype(float)
            Xd.insert(0, "c", 1.0)
            sw = np.sqrt(w.to_numpy())
            beta = np.linalg.lstsq(Xd.to_numpy() * sw[:, None], y.to_numpy() * sw, rcond=None)[0]
            r = y - Xd.to_numpy() @ beta
            out[k] = 1 - np.average(r ** 2, weights=w) / np.average((y - np.average(y, weights=w)) ** 2, weights=w)
        return pd.Series(out)
    tabla = pd.DataFrame({
        "solo voto 2023": r2(["voto_previo"]),
        "+ edad y educ.": r2(["voto_previo", "edad", "educ"]),
        "+ trabajo, salud": r2(["voto_previo", "edad", "educ", "informal", "sin_cobertura", "jubilado", "rama"]),
        "+ tipo de lugar": r2(["voto_previo", "edad", "educ", "informal", "sin_cobertura", "jubilado", "rama", "tipo"]),
    })
    print((tabla * 100).round(0).to_string())

    # Efecto de edad dentro de cada voto (¿los jóvenes son más libertarios, como se espera?).
    print("\np(LLA) por edad, dentro de cada voto 2023:")
    print((A2.groupby(["voto_previo", "edad"]).apply(lambda g: np.average(g["LLA"], weights=g["peso"]))
           .unstack() * 100).round(0).loc[C23].to_string())

    # 4. Dónde erra, por tipo de circuito.
    print("\n== 4. Error crudo en train por tipo de circuito (pp, corrida valores_opc2) ==")
    tipos = pd.Series({c: tipo_circuito(c, censo.loc[c], seccion) for c in tr})
    real = s25.loc[tr, C25]
    filas = []
    for t, cs in tipos.groupby(tipos):
        cs = cs.index
        w = v25.loc[cs]
        sesgo = ((sim_c.loc[cs, C25] - real.loc[cs]).mul(w, axis=0).sum() / w.sum() * 100)
        mae = np.average((sim_c.loc[cs, C25] - real.loc[cs]).abs().mean(axis=1) * 100, weights=w)
        filas.append({"tipo": t, "circuitos": len(cs), "votos": int(w.sum()), "MAE pond.": round(mae, 2),
                      **{f"sesgo {k}": round(sesgo[k], 1) for k in C25}})
    print(pd.DataFrame(filas).set_index("tipo").to_string())

    # Correlación del error de LLA con covariables del circuito.
    print("\nCorrelación (ponderada) del error de LLA (sim - real) con el circuito, train:")
    err = (sim_c.loc[tr, "LLA"] - real["LLA"])
    cov = censo.loc[tr, ["p_superior", "nbi", "informalidad", "sin_cobertura", "jubilados", "rural", "p_16-29"]].copy()
    cov["log_poblacion"] = np.log(censo.loc[tr, "poblacion"])
    w = v25.loc[tr]
    def wcorr(a, b):
        a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
        return np.average(a * b, weights=w) / np.sqrt(np.average(a * a, weights=w) * np.average(b * b, weights=w))
    print(pd.Series({c: wcorr(err, cov[c]) for c in cov}).round(2).to_string())

    # ¿Varía SimAR entre circuitos tanto como la realidad? (compresión)
    print("\nDesvío entre circuitos de train (pp): real vs simulado")
    print(pd.DataFrame({"real": real.std() * 100, "SimAR": sim_c.loc[tr, C25].std() * 100}).round(1).T.to_string())
    print("Pendiente de real sobre simulado por bloque (1 = escala correcta, >1 = SimAR comprime):")
    print(pd.Series({k: np.polyfit(sim_c.loc[tr, k], real[k], 1, w=np.sqrt(w))[0] for k in C25}).round(2).to_string())


if __name__ == "__main__" and "--tablero" not in sys.argv:
    main()


def tablero_train():
    """Vara para iterar sin tocar test: error ponderado en train de cada corrida y de la base
    'elección anterior' con predicciones fuera de muestra (5 folds dentro de train)."""
    from backtest_dine import desde_lr, elegir_lambda, log_ratio
    ag, censo, s25, v25, s23, train, seccion = armar()
    tr = pd.Index(train)
    w = v25.loc[tr]
    real = s25.loc[tr, C25]
    out = {}
    for nombre, arch in CORRIDAS.items():
        A = respuestas(arch, ag)
        A = A[A.circuito.isin(tr)]
        s = A[C25].mul(A["peso"], axis=0).groupby(A["circuito"]).sum()
        s = s.div(s.sum(axis=1), axis=0).loc[tr]
        out[f"SimAR crudo ({nombre})"] = np.average((s - real).abs().mean(axis=1) * 100, weights=w)
    X = np.column_stack([np.ones(len(tr)), log_ratio(s23.loc[tr, C23])])
    Z = log_ratio(real)
    pred = np.zeros_like(Z)
    for f in np.array_split(np.random.default_rng(0).permutation(len(tr)), 5):
        fit = np.setdiff1d(np.arange(len(tr)), f)
        lam = elegir_lambda(X[fit], Z[fit])
        B = np.linalg.solve(X[fit].T @ X[fit] + lam * np.eye(X.shape[1]), X[fit].T @ Z[fit])
        pred[f] = X[f] @ B
    pb = desde_lr(pred, C25, tr)
    out["Elección anterior (base, 5 folds en train)"] = np.average((pb[C25] - real).abs().mean(axis=1) * 100, weights=w)
    print("\n== Tablero de train (108 circuitos, pp ponderado) ==")
    print(pd.Series(out).round(2).to_string())


if __name__ == "__main__" and "--tablero" in sys.argv:
    tablero_train()
