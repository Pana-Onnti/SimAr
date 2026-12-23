"""Piloto "trimestral": parte del trimestre anterior de la EPH, suma datos de crédito y deja sellado el 3T 2026.

Una sola consigna, la de contraste (dos situaciones sin fecha, A y B), con 3 redacciones x 2 órdenes. 13 pares de trimestres
seguidos ya conocidos (8 de ajuste, 5 de examen) y el par 2T 2026 -> 3T 2026, que todavía no se publicó.
El criterio está en pilotos/README.md y se escribió antes de correr.

    python scripts/piloto_trimestral.py --insumos   # arma data/contraste/insumos_trimestrales.csv, sin API
    python scripts/piloto_trimestral.py --ver       # muestra una consigna y el costo máximo, sin API
    python scripts/piloto_trimestral.py             # corre por lote, evalúa y sella
    python scripts/piloto_trimestral.py --evaluar   # solo evalúa y sella
"""
import json
import sys

import numpy as np
import pandas as pd
from piloto_contraste import CIERRE, INTROS, MAX_TOKENS, PRECIO_IN, PRECIO_OUT, RAIZ, D, V, correr, n
from piloto_contraste import situacion as situacion_base

INSUMOS = RAIZ / "data/contraste/insumos_trimestrales.csv"
CREDITO = RAIZ / "data/contraste/credito_bcra.csv"  # anio, trim, personales_real_var (% contra el trimestre anterior), tasa_personales (% anual)
SALIDA = RAIZ / "data/contraste/respuestas_trimestral_claude-opus-4-6.jsonl"
SELLO = RAIZ / "data/contraste/sello_consumo_2026T3.json"
VS = list(V)
TRIM = [(a, t) for a in (2023, 2024, 2025, 2026) for t in (1, 2, 3, 4)][:15]
PARES = list(zip(TRIM[:-1], TRIM[1:]))
AJUSTE, EXAMEN, FUTURO = PARES[:8], PARES[8:13], PARES[13]  # el examen llega del 2T 2025 al 2T 2026
# Informe de mercado de trabajo del INDEC, 3T 2026 (17/12/2026): empleo, desocupación y asalariados sin descuento jubilatorio.
LABORAL_3T26 = {"empleo": 44.6, "desocupacion": 8.3, "informalidad": 37.3}


def insumos():
    from vara_trimestral import RAW, economia
    x = economia(cambios=False)
    p = pd.Period("2026Q3")
    i = pd.read_csv(RAW / "serie_ipc_divisiones.csv", sep=";", encoding="latin-1", dtype=str)
    i = i[(i.Codigo == "0") & (i.Region == "Nacional")]
    ipc = pd.Series(i.Indice_IPC.str.replace(",", ".").astype(float).to_numpy(),
                    index=pd.PeriodIndex(i.Periodo.str[:4] + "-" + i.Periodo.str[4:], freq="M"))
    m = pd.period_range("2026-07", periods=3, freq="M")
    nuevo = {**LABORAL_3T26, "inflacion_anual": 100 * (ipc[m].mean() / ipc[m - 12].mean() - 1),
             "inflacion_mensual": 100 * ((ipc[m[-1]] / ipc[m[0] - 1]) ** (1 / 3) - 1),
             "salario_real": 100 * np.exp((x.salario[p] - x.salario["2023Q1"]) / 100),
             "salario_real_var": 100 * (np.exp((x.salario[p] - x.salario[p - 4]) / 100) - 1)}
    d = D[list(nuevo)].copy()
    d.loc[(2026, 3), list(nuevo)] = list(nuevo.values())
    d["tarjeta"] = [x.tarjeta[pd.Period(f"{a}Q{t}")] for a, t in d.index]
    d.round(2).to_csv(INSUMOS)
    print(d.round(2).to_string())


def cargar() -> pd.DataFrame:
    d = pd.read_csv(INSUMOS).set_index(["anio", "trim"])
    if CREDITO.exists():
        d = d.join(pd.read_csv(CREDITO).set_index(["anio", "trim"]))
        assert d.notna().all().all(), "Faltan trimestres en credito_bcra.csv"
    return d


def situacion(s, base) -> str:
    texto = situacion_base(s, base) + f"\n- Crédito: con tarjeta de crédito se pagó el {n(s.tarjeta)}% de las ventas de los supermercados."
    if "tasa_personales" in s:
        v = s.personales_real_var
        texto += (f"\n- Préstamos personales de los bancos: el total prestado {'subió' if v >= 0 else 'bajó'} {n(abs(v))}% contra los tres meses anteriores, "
                  f"descontada la inflación. La tasa es del {n(s.tasa_personales, 0)}% anual.")
    return texto


def pedidos(x) -> list[dict]:
    ps = []
    for antes, ahora in PARES:
        base = max(x.loc[antes].salario_real, x.loc[ahora].salario_real)
        medido = "\n".join(f"- {k}: {n(D.loc[antes, k])}% dijo que {t}" for k, t in V.items())
        sit = [situacion(x.loc[q], base) for q in (antes, ahora)]
        for r in range(3):
            for g in (0, 1):
                a, b = sit[::-1] if g else sit
                ps.append({"par": antes, "brazo": "contraste", "red": r, "giro": g, "texto": (
                    f"{INTROS[r]} La encuesta pregunta por los últimos tres meses del hogar.\n\nPara que tengas una escala, en una "
                    f"medición de referencia:\n{medido}\n\nHay dos situaciones, A y B, separadas por tres meses. El orden es al azar."
                    f"\n\nSituación A\n{a}\n\nSituación B\n{b}\n\n{CIERRE.replace('de un año a otro', 'de un trimestre a otro')}\n\n"
                    "Para cada conducta, decí en qué situación es más común (A, B o igual) y cuántos puntos porcentuales de "
                    "diferencia esperás entre las dos (0 si es igual).")})
    return ps


def evaluar():
    filas = [json.loads(z) for z in SALIDA.read_text(encoding="utf-8").splitlines()]
    c = []
    for q in filas:
        ahora = "A" if q["giro"] else "B"
        c.append({"a": q["par"][0], "t": q["par"][1], **{k: 0.0 if q["r"][k]["mayor"] == "igual" else abs(q["r"][k]["diferencia"])
                  * (1 if q["r"][k]["mayor"] == ahora else -1) for k in V}})
    g = pd.DataFrame(c).groupby(["a", "t"])
    if len(g) < 14 or g.size().min() < 4:
        raise SystemExit("Faltan respuestas: no se evalúa ni se sella.")
    pred = g[VS].mean()
    f = lambda ps: (pred.loc[[p[0] for p in ps]].to_numpy(),  # noqa: E731
                    np.array([(D.loc[b, VS] - D.loc[a, VS]).to_numpy(float) for a, b in ps]))
    (x0, y0), (x, y) = f(AJUSTE), f(EXAMEN)
    lam = float(np.clip((x0 * y0).sum() / (x0**2).sum(), 0, 1)) if x0.any() else 0.0
    d = (np.abs(y - lam * x) - np.abs(y)).mean(axis=1)
    rng = np.random.default_rng(0)
    lo, hi = np.percentile(d[rng.integers(0, 5, (10000, 5))].mean(axis=1), [2.5, 97.5])
    sigue = bool(lam > 0 and d.mean() < 0)
    print(f"lambda {lam:.2f} | examen: vara {np.abs(y).mean():.3f}, modelo {np.abs(y - lam * x).mean():.3f}, diferencia {d.mean():+.3f} "
          f"[{lo:+.2f}; {hi:+.2f}]\n->", "SIGUE: se sella el 3T 2026" if sigue else "SE DESCARTA el modelo de lenguaje para consumo")
    s = json.loads(SELLO.read_text(encoding="utf-8"))
    s["modelo"] = {"lambda": round(lam, 3), "sigue": sigue, "prediccion": {
        k: round(float(D.loc[FUTURO[0], k] + lam * pred.loc[FUTURO[0], k]), 2) for k in VS}}
    SELLO.write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(s["modelo"], ensure_ascii=False))


def main():
    if "--insumos" in sys.argv:
        return insumos()
    ps = pedidos(cargar())
    if "--ver" in sys.argv:
        print(ps[-1]["texto"], "\n" + "=" * 80)
        tin = sum(len(p["texto"]) / 3 + 400 for p in ps)
        print(f"{len(ps)} consultas; esperado US$ {tin * PRECIO_IN + len(ps) * 300 * PRECIO_OUT:.2f}, "
              f"máximo US$ {tin * PRECIO_IN + len(ps) * MAX_TOKENS * PRECIO_OUT:.2f}")
        return None
    if "--evaluar" not in sys.argv:
        if not CREDITO.exists() and "--sin-bcra" not in sys.argv:
            raise SystemExit("Falta credito_bcra.csv. Para correr solo con tarjetas: --sin-bcra")
        correr(ps, SALIDA)
    return evaluar()


if __name__ == "__main__":
    main()
