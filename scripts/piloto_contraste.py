"""Piloto "ancla-contraste": el nivel sale del último dato de la EPH y el modelo solo estima el cambio de un año a otro.

Preguntas V13 a V17 de la EPH, total de los 31 aglomerados, 10 pares de trimestres separados por un año. Dos consignas con
la misma información, 6 respuestas cada una por par:
- contraste: dos situaciones sin fecha, A y B, en orden sorteado (3 redacciones x 2 órdenes). Dice dónde es mayor y por cuánto.
- nivel: antes y ahora, y pide el porcentaje de ahora (3 redacciones x 2 repeticiones).

El criterio está en pilotos/README.md y se escribió antes de correr.

    python scripts/piloto_contraste.py --ver       # muestra consignas y costo máximo, sin API
    python scripts/piloto_contraste.py             # corre por lote y evalúa
    python scripts/piloto_contraste.py --evaluar   # solo evalúa
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from piloto_consumo_eph import MODELO, conectar

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data/contraste/eph_nacional_trimestral.csv"
SALIDA = RAIZ / "data/contraste/respuestas_contraste_claude-opus-4-6.jsonl"
PRECIO_IN, PRECIO_OUT, MAX_TOKENS, TOPE = 2.5e-6, 12.5e-6, 1000, 2.0  # precios por lote
V = {"V13": "gastaron ahorros", "V14": "pidieron préstamos a familiares o amigos",
     "V15": "pidieron préstamos a bancos o financieras", "V16": "compraron en cuotas o al fiado, con tarjeta o libreta",
     "V17": "vendieron pertenencias"}
AJUSTE = [(2023, 1), (2023, 2), (2023, 3), (2023, 4), (2024, 1)]  # el trimestre de partida; el modelo pudo ver estos cambios
EXAMEN = [(2024, 2), (2024, 3), (2024, 4), (2025, 1), (2025, 2)]  # microdatos publicados después de agosto de 2025
D = pd.read_csv(DATOS).set_index(["anio", "trim"])

INTROS = [
    "Vas a predecir cómo contestaron los hogares urbanos de Argentina una encuesta oficial.",
    "Una encuesta oficial les pregunta a los hogares urbanos de Argentina cómo se arreglaron para llegar a fin de mes. "
    "Tu tarea es estimar qué contestaron.",
    "Estimá los resultados de una encuesta oficial a hogares urbanos argentinos, como lo haría alguien que estudia consumo.",
]
CIERRE = ("Usá solo lo que figura acá. Lo que no figura no se midió: no supongas que cambió. No intentes adivinar las fechas. "
          "En encuestas así, muchos porcentajes se mueven poco de un año a otro y otros se mueven varios puntos.")


def n(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def situacion(s, base) -> str:
    v = s.salario_real_var
    return (f"- Precios: subieron {n(s.inflacion_anual, 0)}% en los últimos 12 meses y {n(s.inflacion_mensual)}% por mes en los últimos tres.\n"
            f"- Poder de compra del salario registrado: {n(100 * s.salario_real / base, 0)} (la otra situación o esta, la más alta, es 100). "
            f"Contra un año antes, {'subió' if v >= 0 else 'bajó'} {n(abs(v))}%.\n"
            f"- Trabaja el {n(s.empleo)}% de la población. La desocupación es del {n(s.desocupacion)}%.\n"
            f"- El {n(s.informalidad)}% de los asalariados trabaja sin aportes.")


def consigna(par, brazo, red, giro) -> str:
    antes, ahora = D.loc[par], D.loc[(par[0] + 1, par[1])]
    base = max(antes.salario_real, ahora.salario_real)
    medido = "\n".join(f"- {k}: {n(antes[k])}% dijo que {t}" for k, t in V.items())
    preg = "La encuesta pregunta por los últimos tres meses del hogar."
    if brazo == "contraste":
        a, b = (ahora, antes) if giro else (antes, ahora)
        return (f"{INTROS[red]} {preg}\n\nPara que tengas una escala, en una medición de referencia:\n{medido}\n\n"
                f"Hay dos situaciones, A y B, separadas por un año. El orden es al azar.\n\nSituación A\n{situacion(a, base)}\n\n"
                f"Situación B\n{situacion(b, base)}\n\n{CIERRE}\n\nPara cada conducta, decí en qué situación es más común (A, B o "
                "igual) y cuántos puntos porcentuales de diferencia esperás entre las dos (0 si es igual).")
    return (f"{INTROS[red]} {preg}\n\nHay dos situaciones separadas por un año.\n\nAntes\n{situacion(antes, base)}\n\n"
            f"Ahora\n{situacion(ahora, base)}\n\nEn la medición de antes:\n{medido}\n\n{CIERRE}\n\n"
            "Para cada conducta, decí qué porcentaje de los hogares contesta que sí en la medición de ahora (de 0 a 100).")


def esquema(brazo) -> dict:
    item = {"type": "number"} if brazo == "nivel" else {
        "type": "object", "properties": {"mayor": {"type": "string", "enum": ["A", "B", "igual"]}, "diferencia": {"type": "number"}},
        "required": ["mayor", "diferencia"], "additionalProperties": False}
    return {"type": "json_schema", "schema": {"type": "object", "properties": {k: item for k in V}, "required": list(V),
                                              "additionalProperties": False}}


def pedidos() -> list[dict]:
    return [{"par": par, "brazo": b, "red": r, "giro": g, "texto": consigna(par, b, r, g)}
            for par in AJUSTE + EXAMEN for b in ("contraste", "nivel") for r in range(3) for g in (0, 1)]


def cambio(q, r) -> dict:
    """Cambio previsto de antes a ahora, en puntos."""
    if q["brazo"] == "nivel":
        return {k: r[k] - D.loc[q["par"], k] for k in V}
    ahora = "A" if q["giro"] else "B"
    return {k: 0.0 if r[k]["mayor"] == "igual" else abs(r[k]["diferencia"]) * (1 if r[k]["mayor"] == ahora else -1) for k in V}


def correr(ps, salida=SALIDA):
    cliente = conectar()
    tin = 0
    for b in sorted({p["brazo"] for p in ps}):  # la cuenta de tokens es gratis
        q = max((p for p in ps if p["brazo"] == b), key=lambda p: len(p["texto"]))
        t = cliente.messages.count_tokens(model=MODELO, messages=[{"role": "user", "content": q["texto"]}],
                                          output_config={"format": esquema(b)}).input_tokens
        tin += (t + 100) * sum(p["brazo"] == b for p in ps)
    peor = tin * PRECIO_IN + len(ps) * MAX_TOKENS * PRECIO_OUT
    print(f"{len(ps)} consultas; costo si todas llegan al techo de tokens: US$ {peor:.2f}")
    if peor > TOPE:
        raise SystemExit("Pasa el tope: no se manda nada.")
    lote = cliente.messages.batches.create(requests=[{"custom_id": f"r{i}", "params": {
        "model": MODELO, "max_tokens": MAX_TOKENS, "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low", "format": esquema(p["brazo"])},
        "messages": [{"role": "user", "content": p["texto"]}]}} for i, p in enumerate(ps)])
    print("Lote creado:", lote.id, flush=True)
    while cliente.messages.batches.retrieve(lote.id).processing_status != "ended":
        time.sleep(20)
    gasto = 0.0
    with salida.open("w", encoding="utf-8") as f:
        for r in cliente.messages.batches.results(lote.id):
            q = ps[int(r.custom_id[1:])]
            if r.result.type != "succeeded":
                print("Sin respuesta:", r.custom_id, r.result.type)
                continue
            m = r.result.message
            gasto += m.usage.input_tokens * PRECIO_IN + m.usage.output_tokens * PRECIO_OUT
            if m.stop_reason != "end_turn":
                print("Sin respuesta válida:", r.custom_id, m.stop_reason)
                continue
            d = json.loads(next(x.text for x in m.content if x.type == "text"))
            f.write(json.dumps({**{k: q[k] for k in ("par", "brazo", "red", "giro")}, "r": d, "tokens_out": m.usage.output_tokens}) + "\n")
    print(f"Gasto: US$ {gasto:.2f}")


def evaluar():
    filas = [json.loads(x) for x in SALIDA.read_text(encoding="utf-8").splitlines()]
    c = pd.DataFrame([{"anio": q["par"][0], "trim": q["par"][1], "brazo": q["brazo"], **cambio({**q, "par": tuple(q["par"])}, q["r"])}
                      for q in filas])
    cuenta = c.groupby(["brazo", "anio", "trim"]).size()
    if len(cuenta) < 20 or cuenta.min() < 4:
        raise SystemExit(f"Faltan respuestas (mínimo por par: {cuenta.min()}): no se evalúa.")
    print(f"{len(filas)} respuestas")
    pred = c.groupby(["brazo", "anio", "trim"])[list(V)].mean()
    real = pd.DataFrame({p: D.loc[(p[0] + 1, p[1]), list(V)] - D.loc[p, list(V)] for p in AJUSTE + EXAMEN}).T.astype(float)
    y0, y = real.loc[AJUSTE].to_numpy(), real.loc[EXAMEN].to_numpy()
    rng = np.random.default_rng(0)
    idx, pre = rng.integers(0, y.size, (10000, y.size)), rng.integers(0, 5, (10000, 5))

    def linea(nombre, p, contra=None):
        ref = np.abs(y) if contra is None else np.abs(y - contra)
        d = np.abs(y - p) - ref
        lo, hi = np.percentile(d.ravel()[idx].mean(axis=1), [2.5, 97.5])
        l2, h2 = np.percentile(d.mean(axis=0)[pre].mean(axis=1), [2.5, 97.5])
        print(f"  {nombre:44s} error {np.abs(y - p).mean():.2f} | diferencia {d.mean():+.2f} [{lo:+.2f}; {hi:+.2f}] "
              f"| remuestreando preguntas [{l2:+.2f}; {h2:+.2f}]")
        return lo, hi

    print(f"\nExamen: 5 pares x 5 preguntas. Repetir el último dato: error {np.abs(y).mean():.2f} puntos")
    listo = {}
    for b in ("contraste", "nivel"):
        x0, x = pred.loc[b].loc[AJUSTE].to_numpy(), pred.loc[b].loc[EXAMEN].to_numpy()
        lam = float(np.clip((x0 * y0).sum() / (x0**2).sum(), 0, 1)) if x0.any() else 0.0
        listo[b] = lam * x
        r = lambda u, v: np.corrcoef(u.ravel(), v.ravel())[0, 1]  # noqa: E731
        print(f"{b}: lambda {lam:.2f}; correlación con lo real {r(x0, y0):+.2f} en ajuste y {r(x, y):+.2f} en examen; "
              f"cambio medio previsto {np.abs(x).mean():.2f}, real {np.abs(y).mean():.2f}")
        lo, hi = linea("último dato + lambda x cambio", lam * x)
        print("  ->", "PASA" if hi < 0 else "EMPEORA" if lo > 0 else "NO PASA (no concluyente)")
        linea("sin calibrar (lambda = 1)", x)
    print("Comparaciones sin modelo de lenguaje:")
    linea("sumar el cambio medio de los pares de ajuste", np.tile(y0.mean(axis=0), (5, 1)))
    previo = np.array([real.loc[[(a - 1, t)], list(V)].to_numpy()[0] for a, t in EXAMEN if (a - 1, t) in AJUSTE + EXAMEN])
    assert len(previo) == 5
    linea("repetir el cambio del año anterior", previo)
    print("Contraste contra nivel, los dos calibrados:")
    linea("contraste menos nivel", listo["contraste"], listo["nivel"])
    for b in ("contraste", "nivel"):
        print(f"\nCambio previsto por {b}, sin calibrar / real")
        t = pred.loc[b].loc[AJUSTE + EXAMEN].round(1).astype(str) + " / " + real.loc[AJUSTE + EXAMEN].round(1).astype(str).to_numpy()
        print(t.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ver", action="store_true")
    ap.add_argument("--evaluar", action="store_true")
    a = ap.parse_args()
    ps = pedidos()
    if a.ver:
        for p in (ps[60], ps[66]):
            print(p["texto"], "\n" + "=" * 80)
        tin = sum(len(p["texto"]) / 3 + 400 for p in ps)
        print(f"{len(ps)} consultas; esperado US$ {tin * PRECIO_IN + len(ps) * 300 * PRECIO_OUT:.2f}, "
              f"máximo US$ {tin * PRECIO_IN + len(ps) * MAX_TOKENS * PRECIO_OUT:.2f}")
        return
    if not a.evaluar:
        correr(ps)
    evaluar()


if __name__ == "__main__":
    main()
