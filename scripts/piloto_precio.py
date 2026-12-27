"""¿Cuánto pagaría una pyme de Río Cuarto? Piloto de disposición a pagar con dueños simulados.

45 negocios (scripts/roles_economicos.py) reciben una oferta genérica: un asistente por WhatsApp conectado al sistema de
la empresa, con alertas. Cada consulta muestra UN solo precio, sin contar que hay otros. "Seguir igual" es la opción por
defecto y se listan alternativas reales con precios publicados en diciembre de 2026.

Examen previo, con dato real posterior al corte del modelo (Opus 4.6, agosto de 2025): uso de IA por rama industrial, encuesta
nadIA (CEPE-Di Tella y Fundar, 402 pymes de 10 a 249 ocupados, noviembre y diciembre de 2025). El modelo recibe el
promedio y tiene que estimar cada rama; la vara es repetir el promedio en todas.

Criterio fijado antes de correr, en pilotos/precio.md.

    python scripts/piloto_precio.py --estimar | --evaluar | (sin nada: corre y evalúa)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))

MODELO = "claude-opus-4-6"
SALIDA = RAIZ / "data/economia/respuestas_precio_claude-opus-4-6.jsonl"
TOPE_USD = 2.0
DOLAR = 1655  # pesos por dólar oficial, 24/12/2026
# (puesta en marcha, abono mensual) en dólares. La última es un control: a ese precio no debería firmar casi nadie
CELDAS = [(1200, 50), (1200, 100), (1200, 200), (1200, 400), (0, 100), (1200, 3000)]
CONTROL = (1200, 3000)
RESPUESTAS = ["firma", "prueba", "alternativa", "sigue_igual"]

REAL_IA = {"textil": 47.4, "metalmecánica": 40.6, "madera y papel": 35.1, "química y plástico": 34.7, "alimentos": 29.9,
           "minerales no metálicos": 16.3}
PROMEDIO_IA = 36.4

SISTEMA = {
    "sistema": "La empresa usa un sistema de gestión para facturar y llevar ventas, stock y cobranzas. Los reportes los arma "
               "alguien a mano cuando se los piden.",
    "planillas": "La empresa factura con lo mínimo y lleva ventas, stock y cobranzas en planillas y cuaderno. No tiene un sistema "
                 "de gestión.",
}
OFERTA = """Una empresa chica de software de Río Cuarto, con pocos clientes todavía, le ofrece esto:
- Un asistente por WhatsApp que responde preguntas sobre los datos del negocio (cuánto se vendió, quién debe, qué stock queda).
- Avisos automáticos: un cliente importante que dejó de comprar, stock por agotarse, caída de ventas.
- Se conecta en modo solo lectura al sistema que la empresa ya usa. Si no hay sistema, primero hay que ordenar los datos.
- Precio: {alta} y un abono de US$ {mes} por mes ($ {pesos}), más IVA. Mes a mes, se puede dar de baja."""
MERCADO = """Lo que ya existe, a diciembre de 2026: sistemas de gestión en la nube entre $ 100.000 y $ 400.000 por mes; bots de
WhatsApp genéricos para atender clientes entre US$ 49 y US$ 270 por mes; ChatGPT u otros asistentes por unos US$ 20 por mes; y
seguir como hasta ahora, que no cuesta plata nueva."""
CONSIGNA = """Pensá en 100 negocios reales iguales a este que escuchan la oferta en una reunión corta. La mayoría de las ofertas de
software que recibe una pyme no termina en contrato. ¿Qué hizo cada uno a los 60 días?
- firma: pagó y contrató a este precio.
- prueba: no pagó nada, pidió una prueba gratis o más tiempo.
- alternativa: resolvió con otra cosa más barata.
- sigue_igual: no hizo nada.
Primero escribí en una frase la razón más fuerte para no contratar en este negocio puntual, y en otra la más fuerte para
contratar. Después repartí los 100."""


def esquema(campos):
    return {"type": "json_schema", "schema": {"type": "object", "properties": campos, "required": list(campos),
                                              "additionalProperties": False}}


ESQ_PRECIO = esquema({"en_contra": {"type": "string"}, "a_favor": {"type": "string"}, **{k: {"type": "number"} for k in RESPUESTAS}})
ESQ_IA = esquema({"razon": {"type": "string"}, "porcentaje": {"type": "number"}})


def perfil(e: dict, sistema: str) -> str:
    quien = "La dueña" if e["duenio_sexo"] == "mujer" else "El dueño"
    gente = "sin empleados" if str(e["tamanio"]) == "0" else f"entre {e['tamanio'].replace('-', ' y ')} empleados registrados"
    locales = {1: "un local o sede", 2: "dos locales o sedes"}.get(e["locales"], "tres o más locales o sedes")
    return (f"Negocio de la ciudad de Río Cuarto, Córdoba. Actividad: {e['clae6_desc'].replace(chr(34), '')}. Tiene {gente} y {locales}. "
            f"{quien} tiene entre {e['duenio_edad']} y {e['duenio_edad'] + 9} años y estudios: {e['duenio_estudios']}. "
            + (SISTEMA[sistema]))


def armar() -> list:
    pedidos = []
    for e in pd.read_csv(RAIZ / "data/economia/empresas_entrevistadas.csv", dtype={"tamanio": str}).to_dict("records"):
        otro = "planillas" if e["sistema"] == "sistema" else "sistema"
        for (alta, mes), s in [(c, e["sistema"]) for c in CELDAS] + [((1200, 100), otro)]:
            txt_alta = f"puesta en marcha de US$ {alta} por única vez" if alta else "sin costo de puesta en marcha"
            oferta = OFERTA.format(alta=txt_alta, mes=mes, pesos=f"{mes * DOLAR:,}".replace(",", "."))
            pedidos.append({"tipo": "precio", "empresa": e["empresa"], "alta": alta, "mes": mes, "sistema": s,
                            "texto": "\n\n".join([perfil(e, s), oferta, MERCADO, CONSIGNA])})
    formas = ["¿Qué porcentaje de las pymes de esa rama usaba al menos una tecnología de inteligencia artificial?",
              "Si visitáramos 100 pymes de esa rama, ¿en cuántas encontraríamos al menos una tecnología de inteligencia artificial en uso?",
              "¿Cuántas de cada 100 empresas de esa rama decían usar alguna tecnología de inteligencia artificial?"]
    for r in REAL_IA:
        for i, f in enumerate(formas):
            pedidos.append({"tipo": "ia", "rama": r, "forma": i, "texto":
                f"Una encuesta de fines de 2025 a pymes industriales argentinas de 10 a 249 ocupados midió el uso de inteligencia "
                f"artificial. El promedio de la industria dio {str(PROMEDIO_IA).replace('.', ',')}%. Rama: {r}. {f} Puede estar por encima, por "
                f"debajo o igual al promedio. Primero escribí una razón en una frase y después el porcentaje."})
    return pedidos


def correr(pedidos):
    from correr_claude_rio_cuarto import cliente_api
    cliente = cliente_api()
    lote = cliente.messages.batches.create(requests=[{"custom_id": f"r{i}", "params": {
        "model": MODELO, "max_tokens": 1500, "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low", "format": ESQ_PRECIO if p["tipo"] == "precio" else ESQ_IA},
        "messages": [{"role": "user", "content": p["texto"]}]}} for i, p in enumerate(pedidos)])
    print("Lote creado:", lote.id)
    while cliente.messages.batches.retrieve(lote.id).processing_status != "ended":
        time.sleep(30)
    with SALIDA.open("w") as f:
        for r in cliente.messages.batches.results(lote.id):
            if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
                print("  sin respuesta válida:", r.custom_id, r.result.type)
                continue
            m = r.result.message
            p = {k: v for k, v in pedidos[int(r.custom_id[1:])].items() if k != "texto"}
            f.write(json.dumps({**p, "r": json.loads(next(x.text for x in m.content if x.type == "text")),
                                "tokens_in": m.usage.input_tokens, "tokens_out": m.usage.output_tokens}, ensure_ascii=False) + "\n")


def evaluar(reps=5000):
    d = [json.loads(x) for x in SALIDA.read_text().splitlines()]
    usd = sum(r["tokens_in"] * 5e-6 + r["tokens_out"] * 25e-6 for r in d) / 2
    print(f"{len(d)} respuestas; costo US$ {usd:.2f}\n")
    ia = pd.DataFrame([{"rama": r["rama"], "p": r["r"]["porcentaje"]} for r in d if r["tipo"] == "ia"]).groupby("rama").p.mean()
    real = pd.Series(REAL_IA)
    t = pd.DataFrame({"real": real, "simulado": ia})
    err, vara = (t.simulado - t.real).abs().mean(), (PROMEDIO_IA - t.real).abs().mean()
    print("EXAMEN, uso de IA por rama (%)\n" + t.round(1).to_string())
    print(f"error {err:.1f} pp contra {vara:.1f} de repetir el promedio: {'PASA' if err < vara else 'NO PASA'}\n")

    P = pd.DataFrame([{**{k: r[k] for k in ("empresa", "alta", "mes", "sistema")}, **{k: max(r["r"][k], 0) for k in RESPUESTAS}}
                      for r in d if r["tipo"] == "precio"])
    P[RESPUESTAS] = P[RESPUESTAS].div(P[RESPUESTAS].sum(axis=1), axis=0) * 100
    e = pd.read_csv(RAIZ / "data/economia/empresas_entrevistadas.csv", dtype={"tamanio": str})
    P = P.merge(e[["empresa", "vertical", "tamanio", "sistema"]].rename(columns={"sistema": "propio"}), on="empresa")
    B = P[P.sistema == P.propio]
    print("OFERTA, promedio de los negocios (de cada 100)\n" + B.groupby(["alta", "mes"])[RESPUESTAS].mean().round(1).to_string())
    F = B.pivot(index="empresa", columns=["alta", "mes"], values="firma").dropna()
    print(f"\nControl de US$ {CONTROL[1]} por mes: firma {F[CONTROL].mean():.1f} de 100")
    curva = F[1200][[50, 100, 200, 400]]
    baja = (curva.diff(axis=1).iloc[:, 1:] <= 0).all(axis=1).mean() * 100
    print(f"La firma nunca sube cuando sube el precio en {baja:.0f}% de los negocios")
    rng = np.random.default_rng(0)
    for nom, x in (("sin puesta en marcha menos con US$ 1.200 (abono 100)", F[(0, 100)] - F[(1200, 100)]),
                   ("abono 50 menos abono 400", F[(1200, 50)] - F[(1200, 400)])):
        x = x.to_numpy()
        lo, hi = np.percentile(x[rng.integers(0, len(x), (reps, len(x)))].mean(axis=1), [2.5, 97.5])
        print(f"{nom}: {x.mean():+.1f} [{lo:+.1f}; {hi:+.1f}]")
    S = P[(P.alta == 1200) & (P.mes == 100)].pivot(index="empresa", columns="sistema", values="firma").dropna()
    print("Con sistema y con planillas, mismo negocio (abono 100):", S.mean().round(1).to_dict())
    print("\nFirma por rubro (de cada 100)\n" + B.pivot_table(index="vertical", columns=["alta", "mes"], values="firma").round(1).to_string())
    print("\nFirma por tamaño\n" + B.pivot_table(index="tamanio", columns=["alta", "mes"], values="firma").round(1).to_string())
    print("\nIngreso mensual por cada 100 reuniones (US$)\n"
          + (F[1200][[50, 100, 200, 400]].mean() * np.array([50, 100, 200, 400])).round(0).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimar", action="store_true")
    ap.add_argument("--evaluar", action="store_true")
    args = ap.parse_args()
    if args.evaluar:
        return evaluar()
    pedidos = armar()
    costo = sum(len(p["texto"]) / 2.4 * 5e-6 + 230 * 25e-6 for p in pedidos) / 2
    print(f"{len(pedidos)} consultas, costo estimado US$ {costo:.2f} (Batch API)")
    if args.estimar:
        print(pedidos[0]["texto"], "\n---\n", pedidos[-1]["texto"])
        return
    if costo > TOPE_USD:
        sys.exit(f"Supera el tope de US$ {TOPE_USD}: no se manda nada")
    correr(pedidos)
    evaluar()


if __name__ == "__main__":
    main()
