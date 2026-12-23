"""¿El planteo tapa la economía? Diagnóstico, no mide acierto.

Los mismos 28 agentes de train votan con el bolsillo muy bien o muy mal, y con todo lo demás igual, en cuatro combinaciones:
- datos: "foto" (los campos de la EPH que ya usábamos, llevados al extremo) o "cambio" (la foto más una frase que dice
  cómo cambió el hogar desde que asumió el gobierno actual, sin decir de quién es el mérito o la culpa);
- consigna: "actual" (partí de tu voto 2023, la mayoría sigue igual) o "replanteada" (primero escribí en una o dos frases
  cómo te fue con este gobierno y cuánto pesa; después las probabilidades; sin decir que la mayoría sigue igual).

Efecto = P(LLA | bolsillo bien) - P(LLA | bolsillo mal), en puntos, de a pares por agente.

    python scripts/piloto_sensibilidad.py --estimar   # sin API: consignas y costo
    python scripts/piloto_sensibilidad.py             # corre y evalúa
    python scripts/piloto_sensibilidad.py --evaluar
"""
import argparse
import itertools
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import correr_claude_rio_cuarto as M  # noqa: E402

MODELO = "claude-opus-4-6"
SALIDA = M.RAIZ / "data/cordoba/respuestas_sensibilidad_claude-opus-4-6.jsonl"
CUPOS = "HNP:8,JxC:8,LLA:6,UxP:6"
TOPE_USD = 1.25
COLS = ["LLA", "PU", "DC", "FP", "Otros"]
SALIDA_SUPUESTA = {"actual": 45, "replanteada": 150}

BIEN = {"situacion": "registrado", "CAT_OCUP": 3, "cobertura": "con", "decil": 9, "V13": 2, "V14": 2, "V15": 2, "V16": 2, "V17": 2}
MAL = {"situacion": "desocupado", "CAT_OCUP": 0, "cobertura": "sin", "decil": 1, "V13": 1, "V14": 1, "V15": 1, "V16": 1, "V17": 1}
CAMBIO = {
    "bien": "Desde que asumió el gobierno actual, en diciembre de 2023, a tu hogar le fue mucho mejor: conseguiste un trabajo "
            "más estable, la plata te rinde más y dejaron de endeudarse para llegar a fin de mes.",
    "mal": "Desde que asumió el gobierno actual, en diciembre de 2023, a tu hogar le fue mucho peor: perdiste el trabajo, la "
           "plata te rinde menos y empezaron a endeudarse para llegar a fin de mes.",
}
VIEJO = M.VARIANTES_SWING_2025[0].split("\n\n")[-1]
NUEVO = (
    "Votá como esta persona. Primero escribí, en una o dos frases, cómo le fue a tu hogar con el gobierno actual, si eso te acerca "
    "o te aleja de él, y cuánto pesa eso frente a tus ideas y a lo que votaste en 2023. Después, en línea con lo que escribiste, "
    "devolvé la probabilidad de que vote cada opción (suman 1)."
)
ESQUEMA_RAZON = {"type": "json_schema", "schema": {
    "type": "object", "properties": {"razon": {"type": "string"}, **{k: {"type": "number"} for k in "ABCDE"}},
    "required": ["razon", *"ABCDE"], "additionalProperties": False}}


def armar():
    with tempfile.TemporaryDirectory() as t:  # el pickle trae respuestas de LAPOP: se borra acá mismo
        f = f"{t}/agentes.pkl"
        viejo, sys.argv = sys.argv, ["x", *("--eleccion 2025 --modelo claude-opus-4-6 --ambito cordoba --muestra 150 --por-celda 1 "
                                            "--variantes 1 --sin-ejemplo --capas ancla_rama_swing_valores_opc2_eph").split(),
                                     "--piloto", CUPOS, "--guardar-agentes", f]
        try:
            M.main()
        finally:
            sys.argv = viejo
        agentes, cfg = pd.read_pickle(f)
    ops = "\n".join(f"{k}: {x}" for k, x in cfg["opciones"].items())
    pedidos = []
    for a, datos, consigna, bolsillo in itertools.product(agentes.to_dict("records"), ["foto", "cambio"],
                                                          ["actual", "replanteada"], ["bien", "mal"]):
        b = dict(a, rama=None, eph={**a["eph"], **(BIEN if bolsillo == "bien" else MAL)})
        bio = M.biografia(b)
        if datos == "cambio":
            bio = bio.replace(" En tu zona el ", f" {CAMBIO[bolsillo]} En tu zona el ", 1)
            assert CAMBIO[bolsillo] in bio
        texto = cfg["variantes"][0].format(bio=bio, ops=ops)
        if consigna == "replanteada":
            assert VIEJO in texto
            texto = texto.replace(VIEJO, NUEVO)
        pedidos.append({"agente": a["agente"], "datos": datos, "consigna": consigna, "bolsillo": bolsillo, "texto": texto})
    return pedidos


def correr(pedidos):
    cliente = M.cliente_api()
    reqs = [{"custom_id": f"r{i}", "params": {
        "model": MODELO, "max_tokens": 1500, "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low", "format": ESQUEMA_RAZON if p["consigna"] == "replanteada" else M.ESQUEMA},
        "messages": [{"role": "user", "content": p["texto"]}]}} for i, p in enumerate(pedidos)]
    lote = cliente.messages.batches.create(requests=reqs)
    print("Lote creado:", lote.id)
    while cliente.messages.batches.retrieve(lote.id).processing_status != "ended":
        time.sleep(30)
    with SALIDA.open("w") as f:
        for r in cliente.messages.batches.results(lote.id):
            p = pedidos[int(r.custom_id[1:])]
            if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
                print("  sin respuesta válida:", r.custom_id, r.result.type)
                continue
            m = r.result.message
            d = json.loads(next(x.text for x in m.content if x.type == "text"))
            # la razón no se guarda: puede repetir respuestas del encuestado de LAPOP
            f.write(json.dumps({**{k: p[k] for k in ("agente", "datos", "consigna", "bolsillo")}, "p": {k: d[k] for k in "ABCDE"},
                                "tokens_in": m.usage.input_tokens, "tokens_out": m.usage.output_tokens}) + "\n")


def evaluar(reps=5000):
    d = [json.loads(x) for x in SALIDA.read_text().splitlines()]
    P = pd.DataFrame([{**{k: r[k] for k in ("agente", "datos", "consigna", "bolsillo")},
                       **{c: max(r["p"][k], 0) for k, c in zip("ABCDE", COLS)}} for r in d])
    P[COLS] = P[COLS].div(P[COLS].sum(axis=1), axis=0) * 100
    usd = sum(r["tokens_in"] * 5e-6 + r["tokens_out"] * 25e-6 for r in d) / 2
    print(f"{len(P)} respuestas; costo US$ {usd:.2f}")
    rng = np.random.default_rng(0)
    filas, efectos = [], {}
    for (datos, consigna), g in P.groupby(["datos", "consigna"]):
        t = g.pivot(index="agente", columns="bolsillo", values=COLS).dropna()
        dif = t["LLA"]["bien"] - t["LLA"]["mal"]
        efectos[datos, consigna] = dif
        voto = dif.index.str.rsplit("-", n=1).str[1]
        x = dif.to_numpy()
        lo, hi = np.percentile(x[rng.integers(0, len(x), (reps, len(x)))].mean(axis=1), [2.5, 97.5])
        filas.append({"datos": datos, "consigna": consigna, "n": len(x), "LLA_bien": t["LLA"]["bien"].mean(),
                      "LLA_mal": t["LLA"]["mal"].mean(), "efecto": x.mean(), "ic_lo": lo, "ic_hi": hi,
                      **{f"efecto_{v}": dif[voto == v].mean() for v in ("HNP", "JxC", "LLA", "UxP")}})
    print(pd.DataFrame(filas).round(1).to_string(index=False))
    for nom, a, b in (("consigna replanteada menos actual, con datos 'foto'", ("foto", "replanteada"), ("foto", "actual")),
                      ("consigna replanteada menos actual, con datos 'cambio'", ("cambio", "replanteada"), ("cambio", "actual")),
                      ("datos 'cambio' menos 'foto', con la consigna actual", ("cambio", "actual"), ("foto", "actual"))):
        x = (efectos[a] - efectos[b]).dropna().to_numpy()
        lo, hi = np.percentile(x[rng.integers(0, len(x), (reps, len(x)))].mean(axis=1), [2.5, 97.5])
        print(f"{nom}: {x.mean():+.1f} pp [{lo:+.1f}; {hi:+.1f}]")
    print("\nVoto medio por combinación (%):")
    print(P.groupby(["datos", "consigna", "bolsillo"])[COLS].mean().round(0).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimar", action="store_true")
    ap.add_argument("--evaluar", action="store_true")
    args = ap.parse_args()
    if args.evaluar:
        return evaluar()
    pedidos = armar()
    costo = sum(len(p["texto"]) / 2.4 * 5e-6 + SALIDA_SUPUESTA[p["consigna"]] * 25e-6 for p in pedidos) / 2
    print(f"{len(pedidos)} llamadas, costo estimado US$ {costo:.2f} (Batch API)")
    if args.estimar:
        for p in pedidos[4:8]:
            print(f"--- {p['datos']} / {p['consigna']} / {p['bolsillo']}\n{p['texto']}\n")
        return
    if costo > TOPE_USD:
        sys.exit(f"Supera el tope de US$ {TOPE_USD}: no se manda nada")
    correr(pedidos)
    evaluar()


if __name__ == "__main__":
    main()
