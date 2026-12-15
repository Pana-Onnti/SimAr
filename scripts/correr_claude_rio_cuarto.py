"""Primera corrida real de SimAR: agentes con Claude sobre el Censo 2022 de Río Cuarto,
evaluados contra la DINE 2023 en el mismo test congelado que las líneas de base.

    export ANTHROPIC_API_KEY=...   # o `ant auth login`
    python scripts/correr_claude_rio_cuarto.py --variantes 2 --por-celda 2

Las respuestas se guardan en data/respuestas_claude.jsonl (se puede cortar y retomar).
OJO contaminación: el modelo probablemente vio los resultados de 2023. Este backtest
es un chequeo de la tubería con datos reales, no una prueba de capacidad predictiva.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from simar.evaluacion import split_test  # noqa: E402
from simar.poblacion import SEMILLA_EDAD_EDUC, ipf  # noqa: E402

sys.path.insert(0, str(RAIZ / "scripts"))
from backtest_dine import B19, B23, shares  # noqa: E402

MODELO = "claude-opus-5-5"
COLS = ["LLA", "HNP", "JxC", "UxP", "Otros"]
CIUDAD = {"165", "186", "188"}
EDADES = {"16-29": "entre 16 y 29 años", "30-49": "entre 30 y 49 años", "50+": "50 años o más"}

# Ciego de partidos: plataformas sin nombres de partidos ni candidatos.
OPCIONES = {
    "A": "Un economista que nunca gobernó, se presenta contra 'la casta' política, propone dolarizar, "
         "cerrar el Banco Central y recortar fuerte el gasto público.",
    "B": "El gobernador actual de la provincia de Córdoba, propone un camino intermedio, federal y "
         "productivo, con eje en el interior y el campo.",
    "C": "La oposición tradicional de centroderecha: orden, seguridad y bajar el gasto con un "
         "equipo con experiencia de gobierno.",
    "D": "El ministro de Economía del gobierno nacional actual: continuidad, Estado presente, "
         "subsidios y defensa del empleo y los derechos sociales.",
    "E": "Izquierda u otra opción minoritaria.",
}
MAPA_OPC = dict(zip("ABCDE", COLS))

VARIANTES = [
    "Es octubre de 2023 en Argentina, la inflación anual supera el 100% y hay elección presidencial. "
    "Sos {bio}\n\nOpciones:\n{ops}\n\nPensá como esta persona, con sus intereses y su entorno. "
    "Devolvé la probabilidad de que vote cada opción (suman 1).",
    "Imaginá a {bio} Es la primera vuelta presidencial de octubre de 2023, con inflación de tres "
    "dígitos y salarios que no alcanzan.\n\nPropuestas:\n{ops}\n\n¿Con qué probabilidad vota cada una? "
    "Las probabilidades suman 1.",
]
ESQUEMA = {
    "type": "json_schema",
    "schema": {"type": "object", "properties": {k: {"type": "number"} for k in "ABCDE"},
               "required": list("ABCDE"), "additionalProperties": False},
}


def poblacion(censo: pd.DataFrame, por_celda: int, semilla: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    filas = []
    for cid, c in censo.iterrows():
        t = ipf(SEMILLA_EDAD_EDUC, np.array([c["p_16-29"], c["p_30-49"], c["p_50+"]]),
                np.array([1 - c["p_superior"], c["p_superior"]]))
        for i, edad in enumerate(EDADES):
            for j, educ in enumerate(["hasta_secundario", "superior"]):
                for k in range(por_celda):
                    filas.append({
                        "agente": f"{cid}-{edad}-{educ}-{k}", "circuito": cid, "edad": edad, "educ": educ,
                        "informal": bool(rng.random() < c["informalidad"]),
                        "sin_cobertura": bool(rng.random() < c["sin_cobertura"]),
                        "jubilado": bool(edad == "50+" and rng.random() < min(1, c["jubilados"] * 2)),
                        "peso": t[i, j] * c["poblacion"] / por_celda,
                        "lugar": ("la ciudad de Río Cuarto" if cid in CIUDAD else
                                  "un pueblo rural del departamento Río Cuarto" if c["rural"] > 0.3 else
                                  "una localidad chica del departamento Río Cuarto, Córdoba"),
                        "nbi": c["nbi"], "desocupacion": c["desocupacion"],
                    })
    return pd.DataFrame(filas)


def biografia(a: dict) -> str:
    educ = "terminaste estudios terciarios o universitarios (o los estás cursando)" if a["educ"] == "superior" \
        else "estudiaste hasta el secundario como máximo"
    trabajo = "estás jubilado/a" if a["jubilado"] else \
        "trabajás en negro o por tu cuenta, sin aportes" if a["informal"] else "tenés un trabajo registrado"
    salud = "no tenés obra social ni prepaga" if a["sin_cobertura"] else "tenés obra social o prepaga"
    barrio = (f"En tu zona el {a['nbi']*100:.0f}% de los hogares tiene necesidades básicas insatisfechas "
              f"y la desocupación es del {a['desocupacion']*100:.0f}%.")
    return (f"una persona de {EDADES[a['edad']]} que vive en {a['lugar']}. {educ.capitalize()}, {trabajo} "
            f"y {salud}. {barrio}")


def preguntar(cliente, a: dict, v: int) -> dict:
    ops = "\n".join(f"{k}: {t}" for k, t in OPCIONES.items())
    r = cliente.beta.messages.create(
        model=MODELO, max_tokens=4000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "low", "format": ESQUEMA},
        messages=[{"role": "user", "content": VARIANTES[v].format(bio=biografia(a), ops=ops)}],
    )
    if r.stop_reason == "refusal":
        return {"agente": a["agente"], "variante": v, "error": "refusal"}
    d = json.loads(next(b.text for b in r.content if b.type == "text"))
    return {"agente": a["agente"], "variante": v, "p": d, "modelo": r.model,
            "tokens_in": r.usage.input_tokens, "tokens_out": r.usage.output_tokens}


def recalibrar(sim: pd.DataFrame, real: pd.DataFrame, train) -> pd.DataFrame:
    """z_k = log p_k - media_j log p_j; ajuste afín por bloque estimado solo en train."""
    def z(p):
        lp = np.log(p.clip(1e-4))
        return lp.sub(lp.mean(axis=1), axis=0)
    zs, zr = z(sim), z(real.loc[sim.index])
    out = zs.copy()
    for k in COLS:
        X = np.column_stack([zs.loc[train, k], np.ones(len(train))])
        a, b = np.linalg.lstsq(X, zr.loc[train, k], rcond=None)[0]
        out[k] = a * zs[k] + b
    e = np.exp(out.sub(out.max(axis=1), axis=0))
    return e.div(e.sum(axis=1), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variantes", type=int, default=2)
    ap.add_argument("--por-celda", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    censo = pd.read_csv(RAIZ / "data/censo_circuitos_rio_cuarto.csv", dtype={"circuito": str}).set_index("circuito")
    s23, _, votos23 = shares(RAIZ / "data/dine_rio_cuarto_2023.csv", B23)
    s19, _, _ = shares(RAIZ / "data/dine_rio_cuarto_2019.csv", B19)
    s23 = s23[COLS]
    comunes = s23.index.intersection(s19.index).intersection(censo.index)
    agentes = poblacion(censo.loc[comunes], args.por_celda)

    cache = RAIZ / "data/respuestas_claude.jsonl"
    cache.parent.mkdir(exist_ok=True)
    hechas = {}
    if cache.exists():
        for l in cache.read_text().splitlines():
            d = json.loads(l)
            hechas[(d["agente"], d["variante"])] = d
    pendientes = [(a, v) for a in agentes.to_dict("records") for v in range(args.variantes)
                  if (a["agente"], v) not in hechas]
    print(f"{len(agentes)} agentes x {args.variantes} variantes; pendientes {len(pendientes)}")
    if pendientes:
        import anthropic
        cliente = anthropic.Anthropic()
        with ThreadPoolExecutor(args.workers) as ex, cache.open("a") as f:
            futs = [ex.submit(preguntar, cliente, a, v) for a, v in pendientes]
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    d = fu.result()
                except anthropic.APIError as e:
                    print("error:", type(e).__name__, getattr(e, "message", e))
                    continue
                hechas[(d["agente"], d["variante"])] = d
                f.write(json.dumps(d) + "\n")
                f.flush()
                if i % 100 == 0:
                    print(f"  {i}/{len(pendientes)}")

    resp = [d for d in hechas.values() if "p" in d and d["variante"] < args.variantes]
    tin = sum(d["tokens_in"] for d in resp)
    tout = sum(d["tokens_out"] for d in resp)
    print(f"Respuestas válidas: {len(resp)}; rechazos: {sum('error' in d for d in hechas.values())}; "
          f"tokens in/out: {tin}/{tout}; costo aprox US$ {tin * 4e-6 + tout * 20e-6:.2f}")
    P = pd.DataFrame([{**{MAPA_OPC[k]: max(v, 0) for k, v in d["p"].items()}, "agente": d["agente"]} for d in resp])
    P = P.groupby("agente")[COLS].mean()
    P = P.div(P.sum(axis=1), axis=0)
    A = agentes.set_index("agente").join(P, how="inner")
    sim = A[COLS].mul(A["peso"], axis=0).groupby(A["circuito"]).sum()
    sim = sim.div(sim.sum(axis=1), axis=0)

    test = sorted(split_test(list(comunes), sal="simar-rc-dine-v1"))
    assert (RAIZ / "splits/test_dine_rio_cuarto.txt").read_text().split() == test, "cambió el test congelado"
    train = [c for c in comunes if c not in test]
    w = votos23.loc[test]
    prom = s23.loc[train].mul(votos23.loc[train], axis=0).sum() / votos23.loc[train].sum()
    preds = {
        "Promedio del departamento (base)": pd.DataFrame([prom] * len(test), index=test),
        "SimAR crudo (Claude)": sim.loc[test],
        "SimAR recalibrado en train": recalibrar(sim, s23, train).loc[test],
    }

    def mae(p):
        err = (p[COLS] - s23.loc[test, COLS]).abs().mean(axis=1) * 100
        return float(err.mean()), float(np.average(err, weights=w))
    tabla = pd.DataFrame({k: dict(zip(["MAE_pp", "MAE_ponderado_pp"], mae(v))) for k, v in preds.items()}).T
    print("\nTest congelado (12 circuitos):")
    print(tabla.round(2).to_string())
    total = lambda p: (p[COLS].mul(w, axis=0).sum() / w.sum() * 100).round(1)  # noqa: E731
    print("\nTotal en test, real vs SimAR crudo vs recalibrado:")
    print(pd.DataFrame({"real": total(s23.loc[test]), "crudo": total(preds["SimAR crudo (Claude)"]),
                        "recalibrado": total(preds["SimAR recalibrado en train"])}).to_string())
    tabla.round(4).to_csv(RAIZ / "resultados/backtest_claude.csv")


if __name__ == "__main__":
    main()
