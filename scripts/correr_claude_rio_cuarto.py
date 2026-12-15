"""Primera corrida real de SimAR: agentes con Claude sobre el Censo 2022 de Río Cuarto,
evaluados contra la DINE 2023 en el mismo test congelado que las líneas de base.

    export ANTHROPIC_API_KEY=...   # o `ant auth login`
    python scripts/correr_claude_rio_cuarto.py --variantes 2 --por-celda 2
    python scripts/correr_claude_rio_cuarto.py --eleccion 2025 --modelo claude-opus-4-6   # sin contaminación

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

B25 = {"ALIANZA LA LIBERTAD AVANZA": "LLA", "ALIANZA PROVINCIAS UNIDAS": "PU",
       "DEFENDAMOS CÓRDOBA": "DC", "ALIANZA FUERZA PATRIA": "FP"}
CIUDAD = {"165", "186", "188"}
EDADES = {"16-29": "entre 16 y 29 años", "30-49": "entre 30 y 49 años", "50+": "50 años o más"}

# Ciego de partidos: plataformas sin nombres de partidos ni candidatos.
OPCIONES_2023 = {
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
OPCIONES_2025 = {
    "A": "La lista del gobierno nacional actual, que bajó la inflación con un ajuste fuerte del gasto, "
         "desregulación y apertura; pide apoyo en el Congreso para seguir con las reformas.",
    "B": "La lista del peronismo cordobés y el exgobernador de la provincia, aliado con otros gobernadores: "
         "un camino del medio, federal y productivo, ni ajuste salvaje ni vuelta al pasado.",
    "C": "Una lista peronista cordobesa crítica del ajuste, con dirigentes de tradición en el peronismo "
         "provincial, que defiende jubilados, salud y educación pública.",
    "D": "La oposición peronista nacional alineada con el gobierno anterior, de confrontación abierta con "
         "el gobierno actual.",
    "E": "Radicales, libertarios disidentes, izquierda u otra opción minoritaria.",
}
VARIANTES_2025 = [
    "Es octubre de 2025 en Argentina y se eligen diputados nacionales. La inflación bajó mucho respecto "
    "de 2023, pero hay ajuste y la actividad está despareja. Sos {bio}\n\nOpciones en Córdoba:\n{ops}\n\n"
    "Pensá como esta persona, con sus intereses y su entorno. Devolvé la probabilidad de que vote cada "
    "opción (suman 1).",
    "Imaginá a {bio} Es la elección legislativa de octubre de 2025: la inflación bajó, pero muchos sienten "
    "el ajuste en el bolsillo.\n\nListas a diputados en Córdoba:\n{ops}\n\n¿Con qué probabilidad vota cada "
    "una? Las probabilidades suman 1.",
]
ELECCIONES = {
    "2023": {"cols": ["LLA", "HNP", "JxC", "UxP", "Otros"], "opciones": OPCIONES_2023,
             "archivo": "data/dine_rio_cuarto_2023.csv", "mapa": B23,
             "anterior": ("data/dine_rio_cuarto_2019.csv", B19)},
    "2025": {"cols": ["LLA", "PU", "DC", "FP", "Otros"], "opciones": OPCIONES_2025,
             "archivo": "data/dine_rio_cuarto_2025_diputados.csv", "mapa": B25,
             "anterior": ("data/dine_rio_cuarto_2023.csv", B23)},
}

VARIANTES_2023 = [
    "Es octubre de 2023 en Argentina, la inflación anual supera el 100% y hay elección presidencial. "
    "Sos {bio}\n\nOpciones:\n{ops}\n\nPensá como esta persona, con sus intereses y su entorno. "
    "Devolvé la probabilidad de que vote cada opción (suman 1).",
    "Imaginá a {bio} Es la primera vuelta presidencial de octubre de 2023, con inflación de tres "
    "dígitos y salarios que no alcanzan.\n\nPropuestas:\n{ops}\n\n¿Con qué probabilidad vota cada una? "
    "Las probabilidades suman 1.",
]
ELECCIONES["2023"]["variantes"] = VARIANTES_2023
ELECCIONES["2025"]["variantes"] = VARIANTES_2025
ESQUEMA = {
    "type": "json_schema",
    "schema": {"type": "object", "properties": {k: {"type": "number"} for k in "ABCDE"},
               "required": list("ABCDE"), "additionalProperties": False},
}


PRECIOS = {"claude-opus-5-5": (4e-6, 20e-6), "claude-opus-4-6": (5e-6, 25e-6), "claude-sonnet-5-5": (2e-6, 10e-6)}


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


def preguntar(cliente, a: dict, v: int, cfg: dict, modelo: str) -> dict:
    ops = "\n".join(f"{k}: {t}" for k, t in cfg["opciones"].items())
    pedido = dict(model=modelo, max_tokens=4000, output_config={"effort": "low", "format": ESQUEMA},
                  messages=[{"role": "user", "content": cfg["variantes"][v].format(bio=biografia(a), ops=ops)}])
    if modelo in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"):
        r = cliente.beta.messages.create(**pedido, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    else:  # p. ej. claude-opus-4-6 (corte de entrenamiento ago-2025, anterior a la elección 2025)
        r = cliente.messages.create(**pedido, thinking={"type": "adaptive"})
    if r.stop_reason == "refusal":
        return {"agente": a["agente"], "variante": v, "error": "refusal"}
    d = json.loads(next(b.text for b in r.content if b.type == "text"))
    return {"agente": a["agente"], "variante": v, "p": d, "modelo": r.model,
            "tokens_in": r.usage.input_tokens, "tokens_out": r.usage.output_tokens}


def _z(p):
    lp = np.log(p.clip(1e-4))
    return lp.sub(lp.mean(axis=1), axis=0)


def recalibrar(sim: pd.DataFrame, real: pd.DataFrame, train, modo: str = "afin") -> pd.DataFrame:
    """z_k = log p_k - media_j log p_j. modo: 'ninguno', 'sesgo' (z + b_k) o 'afin' (a_k z + b_k).
    Se estima solo con los circuitos de `train`."""
    if modo == "ninguno":
        return sim.copy()
    zs, zr = _z(sim), _z(real.loc[sim.index])
    out = zs.copy()
    for k in sim.columns:
        if modo == "sesgo":
            out[k] = zs[k] + (zr.loc[train, k] - zs.loc[train, k]).mean()
        else:
            X = np.column_stack([zs.loc[train, k], np.ones(len(train))])
            a, b = np.linalg.lstsq(X, zr.loc[train, k], rcond=None)[0]
            out[k] = a * zs[k] + b
    e = np.exp(out.sub(out.max(axis=1), axis=0))
    return e.div(e.sum(axis=1), axis=0)


def elegir_correccion(sim, real, train, pesos) -> str:
    """Validación cruzada dejando un circuito afuera, solo dentro de train."""
    def err(modo):
        e = []
        for c in train:
            resto = [t for t in train if t != c]
            p = recalibrar(sim, real, resto, modo).loc[c]
            e.append((p - real.loc[c, sim.columns]).abs().mean() * pesos.loc[c])
        return sum(e)
    return min(["ninguno", "sesgo", "afin"], key=err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variantes", type=int, default=2)
    ap.add_argument("--por-celda", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eleccion", choices=list(ELECCIONES), default="2023")
    ap.add_argument("--modelo", default="claude-opus-5-5")
    args = ap.parse_args()
    cfg = ELECCIONES[args.eleccion]
    COLS = cfg["cols"]
    MAPA_OPC = dict(zip("ABCDE", COLS))

    censo = pd.read_csv(RAIZ / "data/censo_circuitos_rio_cuarto.csv", dtype={"circuito": str}).set_index("circuito")
    s23, _, votos23 = shares(RAIZ / cfg["archivo"], cfg["mapa"])  # s23 = elección objetivo
    s19, _, _ = shares(RAIZ / cfg["anterior"][0], cfg["anterior"][1])  # s19 = elección anterior
    s23 = s23[COLS]
    comunes = s23.index.intersection(s19.index).intersection(censo.index)
    agentes = poblacion(censo.loc[comunes], args.por_celda)

    sufijo = "" if (args.eleccion, args.modelo) == ("2023", "claude-opus-5-5") else f"_{args.eleccion}_{args.modelo}"
    cache = RAIZ / f"data/respuestas_claude{sufijo}.jsonl"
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
            futs = [ex.submit(preguntar, cliente, a, v, cfg, args.modelo) for a, v in pendientes]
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
          f"tokens in/out: {tin}/{tout}; costo aprox US$ {tin * PRECIOS[args.modelo][0] + tout * PRECIOS[args.modelo][1]:.2f}")
    P = pd.DataFrame([{**{MAPA_OPC[k]: max(v, 0) for k, v in d["p"].items()}, "agente": d["agente"]} for d in resp])
    P = P.groupby("agente")[COLS].mean()
    P = P.div(P.sum(axis=1), axis=0)
    A = agentes.set_index("agente").join(P, how="inner")
    sim = A[COLS].mul(A["peso"], axis=0).groupby(A["circuito"]).sum()
    sim = sim.div(sim.sum(axis=1), axis=0)

    test = sorted(split_test(list(comunes), sal="simar-rc-dine-v1"))
    congelado = RAIZ / f"splits/test_dine_rio_cuarto{'' if args.eleccion == '2023' else '_' + args.eleccion}.txt"
    if congelado.exists():
        assert congelado.read_text().split() == test, "cambió el test congelado"
    else:
        congelado.write_text("\n".join(test) + "\n")
    train = [c for c in comunes if c not in test]
    modo = elegir_correccion(sim, s23, train, votos23)
    print(f"Corrección elegida por validación cruzada en train: {modo}")
    w = votos23.loc[test]
    prom = s23.loc[train].mul(votos23.loc[train], axis=0).sum() / votos23.loc[train].sum()
    preds = {
        "Promedio del departamento (base)": pd.DataFrame([prom] * len(test), index=test),
        "SimAR crudo (Claude)": sim.loc[test],
        "SimAR recalibrado en train": recalibrar(sim, s23, train).loc[test],
        f"SimAR con corrección elegida en train ({modo})": recalibrar(sim, s23, train, modo).loc[test],
    }
    # Elección anterior -> objetivo, regresión en log-ratios (ridge, lambda por LOO en train).
    from backtest_dine import elegir_lambda, log_ratio, desde_lr
    ant_cols = list(s19.columns)
    X = np.column_stack([np.ones(len(comunes)), log_ratio(s19.loc[comunes, ant_cols])])
    Z = log_ratio(s23.loc[comunes])
    tr = comunes.isin(train)
    lam = elegir_lambda(X[tr], Z[tr])
    B = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ Z[tr])
    preds["Elección anterior -> objetivo (base)"] = desde_lr(X[~tr] @ B, COLS, comunes[~tr])

    def mae(p):
        err = (p[COLS] - s23.loc[test, COLS]).abs().mean(axis=1) * 100
        return float(err.mean()), float(np.average(err, weights=w))
    tabla = pd.DataFrame({k: dict(zip(["MAE_pp", "MAE_ponderado_pp"], mae(v))) for k, v in preds.items()}).T
    print(f"\nElección {args.eleccion}, modelo {args.modelo}. Test congelado ({len(test)} circuitos):")
    print(tabla.round(2).to_string())
    total = lambda p: (p[COLS].mul(w, axis=0).sum() / w.sum() * 100).round(1)  # noqa: E731
    print("\nTotal en test, real vs SimAR crudo vs recalibrado:")
    print(pd.DataFrame({"real": total(s23.loc[test]), "crudo": total(preds["SimAR crudo (Claude)"]),
                        "recalibrado": total(preds["SimAR recalibrado en train"])}).to_string())
    tabla.round(4).to_csv(RAIZ / f"resultados/backtest_claude{sufijo}.csv")


if __name__ == "__main__":
    main()
