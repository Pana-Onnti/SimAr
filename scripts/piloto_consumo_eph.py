"""Piloto: ¿los agentes responden sobre consumo como los hogares reales de la EPH del 2T 2026?

Cada agente es un jefe o jefa de hogar con el perfil (sexo, edad, educación, trabajo, hogar, ingreso relativo, ciudad)
de un hogar de la EPH del 2T 2025. Al modelo no se le muestran las respuestas de ese hogar ni ningún porcentaje.
300 agentes: 30 por cada cruce de sexo y edad (31 aglomerados), 30 de Río Cuarto y 30 de Gran Córdoba.

    pip install pandas "anthropic<1"
    export ANTHROPIC_API_KEY=...            # nunca en el repo
    python scripts/piloto_consumo_eph.py --estimar   # muestra un prompt y el costo, sin llamar a la API
    python scripts/piloto_consumo_eph.py             # corre lo pendiente y evalúa
    python scripts/piloto_consumo_eph.py --evaluar   # solo evalúa lo ya respondido

Regla fijada antes de correr (22/12/2026). Se mira el error absoluto medio en las 40 celdas (8 grupos x 5 preguntas)
contra la EPH del 2T 2026. La vara es repetir el dato del 2T 2025. Pasa si todo el IC 95% del error de los agentes queda
debajo de la vara; se descarta si queda todo arriba; si la cruza, no es concluyente.
"""
import argparse
import json
import os
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from preparar_contraste_eph import CLAVE, CORTES, EDADES, PREGUNTAS, SEXO, leer

RAIZ = Path(__file__).resolve().parent.parent
ZIP = RAIZ / "data/raw/EPH_usu_2_Trim_2025_txt.zip"
URL = "https://www.indec.gob.ar/ftp/cuadros/menusuperior/eph/EPH_usu_2_Trim_2025_txt.zip"
CACHE = RAIZ / "data/contraste/respuestas_piloto_consumo_claude-opus-4-6.jsonl"
MODELO, PRECIO_IN, PRECIO_OUT = "claude-opus-4-6", 5e-6, 25e-6
TOKENS_OUT_SUPUESTOS = 150
POR_GRUPO = 30

AGLOMERADOS = {
    2: "Gran La Plata", 3: "Bahía Blanca", 4: "Gran Rosario", 5: "Gran Santa Fe", 6: "Gran Paraná", 7: "Posadas",
    8: "Gran Resistencia", 9: "Comodoro Rivadavia", 10: "Gran Mendoza", 12: "Corrientes", 13: "Gran Córdoba",
    14: "Concordia", 15: "Formosa", 17: "Neuquén", 18: "Santiago del Estero", 19: "San Salvador de Jujuy",
    20: "Río Gallegos", 22: "Gran Catamarca", 23: "Gran Salta", 25: "La Rioja", 26: "Gran San Luis",
    27: "Gran San Juan", 29: "Gran Tucumán", 30: "Santa Rosa, La Pampa", 31: "Ushuaia o Río Grande",
    32: "la Ciudad de Buenos Aires", 33: "el Gran Buenos Aires", 34: "Mar del Plata", 36: "Río Cuarto, Córdoba",
    38: "San Nicolás o Villa Constitución", 91: "Rawson o Trelew", 93: "Viedma o Carmen de Patagones",
}
EDUCACION = {1: "primario incompleto", 2: "primario completo", 3: "secundario incompleto", 4: "secundario completo",
             5: "estudios superiores incompletos", 6: "estudios superiores completos", 7: "sin instrucción formal"}
OCUPACION = {1: "sos patrón o patrona de un negocio", 2: "trabajás por tu cuenta", 3: "trabajás en relación de dependencia",
             4: "trabajás en un negocio familiar"}
VIVIENDA = {1: "Son dueños de la vivienda.", 2: "Son dueños de la vivienda, pero no del terreno.", 3: "Alquilan."}
TEXTOS = {
    "V13": "¿Tuvieron que gastar lo que tenían ahorrado?",
    "V14": "¿Tuvieron que pedir préstamos a familiares o amigos?",
    "V15": "¿Tuvieron que pedir préstamos a bancos, financieras, etc.?",
    "V16": "¿Compran en cuotas o al fiado, con tarjeta de crédito o libreta?",
    "V17": "¿Tuvieron que vender alguna de sus pertenencias?",
}
ESQUEMA = {"type": "json_schema", "schema": {
    "type": "object", "properties": {v: {"type": "number"} for v in TEXTOS},
    "required": list(TEXTOS), "additionalProperties": False}}


def perfiles() -> pd.DataFrame:
    if not ZIP.exists():
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        print("Bajando la EPH del 2T 2025 del INDEC...")
        urllib.request.urlretrieve(URL, ZIP)
    z = zipfile.ZipFile(ZIP)
    h = leer(z, "hogar", CLAVE + ["REALIZADA", "AGLOMERADO", "PONDERA", "II7", "IX_TOT", "IX_MEN10", "DECCFR"])
    p = leer(z, "individual", CLAVE + ["CH03", "CH04", "CH06", "NIVEL_ED", "ESTADO", "CAT_OCUP"])
    h = h[h.REALIZADA == 1].merge(p[p.CH03 == 1], on=CLAVE, validate="1:1").sort_values(CLAVE)
    h["DECCFR"] = pd.to_numeric(h.DECCFR, errors="coerce")
    h["sexo"] = h.CH04.map(SEXO)
    h["edad"] = pd.cut(h.CH06, CORTES, labels=EDADES).astype(str)
    return h


def muestra(g: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Muestreo sistemático proporcional al ponderador, ordenado por ingreso: cada agente pesa lo mismo."""
    g = g.sort_values(["DECCFR", *CLAVE])
    acum = g.PONDERA.cumsum().to_numpy(float)
    puntos = (np.arange(n) + rng.random()) * acum[-1] / n
    return g.iloc[np.searchsorted(acum, puntos)]


def armar_agentes() -> pd.DataFrame:
    h, rng = perfiles(), np.random.default_rng(20261222)
    grupos = {f"31 aglomerados|{s}|{e}": h[(h.sexo == s) & (h.edad == e)] for s in SEXO.values() for e in EDADES}
    grupos["Río Cuarto|todos|todas"] = h[h.AGLOMERADO == 36]
    grupos["Gran Córdoba|todos|todas"] = h[h.AGLOMERADO == 13]
    partes = []
    for nombre, g in grupos.items():
        m = muestra(g, POR_GRUPO, rng).assign(grupo=nombre)
        partes.append(m.assign(agente=[f"{nombre}|{i}" for i in range(len(m))]))
    return pd.concat(partes, ignore_index=True)


def prompt(a: dict) -> str:
    quien = "una mujer" if a["CH04"] == 2 else "un varón"
    if a["ESTADO"] == 1:
        trabajo = OCUPACION.get(a["CAT_OCUP"], "trabajás")
    elif a["ESTADO"] == 2:
        trabajo = "estás sin trabajo y buscando"
    else:
        trabajo = "no trabajás ni buscás trabajo" + (" (edad jubilatoria)" if a["CH06"] >= 65 else "")
    hogar = "Vivís en un hogar de una sola persona." if a["IX_TOT"] == 1 else (
        f"En tu hogar son {a['IX_TOT']} personas" + (f", {a['IX_MEN10']} menores de 10 años." if a["IX_MEN10"] else "."))
    d = a["DECCFR"]
    ingreso = f" El ingreso por persona de tu hogar está en el decil {int(d)} de 10 (1 es el más pobre)." if 1 <= d <= 10 else ""
    educ = EDUCACION.get(a["NIVEL_ED"])
    vivienda = VIVIENDA.get(a["II7"], "La vivienda no es propia ni alquilada.")
    preguntas = "\n".join(f"{k}: {t}" for k, t in TEXTOS.items())
    return (
        f"Sos {quien} de {a['CH06']} años, jefe o jefa de hogar en {AGLOMERADOS[a['AGLOMERADO']]}, Argentina."
        f"{f' Nivel educativo: {educ}.' if educ else ''} Hoy {trabajo}. {hogar} {vivienda}{ingreso}\n\n"
        "Es el segundo trimestre de 2026 y te encuesta el INDEC. Pregunta por los últimos tres meses de tu hogar:\n"
        f"{preguntas}\n\n"
        "Para cada pregunta, dá la probabilidad (de 0 a 1) de que un hogar así conteste que sí. "
        "Pensá en lo que hacen de verdad los hogares como el tuyo en esa ciudad, no en un promedio del país."
    )


def leidas() -> dict:
    if not CACHE.exists():
        return {}
    return {r["agente"]: r for r in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines())}


def conectar():
    """Cliente ya probado con un pedido gratis (contar tokens), para que un problema de acceso salte antes de gastar.

    Las keys de toda la organización exigen el header anthropic-workspace-id. Se toma de ANTHROPIC_WORKSPACE_ID o,
    si falta, se busca: sirve el único workspace que haya o el que se llame Default. No se imprimen nombres ni IDs.
    """
    import anthropic

    def probar(c):
        c.messages.count_tokens(model=MODELO, messages=[{"role": "user", "content": "hola"}])
        return c

    cliente = anthropic.Anthropic()
    if ws := os.environ.get("ANTHROPIC_WORKSPACE_ID"):
        return probar(cliente.with_options(default_headers={"anthropic-workspace-id": ws}))
    try:
        return probar(cliente)
    except anthropic.BadRequestError as e:
        if "workspace" not in str(e).lower():
            raise
    r = cliente.get("/v1/organizations/workspaces", cast_to=object,
                    options={"params": {"include_default": "true", "limit": 1000}})
    todos = [w for w in r["data"] if not w.get("archived_at")]
    elegidos = todos if len(todos) == 1 else [w for w in todos if w["name"].lower() in ("default", "default workspace")]
    if len(elegidos) != 1:
        raise SystemExit(f"La key ve {len(todos)} workspaces y no sé cuál usar: definí ANTHROPIC_WORKSPACE_ID.")
    return probar(cliente.with_options(default_headers={"anthropic-workspace-id": elegidos[0]["id"]}))


def correr(agentes: pd.DataFrame, tope_usd: float):
    cliente, hechas = conectar(), leidas()
    pendientes = [a for a in agentes.to_dict("records") if a["agente"] not in hechas]
    gasto, frenar = 0.0, threading.Event()

    def pedir(a):
        if frenar.is_set():
            return None
        r = cliente.messages.create(
            model=MODELO, max_tokens=4000, thinking={"type": "adaptive"},
            output_config={"effort": "low", "format": ESQUEMA}, messages=[{"role": "user", "content": prompt(a)}])
        if r.stop_reason != "end_turn":
            raise RuntimeError(f"{a['agente']}: terminó con {r.stop_reason}")
        p = json.loads(next(b.text for b in r.content if b.type == "text"))
        if not all(0 <= p[v] <= 1 for v in TEXTOS):
            raise ValueError(f"{a['agente']}: probabilidad fuera de rango {p}")
        return {"agente": a["agente"], "grupo": a["grupo"], "p": p, "modelo": r.model,
                "tokens_in": r.usage.input_tokens, "tokens_out": r.usage.output_tokens}

    with CACHE.open("a", encoding="utf-8") as f, ThreadPoolExecutor(8) as ex:
        for vuelta in range(2):  # la segunda reintenta solo lo que falló
            futuros, fallidas = {ex.submit(pedir, a): a for a in pendientes}, []
            for fut in as_completed(futuros):
                try:
                    d = fut.result()
                except Exception as e:
                    print(f"Falló {futuros[fut]['agente']}: {type(e).__name__}: {e}")
                    fallidas.append(futuros[fut])
                    if len(fallidas) >= 20:  # algo anda mal en general: no seguir gastando
                        frenar.set()
                    continue
                if d is None:
                    continue
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                gasto += d["tokens_in"] * PRECIO_IN + d["tokens_out"] * PRECIO_OUT
                if gasto >= tope_usd and not frenar.is_set():
                    frenar.set()
                    print(f"Freno: se llegó al tope de US$ {tope_usd:.2f}")
            pendientes = fallidas
            if not pendientes or frenar.is_set():
                break
    print(f"Gasto de esta corrida: US$ {gasto:.2f}")


def real(periodo: str) -> pd.DataFrame:
    d = pd.read_csv(RAIZ / f"data/contraste/eph_hogares_{periodo}.csv")
    d["grupo"] = d.ambito + "|" + d.sexo_jefe + "|" + d.edad_jefe
    return d.pivot(index="grupo", columns="pregunta", values="pct_si")[list(PREGUNTAS)]


def evaluar(agentes: pd.DataFrame):
    hechas = leidas()
    faltan = [a for a in agentes.agente if a not in hechas]
    if faltan:
        raise SystemExit(f"Faltan {len(faltan)} de {len(agentes)} respuestas: no se evalúa a medias.")
    r = pd.DataFrame([{"grupo": hechas[a]["grupo"], **hechas[a]["p"]} for a in agentes.agente]).set_index("grupo") * 100
    ahora, antes = real("2026t2"), real("2025t2")
    pais = "31 aglomerados|todos|todas"
    rng = np.random.default_rng(0)
    bloques = {"40 celdas de sexo y edad": [g for g in r.index.unique() if g.startswith("31")],
               "Río Cuarto": ["Río Cuarto|todos|todas"], "Gran Córdoba": ["Gran Córdoba|todos|todas"]}
    print(r.groupby(level=0).mean().round(1).to_string(), "\n")
    for nombre, gs in bloques.items():
        obj = ahora.loc[gs].to_numpy()
        datos = np.stack([r.loc[g].to_numpy() for g in gs])  # grupo x agente x pregunta
        mae = np.abs(datos.mean(1) - obj).mean()
        n = datos.shape[1]
        boot = [np.abs(np.stack([d[rng.integers(0, n, n)].mean(0) for d in datos]) - obj).mean() for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        vara = np.abs(antes.loc[gs].to_numpy() - obj).mean()
        plano = np.abs(antes.loc[pais].to_numpy() - obj).mean()
        veredicto = "pasa" if hi < vara else "se descarta" if lo > vara else "no concluyente"
        print(f"{nombre}: agentes {mae:.2f} pp (IC95 {lo:.2f} a {hi:.2f}); repetir 2T 2025 {vara:.2f}; "
              f"promedio del país 2T 2025 {plano:.2f} -> {veredicto}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimar", action="store_true")
    ap.add_argument("--evaluar", action="store_true")
    ap.add_argument("--tope-usd", type=float, default=2.0, help="deja de mandar pedidos al llegar a este gasto")
    args = ap.parse_args()
    agentes = armar_agentes()
    if args.estimar:
        textos = [prompt(a) for a in agentes.to_dict("records")]
        tin = sum(len(t) for t in textos) / 3 + 150 * len(textos)
        costo = tin * PRECIO_IN + TOKENS_OUT_SUPUESTOS * len(textos) * PRECIO_OUT
        print(textos[-60], f"\n\n{len(textos)} agentes; costo estimado US$ {costo:.2f} "
              f"(supone {TOKENS_OUT_SUPUESTOS} tokens de salida por agente)")
        return
    if not args.evaluar:
        correr(agentes, args.tope_usd)
    evaluar(agentes)


if __name__ == "__main__":
    main()
