"""Capa LAPOP: actitudes de encuestados reales del Barómetro de las Américas, Argentina 2023.

El microdato NO va al repo: la licencia de LAPOP prohíbe redistribuirlo. Cada usuario lo baja
por su cuenta (ver data/FUENTES.md) y lo deja en
    data/raw/lapop/ARG_2023_LAPOP_AmericasBarometer_v1.0_w.dta

Este módulo lee el .dta, arma un "donante" por encuestado de la región Pampeana con las
variables que usamos y, para cada agente, sortea un donante compatible (misma franja de edad,
mismo nivel educativo y postura frente al gobierno de 2023 coherente con su voto 2023).
Campo: 31/05 al 21/07/2023, antes de las PASO: no hay filtración del resultado 2025.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DTA = RAIZ / "data/raw/lapop/ARG_2023_LAPOP_AmericasBarometer_v1.0_w.dta"

VARS = ["idnum", "estratopri", "prov", "q2", "edre", "ocup4a", "wt", "vb20", "vb3n",
        "l1n", "m1", "soct2", "idio2", "b21", "b21a", "b13", "cct1b", "ros4"]


def cargar(ruta: Path = DTA) -> pd.DataFrame:
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta}. Bajalo de LAPOP (ver data/FUENTES.md); no está en el repo por licencia.")
    df = pd.read_stata(ruta, convert_categoricals=False, columns=VARS)
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num] > 1e9)  # códigos "No sabe"/"No responde" -> NaN
    return df[df["estratopri"] == 1788].copy()  # región Pampeana (incluye Córdoba)


def donantes(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({"id": df["idnum"].astype(str), "peso": df["wt"].fillna(1.0)})
    d["edad"] = pd.cut(df["q2"], [0, 29, 49, 200], labels=["16-29", "30-49", "50+"]).astype(str)
    d["educ"] = np.where(df["edre"] >= 5, "superior", "hasta_secundario")  # 5-6 = terciaria/universitaria
    d["jubilado"] = df["ocup4a"] == 6
    # Postura frente al gobierno de 2023 (vb20: 1 no votaría, 2 oficialismo, 3 oposición, 4 blanco/nulo).
    post = pd.Series("indefinido", index=df.index)
    post[df["vb20"] == 2] = "oficialista"
    post[df["vb20"] == 3] = "opositor"
    post[df["vb20"].isin([1, 4])] = "blanco"
    post[(post == "indefinido") & (df["vb3n"] == 1701)] = "oficialista"  # votó a Fernández en 2019
    post[(post == "indefinido") & (df["vb3n"] == 1702)] = "opositor"     # votó a Macri en 2019
    d["postura"] = post
    for c in ["l1n", "m1", "soct2", "idio2", "b21", "b21a", "b13", "cct1b", "ros4"]:
        d[c] = df[c]
    return d.reset_index(drop=True)


POSTURA = {"UxP": ["oficialista"], "LLA": ["opositor"], "JxC": ["opositor"], "HNP": ["opositor", "indefinido"],
           "Otros": ["blanco", "indefinido"]}


def asignar(agentes: pd.DataFrame, d: pd.DataFrame, semilla: int = 7) -> pd.DataFrame:
    """Agrega columna 'lapop' (id del donante) a cada agente. Relaja criterios si el grupo es chico."""
    rng = np.random.default_rng(semilla)
    ids = []
    for a in agentes.to_dict("records"):
        post = POSTURA.get(a.get("voto_previo"), ["oficialista", "opositor", "blanco", "indefinido"])
        criterios = [
            (d.postura.isin(post)) & (d.edad == a["edad"]) & (d.educ == a["educ"]),
            (d.postura.isin(post)) & (d.edad == a["edad"]),
            d.postura.isin(post),
        ]
        for m in criterios:
            if m.sum() >= 5:
                break
        pool = d[m]
        ids.append(rng.choice(pool["id"].to_numpy(), p=(pool["peso"] / pool["peso"].sum()).to_numpy()))
    return agentes.assign(lapop=ids)


def _n(v):
    return None if pd.isna(v) else v


def actitudes(r: dict) -> str:
    """Texto en segunda persona, explícitamente fechado a mediados de 2023."""
    partes = []
    if _n(r["l1n"]) is not None:
        partes.append(f"en una escala de 1 (izquierda) a 10 (derecha) te ubicabas en {int(r['l1n'])}")
    m1 = {1: "muy bueno", 2: "bueno", 3: "regular", 4: "malo", 5: "muy malo"}.get(_n(r["m1"]))
    if m1:
        partes.append(f"calificabas como {m1} al gobierno nacional de ese momento")
    eco = {1: "mejor", 2: "igual", 3: "peor"}
    if _n(r["soct2"]) in eco:
        partes.append(f"veías la economía del país {eco[r['soct2']]} que un año antes")
    if _n(r["idio2"]) in eco:
        partes.append(f"tu economía personal {eco[r['idio2']]}")
    conf = lambda v: None if _n(v) is None else ("mucha" if v >= 6 else "algo" if v >= 4 else "poca")  # noqa: E731
    if conf(r["b21"]):
        partes.append(f"tenías {conf(r['b21'])} confianza en los partidos políticos")
    if conf(r["ros4"]):
        partes.append({"mucha": "estabas muy de acuerdo", "algo": "estabas algo de acuerdo",
                       "poca": "estabas en desacuerdo"}[conf(r["ros4"])]
                      + " con que el Estado reduzca la desigualdad de ingresos")
    if _n(r["cct1b"]) == 1:
        partes.append("recibías algún plan o transferencia del Estado")
    if not partes:
        return ""
    return " A mediados de 2023 " + ", ".join(partes[:-1]) + (" y " if len(partes) > 1 else "") + partes[-1] + "."


if __name__ == "__main__":
    d = donantes(cargar())
    print(len(d), "donantes Pampeana")
    print(d.groupby(["postura"]).size())
    print(actitudes(d.iloc[0].to_dict()))
