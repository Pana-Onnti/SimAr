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
        "l1n", "m1", "soct2", "idio2", "b21", "b21a", "b13", "cct1b", "ros4",
        "vb10", "vb11", "q3cn", "q5b", "w14a", "d6", "gi0n", "smedia3n"]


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
    # Simpatía partidaria declarada (vb11): permite separar opositores libertarios de los de JxC.
    d["partido"] = df["vb11"].map(lambda v: "LLA" if v == 1712 else "JxC" if 1707 <= v <= 1710 else
                                  "peronismo" if 1701 <= v <= 1706 else "izquierda" if v == 1713 else None).to_numpy()
    for c in ["l1n", "m1", "soct2", "idio2", "b21", "b21a", "b13", "cct1b", "ros4",
              "vb11", "q3cn", "q5b", "w14a", "d6", "gi0n", "smedia3n"]:
        d[c] = df[c]
    return d.reset_index(drop=True)


POSTURA = {"UxP": ["oficialista"], "LLA": ["opositor"], "JxC": ["opositor"], "HNP": ["opositor", "indefinido"],
           "Otros": ["blanco", "indefinido"]}


PARTIDO = {"LLA": "LLA", "JxC": "JxC", "UxP": "peronismo", "Otros": "izquierda"}


def asignar(agentes: pd.DataFrame, d: pd.DataFrame, semilla: int = 7, por_partido: bool = False) -> pd.DataFrame:
    """Agrega columna 'lapop' (id del donante) a cada agente. Relaja criterios si el grupo es chico.
    Con por_partido, primero busca donantes que simpatizan con el espacio que el agente votó en 2023."""
    rng = np.random.default_rng(semilla)
    ids = []
    for a in agentes.to_dict("records"):
        post = POSTURA.get(a.get("voto_previo"), ["oficialista", "opositor", "blanco", "indefinido"])
        pref = d.partido == PARTIDO.get(a.get("voto_previo"), "-")
        criterios = ([pref & (d.edad == a["edad"]) & (d.educ == a["educ"]), pref & (d.edad == a["edad"]), pref]
                     if por_partido else []) + [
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


SIMPATIA = {1701: "el peronismo kirchnerista", 1702: "el peronismo", 1703: "el peronismo", 1704: "el peronismo",
            1705: "el kirchnerismo", 1706: "el peronismo no kirchnerista", 1707: "la coalición de centroderecha",
            1708: "el radicalismo", 1709: "la centroderecha", 1710: "la centroderecha",
            1712: "el partido del economista outsider anti-casta", 1713: "la izquierda"}
RELIGION = {1: "católico/a", 2: "protestante", 4: "creyente sin religión", 5: "evangélico/a", 11: "agnóstico/a o ateo/a"}
FRECUENCIA = {1: "todos los días", 2: "algunas veces por semana", 3: "algunas veces al mes", 4: "casi nunca", 5: "nunca"}


def valores(r: dict) -> str:
    """Identidad, valores y polarización (sin percepciones económicas de 2023, que empeoraron la capa anterior)."""
    f = []
    if _n(r["vb11"]) in SIMPATIA:
        f.append(f"Te sentís cercano/a a {SIMPATIA[r['vb11']]}.".replace(" a el ", " al "))
    else:
        f.append("No te sentís cercano/a a ningún partido.")
    if _n(r["b21a"]) is not None:
        f.append({1: "Al presidente peronista que gobernaba en 2023 no le tenías ninguna confianza.",
                  2: "Al presidente peronista que gobernaba en 2023 le tenías muy poca confianza."}.get(
            int(r["b21a"]), "Al presidente peronista que gobernaba en 2023 le tenías bastante confianza."
            if r["b21a"] >= 5 else "Al presidente peronista que gobernaba en 2023 le tenías una confianza intermedia."))
    if _n(r["l1n"]) is not None:
        f.append(f"En una escala de 1 (izquierda) a 10 (derecha) te ubicás en {int(r['l1n'])}.")
    rel = RELIGION.get(_n(r["q3cn"]))
    imp = {1: "muy importante", 2: "algo importante", 3: "poco importante", 4: "nada importante"}.get(_n(r["q5b"]))
    if rel and imp:
        f.append(f"Sos {rel} y la religión es {imp} en tu vida.")
    if _n(r["w14a"]) in (1, 2):
        f.append("Creés que el aborto se justifica en algunos casos." if r["w14a"] == 1
                 else "Creés que el aborto no se justifica.")
    if _n(r["d6"]) is not None:
        f.append("Aprobás el matrimonio igualitario." if r["d6"] >= 7 else
                 "Desaprobás el matrimonio igualitario." if r["d6"] <= 4 else "El matrimonio igualitario no te convence del todo.")
    if _n(r["gi0n"]) in FRECUENCIA:
        f.append(f"Seguís las noticias {FRECUENCIA[r['gi0n']]}")
        f[-1] += (f" y te informás de política en redes sociales {FRECUENCIA[r['smedia3n']]}."
                  if _n(r["smedia3n"]) in FRECUENCIA else ".")
    return " " + " ".join(f)


if __name__ == "__main__":
    d = donantes(cargar())
    print(len(d), "donantes Pampeana")
    print(d.groupby(["postura"]).size())
    print(actitudes(d.iloc[0].to_dict()))
