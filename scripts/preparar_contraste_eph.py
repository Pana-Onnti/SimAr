"""Arma la tabla para contrastar agentes con la EPH del INDEC: qué hizo el hogar para llegar a fin de mes
(preguntas V13 a V17 del cuestionario de hogar), por sexo y edad del jefe o la jefa y por aglomerado.

Los zips salen de https://www.indec.gob.ar/Institucional/Indec/BasesDeDatos (EPH_usu_{t}_Trim_{año}_txt.zip).

    python scripts/preparar_contraste_eph.py data/raw/EPH_usu_2_Trim_2026_txt.zip data/contraste/eph_hogares_2026t2.csv

El margen es el del 95% con el n efectivo de Kish: no incluye el efecto de conglomerado, así que es un piso.
"""
import sys
import zipfile

import numpy as np
import pandas as pd

PREGUNTAS = {
    "V13": "gastó ahorros",
    "V14": "pidió préstamo a familiares o amigos",
    "V15": "pidió préstamo a banco o financiera",
    "V16": "compró en cuotas o al fiado",
    "V17": "vendió pertenencias",
}
SEXO = {1: "varón", 2: "mujer"}
CORTES, EDADES = [17, 29, 44, 64, 130], ["18-29", "30-44", "45-64", "65+"]
CLAVE = ["CODUSU", "NRO_HOGAR"]


def leer(z: zipfile.ZipFile, parte: str, columnas: list[str]) -> pd.DataFrame:
    nombre = next(n for n in z.namelist() if parte in n.lower() and n.endswith(".txt") and "MACOSX" not in n)
    with z.open(nombre) as f:
        return pd.read_csv(f, sep=";", decimal=",", usecols=columnas, low_memory=False)


def fila(g: pd.DataFrame, pregunta: str) -> dict:
    g = g[g[pregunta].isin([1, 2])]
    w = g.PONDERA.to_numpy(float)
    p = np.average(g[pregunta] == 1, weights=w)
    n_ef = w.sum() ** 2 / (w**2).sum()
    return {
        "hogares": len(g),
        "n_efectivo": round(n_ef),
        "pct_si": round(100 * p, 1),
        "margen_pp": round(196 * np.sqrt(p * (1 - p) / n_ef), 1),
    }


def main(zip_path: str, salida: str):
    z = zipfile.ZipFile(zip_path)
    h = leer(z, "hogar", CLAVE + ["REALIZADA", "AGLOMERADO", "PONDERA", *PREGUNTAS])
    p = leer(z, "individual", CLAVE + ["CH03", "CH04", "CH06"])
    h = h[h.REALIZADA == 1].merge(p[p.CH03 == 1], on=CLAVE, how="left", validate="1:1")
    h["sexo"] = h.CH04.map(SEXO)
    h["edad"] = pd.cut(h.CH06, CORTES, labels=EDADES).astype(str)
    grupos = {
        ("31 aglomerados", "todos", "todas"): h,
        ("Gran Córdoba", "todos", "todas"): h[h.AGLOMERADO == 13],
        ("Río Cuarto", "todos", "todas"): h[h.AGLOMERADO == 36],
    }
    for s in SEXO.values():
        for e in EDADES:
            grupos[("31 aglomerados", s, e)] = h[(h.sexo == s) & (h.edad == e)]
    filas = [
        {"ambito": a, "sexo_jefe": s, "edad_jefe": e, "pregunta": v, "texto": texto, **fila(g, v)}
        for (a, s, e), g in grupos.items()
        for v, texto in PREGUNTAS.items()
    ]
    pd.DataFrame(filas).to_csv(salida, index=False)
    print(f"{len(filas)} filas en {salida}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
