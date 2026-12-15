"""Indicadores del Censo 2022 por circuito electoral del departamento Río Cuarto.

Fuente: parquets por radio de source.coop/nlebovits/censo-argentino (procesados
desde la base REDATAM del INDEC). Cada radio se asigna al circuito con el que
comparte más área. Validación: la población total tiene que dar 277.979.

    python scripts/preparar_censo.py RUTA_census-data.parquet RUTA_radios.parquet
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import shapely
from shapely.geometry import shape

RAIZ = Path(__file__).resolve().parents[1]
PROV, DEPTO = 14, "098"  # Córdoba, Río Cuarto (códigos INDEC)


def proporcion(d, var, num, den=None):
    x = d[d.codigo_variable == var].pivot_table(index="id_geo", columns="valor_categoria",
                                                values="conteo", aggfunc="sum", fill_value=0)
    x.columns = x.columns.astype(str)
    den = den or list(x.columns)
    return x[[c for c in num if c in x]].sum(axis=1), x[[c for c in den if c in x]].sum(axis=1)


def main(censo, radios):
    d = pq.read_table(censo, filters=[("prov_code", "=", PROV)]).to_pandas()
    d = d[d.valor_departamento.astype(str) == DEPTO]
    r = pq.read_table(radios, filters=[("PROV", "=", "14"), ("DEPTO", "=", DEPTO)]).to_pandas()
    assert r.POB_TOT_P.sum() == 277_979, r.POB_TOT_P.sum()

    # Radio -> circuito por máxima superposición de área.
    g = json.load(open(RAIZ / "data/circuitos_rio_cuarto_2021.geojson"))
    circ = {}
    for f in g["features"]:
        cid = f["properties"]["circuito_id"]
        geom = shape(f["geometry"]).buffer(0)
        circ[cid] = circ[cid].union(geom) if cid in circ else geom
    asign = {}
    for cod, wkb in zip(r.COD_2022, r.geometry):
        rg = shapely.from_wkb(wkb).buffer(0)
        areas = {c: rg.intersection(p).area for c, p in circ.items()}
        mejor = max(areas, key=areas.get)
        asign[cod] = mejor if areas[mejor] > 0 else None
    r["circuito"] = r.COD_2022.map(asign)
    sin = r[r.circuito.isna()]
    print(f"Radios sin circuito: {len(sin)} ({sin.POB_TOT_P.sum()} personas)")

    ind = {}
    q = [str(i) for i in range(1, 23)]
    for nombre, num in {"p_16-29": ["4", "5", "6"], "p_30-49": ["7", "8", "9", "10"],
                        "p_50+": [str(i) for i in range(11, 23)]}.items():
        ind[nombre] = proporcion(d, "PERSONA_EDADQUI", num, [str(i) for i in range(4, 23)])
    ind["p_superior"] = proporcion(d, "PERSONA_MNI", ["6", "7", "8", "9", "10", "11"],
                                   [str(i) for i in range(1, 12)])
    ind["nbi"] = proporcion(d, "HOGAR_NBI_TOT", ["1"], ["1", "2"])
    ind["informalidad"] = proporcion(d, "PERSONA_DESCAPOR", ["3"], ["1", "2", "3"])
    ind["sin_cobertura"] = proporcion(d, "PERSONA_P19", ["3"], ["1", "2", "3"])
    ind["desocupacion"] = proporcion(d, "PERSONA_CONDACT", ["2"], ["1", "2"])
    ind["jubilados"] = proporcion(d, "PERSONA_P20", ["1"], ["1", "2"])
    ind["rural"] = proporcion(d, "VIVIENDA_URP", ["2", "3"], ["1", "2", "3"])

    mapa = dict(zip(r.COD_2022.astype(str), r.circuito))
    filas = {}
    for k, (num, den) in ind.items():
        df = pd.DataFrame({"num": num, "den": den})
        df["circuito"] = df.index.astype(str).map(mapa)
        a = df.groupby("circuito")[["num", "den"]].sum()
        filas[k] = a.num / a.den
    out = pd.DataFrame(filas)
    out.insert(0, "poblacion", r.groupby("circuito").POB_TOT_P.sum())
    out.index.name = "circuito"
    out.round(4).to_csv(RAIZ / "data/censo_circuitos_rio_cuarto.csv")
    print(f"{len(out)} circuitos -> data/censo_circuitos_rio_cuarto.csv")
    print(out.sort_values("poblacion", ascending=False).head(8).round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
