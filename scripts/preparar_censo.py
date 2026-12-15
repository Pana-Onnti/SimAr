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


def main(censo, radios, ambito="rio_cuarto"):
    """ambito: 'rio_cuarto' (departamento) o 'cordoba' (toda la provincia, salidas en data/cordoba/)."""
    d = pq.read_table(censo, filters=[("prov_code", "=", PROV)]).to_pandas()
    filtro_r = [("PROV", "=", "14")]
    if ambito == "rio_cuarto":
        d = d[d.valor_departamento.astype(str) == DEPTO]
        filtro_r.append(("DEPTO", "=", DEPTO))
    r = pq.read_table(radios, filters=filtro_r).to_pandas()
    print(f"Población en radios: {r.POB_TOT_P.sum():,}")
    if ambito == "rio_cuarto":
        assert r.POB_TOT_P.sum() == 277_979, r.POB_TOT_P.sum()
    sal = RAIZ / "data" if ambito == "rio_cuarto" else RAIZ / "data" / "cordoba"
    suf = "_rio_cuarto" if ambito == "rio_cuarto" else ""
    sal.mkdir(exist_ok=True)

    # Radio -> circuito por máxima superposición de área.
    g = json.load(open(RAIZ / "data/circuitos_rio_cuarto_2021.geojson" if ambito == "rio_cuarto"
                       else RAIZ / "data/cordoba/circuitos_2021.geojson"))
    circ = {}
    for f in g["features"]:
        cid = f["properties"]["circuito_id"]
        geom = shape(f["geometry"]).buffer(0)
        circ[cid] = circ[cid].union(geom) if cid in circ else geom
    ids, geoms = list(circ), list(circ.values())
    arbol = shapely.STRtree(geoms)
    asign = {}
    for cod, wkb in zip(r.COD_2022, r.geometry):
        rg = shapely.from_wkb(wkb).buffer(0)
        cand = arbol.query(rg)
        areas = {ids[i]: rg.intersection(geoms[i]).area for i in cand}
        mejor = max(areas, key=areas.get) if areas else None
        asign[cod] = mejor if mejor is not None and areas[mejor] > 0 else None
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
    out.round(4).to_csv(sal / f"censo_circuitos{suf}.csv")

    # Rama de actividad (ocupados con rama codificada), agrupada, por circuito.
    grupos = {"agro": ["1", "2"], "industria": ["3", "4", "5"], "construccion": ["6"],
              "comercio": ["7", "9"], "transporte": ["8"], "estado": ["15"],
              "educacion_salud": ["16", "17"], "servicios": ["10", "11", "12", "13", "14", "18", "19", "21"],
              "domestico": ["20"]}
    x = d[d.codigo_variable == "PERSONA_LETRA"].copy()
    x["circuito"] = x.id_geo.astype(str).map(mapa)
    x["grupo"] = x.valor_categoria.astype(str).map({c: g for g, cs in grupos.items() for c in cs})
    ramas = x.dropna(subset=["grupo"]).pivot_table(index="circuito", columns="grupo", values="conteo",
                                                   aggfunc="sum", fill_value=0)
    ramas = ramas.div(ramas.sum(axis=1), axis=0)[list(grupos)]
    ramas.round(4).to_csv(sal / f"censo_ramas{suf}.csv")
    pd.Series(mapa, name="circuito").rename_axis("radio").to_csv(sal / f"radio_circuito{suf}.csv")
    print(f"{len(out)} circuitos -> {sal}")
    print(out.sort_values("poblacion", ascending=False).head(8).round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
