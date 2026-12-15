"""Extrae los polígonos de circuitos electorales del departamento Río Cuarto
(Córdoba, coddepto 013) del repo tartagalensis/circuitos_electorales_AR (CC BY 4.0).

    git clone --depth 1 https://github.com/tartagalensis/circuitos_electorales_ar /tmp/circ
    python scripts/preparar_circuitos.py /tmp/circ/2021/Cordoba.geojson data/circuitos_rio_cuarto_2021.geojson
"""
import json
import sys


def main(entrada: str, salida: str, ambito: str = "rio_cuarto"):
    g = json.load(open(entrada))
    feats = [f for f in g["features"] if ambito == "cordoba" or f["properties"]["coddepto"] == "013"]
    for f in feats:  # mismo formato de id que data/dine_rio_cuarto_*.csv ("188", "160A")
        f["properties"]["circuito_id"] = f["properties"]["circuito"].lstrip("0")
    json.dump({"type": "FeatureCollection", "features": feats,
               "fuente": "tartagalensis/circuitos_electorales_AR, CC BY 4.0"}, open(salida, "w"))
    print(f"{len({f['properties']['circuito'] for f in feats})} circuitos -> {salida}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
