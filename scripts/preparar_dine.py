"""Filtra los CSV oficiales de la DINE a un cargo (presidente por defecto; 2025: diputados) en el departamento Río Cuarto
(Córdoba, distrito 4, sección 13) y agrega votos por circuito y agrupación.

    python scripts/preparar_dine.py data/raw/2023_generales_1.zip data/dine_rio_cuarto_2023.csv
    python scripts/preparar_dine.py data/raw/elecciones_legislativas_2025.zip data/dine_rio_cuarto_2025_diputados.csv diputados
"""
import csv
import io
import sys
import zipfile
from collections import defaultdict

DISTRITO, SECCION = "4", "13"
CARGOS = {"presidente": "1", "senador": "2", "diputados": "3"}


def main(zip_path: str, salida: str, cargo: str = "presidente", ambito: str = "rio_cuarto"):
    cargo_id = CARGOS[cargo]
    z = zipfile.ZipFile(zip_path)
    nombre = next(n for n in z.namelist() if "resultado" in n.lower() and n.endswith(".csv") and "MACOSX" not in n)
    votos = defaultdict(int)
    electores = {}
    seccion = {}
    with z.open(nombre) as f:
        lector = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
        for r in lector:
            if r["distrito_id"].lstrip("0") != DISTRITO or (ambito == "rio_cuarto" and r["seccion_id"].lstrip("0") != SECCION) or r["cargo_id"] != cargo_id:
                continue
            circ = r["circuito_id"].strip().lstrip("0") or "0"
            seccion[circ] = r["seccion_nombre"]
            etiqueta = r["agrupacion_nombre"] if r["votos_tipo"] == "POSITIVO" else r["votos_tipo"]
            votos[(circ, etiqueta)] += int(r["votos_cantidad"] or 0)
            electores[(circ, r["mesa_id"])] = int(r["mesa_electores"] or 0)
    por_circ = defaultdict(int)
    for (c, _), e in electores.items():
        por_circ[c] += e
    with open(salida, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["circuito", "seccion", "electores", "agrupacion_o_tipo", "votos"])
        for (c, a), v in sorted(votos.items()):
            w.writerow([c, seccion[c], por_circ[c], a, v])
    print(f"{len(por_circ)} circuitos, {sum(por_circ.values())} electores -> {salida}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
