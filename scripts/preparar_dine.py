"""Filtra los CSV oficiales de la DINE a presidente en el departamento Río Cuarto
(Córdoba, distrito 4, sección 13) y agrega votos por circuito y agrupación.

    python scripts/preparar_dine.py data/raw/2023_generales_1.zip data/dine_rio_cuarto_2023.csv
"""
import csv
import io
import sys
import zipfile
from collections import defaultdict

DISTRITO, SECCION, CARGO_PRESIDENTE = "4", "13", "1"


def main(zip_path: str, salida: str):
    z = zipfile.ZipFile(zip_path)
    nombre = next(n for n in z.namelist() if "Resultado" in n and n.endswith(".csv"))
    votos = defaultdict(int)
    electores = {}
    with z.open(nombre) as f:
        lector = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
        for r in lector:
            if r["distrito_id"] != DISTRITO or r["seccion_id"] != SECCION or r["cargo_id"] != CARGO_PRESIDENTE:
                continue
            circ = r["circuito_id"].strip().lstrip("0") or "0"
            etiqueta = r["agrupacion_nombre"] if r["votos_tipo"] == "POSITIVO" else r["votos_tipo"]
            votos[(circ, etiqueta)] += int(r["votos_cantidad"] or 0)
            electores[(circ, r["mesa_id"])] = int(r["mesa_electores"] or 0)
    por_circ = defaultdict(int)
    for (c, _), e in electores.items():
        por_circ[c] += e
    with open(salida, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["circuito", "electores", "agrupacion_o_tipo", "votos"])
        for (c, a), v in sorted(votos.items()):
            w.writerow([c, por_circ[c], a, v])
    print(f"{len(por_circ)} circuitos, {sum(por_circ.values())} electores -> {salida}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
