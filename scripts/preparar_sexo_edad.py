"""Sexo y edad quinquenal del Censo 2022 por circuito (Córdoba), para dar sexo y edad concreta a los agentes.
Fuente: census-data.parquet de source.coop/nlebovits/censo-argentino (2022, procesado de REDATAM INDEC), variables
PERSONA_P02 (sexo registrado al nacer) y PERSONA_EDADQUI. Radio -> circuito con data/cordoba/radio_circuito.csv.

    python scripts/preparar_sexo_edad.py RUTA/census-data.parquet
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

RAIZ = Path(__file__).resolve().parents[1]


def main(censo):
    rc = pd.read_csv(RAIZ / "data/cordoba/radio_circuito.csv", dtype=str).set_index("radio")["circuito"]
    d = pq.read_table(censo, filters=[("prov_code", "=", 14),
                                      ("codigo_variable", "in", ["PERSONA_P02", "PERSONA_EDADQUI"])]).to_pandas()
    d["circuito"] = d["id_geo"].astype(str).map(rc)
    sexo = d[d.codigo_variable == "PERSONA_P02"].pivot_table(index="circuito", columns="valor_categoria",
                                                            values="conteo", aggfunc="sum", fill_value=0)
    print(f"Población por sexo en Córdoba: {int(sexo.values.sum()):,} (mujeres {sexo['1'].sum() / sexo.values.sum():.3f})")
    out = pd.DataFrame({"p_mujer": sexo["1"] / sexo.sum(axis=1)})
    eq = d[d.codigo_variable == "PERSONA_EDADQUI"].pivot_table(index="circuito", columns="etiqueta_categoria",
                                                              values="conteo", aggfunc="sum", fill_value=0)
    out = out.join(eq.add_prefix("n_"))
    out.index.name = "circuito"
    out.to_csv(RAIZ / "data/cordoba/censo_sexo_edad.csv")
    print(f"{len(out)} circuitos -> data/cordoba/censo_sexo_edad.csv; columnas de edad: {list(eq.columns)}")


if __name__ == "__main__":
    main(sys.argv[1])
