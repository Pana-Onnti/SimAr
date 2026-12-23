"""Copia viva de Río Cuarto, capa de actividad: varas simples y predicción sellada trimestral.

El blanco es la variación interanual del Indicador de Actividad Económica (UNRC y Municipalidad)
tal como sale publicada la primera vez, porque el informe revisa los trimestres anteriores. El PIB está en su versión de diciembre de 2026,
no en la que se conocía en cada momento: la prueba de `repetir_mas_pib` lo favorece un poco.

  python scripts/copia_viva_actividad.py varas
  python scripts/copia_viva_actividad.py predecir --salida SELLO.json
"""
import argparse
import datetime as dt
import json
import os

import pandas as pd

DATOS = os.path.join(os.path.dirname(__file__), "..", "data", "copia_viva", "actividad_trimestral.csv")


def cargar():
    d = pd.read_csv(DATOS, index_col="trimestre")
    d["sin_cambio"] = 0.0
    d["repetir"] = d.interanual_primera.shift()
    # Último dato local más lo que se movió el PIB, que se publica antes que el índice local.
    d["repetir_mas_pib"] = d.repetir + d.pib_interanual.diff()
    return d


MODELOS = ["sin_cambio", "repetir", "repetir_mas_pib"]


def varas():
    d = cargar()
    error = d[MODELOS].sub(d.interanual_primera, axis=0).abs()
    print(d[["interanual_primera", *MODELOS]].round(1).to_string())
    comun = error.dropna(subset=["repetir"])[["sin_cambio", "repetir"]].dropna()
    print(f"\nError medio, {len(comun)} trimestres:\n{comun.mean().round(2).to_string()}")
    corto = error.dropna()
    print(f"\nError medio, {len(corto)} trimestres con PIB:\n{corto.mean().round(2).to_string()}")
    revision = (d.interanual_ultima - d.interanual_primera).loc[:"2025T4"]
    print(f"\nRevisión media del dato publicado: {revision.abs().mean():.2f} puntos (máxima {revision.abs().max():.1f})")


def predecir(salida):
    d = cargar()
    objetivo = d.index[d.interanual_primera.isna()][0]
    if os.path.exists(salida):
        raise SystemExit(f"{salida} ya existe: un sello no se pisa")
    sello = {
        "capa": "actividad",
        "sellado_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "objetivo": objetivo,
        "medida": "variación % interanual del indicador, primera publicación",
        "oficial": "repetir",
        "pronosticos": d.loc[objetivo, MODELOS].astype(float).round(2).to_dict(),
    }
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(sello, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(sello, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="accion", required=True)
    sub.add_parser("varas")
    sub.add_parser("predecir").add_argument("--salida", required=True)
    a = ap.parse_args()
    varas() if a.accion == "varas" else predecir(a.salida)
