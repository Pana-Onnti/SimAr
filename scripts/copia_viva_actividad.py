"""Copia viva de Río Cuarto, capa de actividad: varas simples y predicción sellada trimestral.

El blanco es la variación interanual del Indicador de Actividad Económica (UNRC y Municipalidad)
tal como sale publicada la primera vez, porque el informe revisa los trimestres anteriores. El PIB está en su versión de diciembre de 2026,
no en la que se conocía en cada momento: la prueba de `repetir_mas_pib` lo favorece un poco.

  python scripts/copia_viva_actividad.py varas
  python scripts/copia_viva_actividad.py predecir --salida SELLO.json
  python scripts/copia_viva_actividad.py varas-mensual
  python scripts/copia_viva_actividad.py predecir-mensual --salida SELLO.json

La serie mensual sale de `extraer_actividad_unrc.py`. Cada informe trae tres meses juntos, así que se
predicen los tres desde el último mes publicado. La prueba usa la serie ya revisada, no la de cada momento.
"""
import argparse
import datetime as dt
import json
import os

import pandas as pd

CARPETA = os.path.join(os.path.dirname(__file__), "..", "data", "copia_viva")
DATOS = os.path.join(CARPETA, "actividad_trimestral.csv")
MENSUAL = os.path.join(CARPETA, "actividad_mensual.csv")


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


def guardar(sello, salida):
    if os.path.exists(salida):
        raise SystemExit(f"{salida} ya existe: un sello no se pisa")
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(sello, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(sello, ensure_ascii=False, indent=2))


def cargar_mensual():
    d = pd.read_csv(MENSUAL, index_col="mes")
    d.index = pd.PeriodIndex(d.index, freq="M")
    return d[["total", "comercio", "industria", "servicios"]]


def pronosticos_mensuales(serie, origen):
    """Los tres meses que siguen a `origen`, usando solo datos hasta `origen`."""
    previos = pd.period_range(origen - 2, origen, freq="M")
    ritmo = (serie[previos].to_numpy() / serie[previos - 12].to_numpy()).mean()
    filas = {}
    for mes in pd.period_range(origen + 1, origen + 3, freq="M"):
        hace_un_anio = serie[mes - 12]
        filas[mes] = {
            "ultimo_mes": serie[origen],
            "hace_un_anio": hace_un_anio,
            "hace_un_anio_por_ritmo": hace_un_anio * ritmo,
        }
    return pd.DataFrame(filas).T


def varas_mensual():
    d = cargar_mensual()
    # Primer origen con ritmo interanual calculable; después, uno por informe trimestral.
    origenes = [d.index[0] + 14 + k for k in range(0, len(d) - 17, 3)]
    filas = {}
    for nombre, serie in d.items():
        errores = [
            100 * pronosticos_mensuales(serie, o).rsub(serie[o + 1 : o + 3], axis=0).abs().div(serie[o + 1 : o + 3], axis=0)
            for o in origenes
        ]
        filas[nombre] = pd.concat(errores).mean()
    print(f"Error medio en %, {len(origenes)} informes x 3 meses, de {origenes[0] + 1} a {origenes[-1] + 3}")
    print(pd.DataFrame(filas).T.round(2).to_string())


def predecir_mensual(salida):
    d = cargar_mensual()
    origen = d.index[-1]
    sello = {
        "capa": "actividad mensual",
        "sellado_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "datos_hasta": str(origen),
        "medida": "índice abril 2022 = 100, serie original, primera publicación; "
        "si cambia la base, comparar la variación contra el mismo mes del año anterior",
        "oficial": "hace_un_anio_por_ritmo",
        "pronosticos": {
            nombre: {str(mes): fila for mes, fila in pronosticos_mensuales(serie, origen).round(1).to_dict("index").items()}
            for nombre, serie in d.items()
        },
    }
    guardar(sello, salida)


def predecir(salida):
    d = cargar()
    objetivo = d.index[d.interanual_primera.isna()][0]
    sello = {
        "capa": "actividad",
        "sellado_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "objetivo": objetivo,
        "medida": "variación % interanual del indicador, primera publicación",
        "oficial": "repetir",
        "pronosticos": d.loc[objetivo, MODELOS].astype(float).round(2).to_dict(),
    }
    guardar(sello, salida)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="accion", required=True)
    for accion in ("varas", "varas-mensual"):
        sub.add_parser(accion)
    for accion in ("predecir", "predecir-mensual"):
        sub.add_parser(accion).add_argument("--salida", required=True)
    a = ap.parse_args()
    if a.accion == "varas":
        varas()
    elif a.accion == "varas-mensual":
        varas_mensual()
    elif a.accion == "predecir":
        predecir(a.salida)
    else:
        predecir_mensual(a.salida)
