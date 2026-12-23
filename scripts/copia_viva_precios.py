"""Copia viva de Río Cuarto, capa de precios: varas simples, predicción sellada y corrección.

Usa los extractos diarios de SEPA (rc_AAAA-MM-DD.csv.gz). Las sucursales de una misma cadena
publican casi siempre el mismo precio, así que la unidad es cadena x producto.

  python scripts/copia_viva_precios.py varas    CARPETA_SEPA
  python scripts/copia_viva_precios.py predecir CARPETA_SEPA --hasta 2026-12-22 --salida SELLO.json
  python scripts/copia_viva_precios.py corregir CARPETA_SEPA SELLO.json

`predecir` solo mira datos hasta la fecha de corte y no pisa un sello ya escrito.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re

import numpy as np
import pandas as pd

CADENAS = {"9": "Vea", "10": "Market", "11": "HiperChangomas", "24": "Farmacity"}
SIN_MARCA = {"", "SIN MARCA", "GENERICO", "NO APLICA MARCA", "S/M"}
# IPC región Pampeana, noviembre 2026, nivel general (INDEC): 1,4% mensual llevado a 7 días.
IPC_SEMANAL = 100 * (1.014 ** (7 / 30) - 1)


def cargar(carpeta, hasta=None):
    """Devuelve (precios cadena x producto por fecha, marca de cada producto)."""
    partes = []
    for ruta in sorted(glob.glob(os.path.join(carpeta, "rc_*.csv.gz"))):
        fecha = re.search(r"\d{4}-\d\d-\d\d", os.path.basename(ruta)).group()
        if hasta and fecha > hasta:
            continue
        d = pd.read_csv(
            ruta, dtype=str, usecols=["id_comercio", "id_producto", "productos_marca", "productos_precio_lista"]
        )
        d["fecha"] = fecha
        partes.append(d)
    if not partes:
        raise SystemExit("No hay extractos para ese período")
    d = pd.concat(partes, ignore_index=True)
    d["cadena"] = d.id_comercio.map(CADENAS).fillna(d.id_comercio)
    d["precio"] = pd.to_numeric(d.productos_precio_lista, errors="coerce")
    d = d[d.precio > 0]
    claves = ["cadena", "id_producto"]
    precios = d.groupby(claves + ["fecha"]).precio.median().unstack("fecha")
    marca = d.drop_duplicates(claves, keep="last").set_index(claves).productos_marca
    marca = marca.fillna("").str.upper().str.strip().reindex(precios.index)
    return precios, marca.mask(marca.isin(SIN_MARCA))


def resumen(precios, a, b):
    """Variación media (%) y porcentaje de productos que cambiaron, por cadena y ciudad."""
    par = precios[[a, b]].dropna()
    delta = np.log(par[b] / par[a])
    t = pd.DataFrame(
        {
            "variacion": 100 * np.expm1(delta.groupby("cadena").mean()),
            "cambian": 100 * (delta != 0).groupby("cadena").mean(),
            "productos": delta.groupby("cadena").size(),
        }
    )
    # Cada cadena pesa igual: no hay ventas por cadena para ponderar.
    t.loc["Ciudad"] = [t.variacion.mean(), t.cambian.mean(), t.productos.sum()]
    return t


def tasa_previa(precios, fechas, idx):
    """Probabilidad diaria de cambio de cada cadena, promedio de los días ya vistos."""
    tasas = []
    for a, b in zip(fechas, fechas[1:]):
        par = precios[[a, b]].dropna()
        tasas.append((par[a] != par[b]).groupby("cadena").mean())
    tasa = pd.concat(tasas, axis=1).mean(axis=1)
    # Una cadena sin historia todavía (Farmacity faltó el 17/12) usa el promedio de las demás.
    return tasa.reindex(idx.get_level_values("cadena")).fillna(tasa.mean()).to_numpy()


def marca_movida(precios, marca, a, b, idx):
    """1 si algún otro producto de la marca, en la misma cadena, cambió entre a y b."""
    par = precios[[a, b]].dropna()
    cambio = (par[a] != par[b]).astype(int)
    m = marca.reindex(par.index)
    total = cambio.groupby([par.index.get_level_values("cadena"), m]).transform("sum")
    return ((total - cambio) > 0).reindex(idx, fill_value=False).to_numpy()


def puntajes(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {
        "brier": float(np.mean((y - p) ** 2)),
        "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def varas(carpeta):
    precios, marca = cargar(carpeta)
    fechas = list(precios.columns)
    print(f"{len(fechas)} días, de {fechas[0]} a {fechas[-1]}")
    print(resumen(precios, fechas[0], fechas[-1]).round(2).to_string())
    print("\nQué productos cambian mañana (cada fila predice con los días anteriores)")
    filas = []
    for i in range(2, len(fechas) - 1):
        hoy, manana = fechas[i], fechas[i + 1]
        par = precios[[hoy, manana]].dropna()
        y = (par[hoy] != par[manana]).to_numpy().astype(float)
        cadena = tasa_previa(precios, fechas[: i + 1], par.index)
        movida = marca_movida(precios, marca, fechas[max(0, i - 3)], hoy, par.index)
        # Duplica la probabilidad si la marca se movió y conserva el promedio de la cadena.
        q = cadena * np.where(movida, 2.0, 1.0)
        media = pd.Series(q).groupby(par.index.get_level_values("cadena")).transform("mean").to_numpy()
        q = np.where(media > 0, q * cadena / np.where(media > 0, media, 1), cadena)
        fila = {"predice": manana, "cambian_%": 100 * y.mean()}
        for nombre, p in {"nadie": np.zeros_like(y), "cadena": cadena, "marca": q}.items():
            fila[f"logloss_{nombre}"] = puntajes(y, p)["logloss"]
        filas.append(fila)
    t = pd.DataFrame(filas).set_index("predice")
    t.loc["promedio"] = t.mean()
    print(t.round(4).to_string())


def modelos(precios, hasta):
    """Pronósticos a 7 días. Devuelve {modelo: tabla por cadena con variacion y cambian}."""
    fechas = list(precios.columns)
    desde = (dt.date.fromisoformat(hasta) - dt.timedelta(days=7)).isoformat()
    anteriores = [f for f in fechas if f >= desde]
    dias = (dt.date.fromisoformat(hasta) - dt.date.fromisoformat(anteriores[0])).days
    ultima = resumen(precios, anteriores[0], hasta)[["variacion", "cambian"]] * 7 / dias
    nada = ultima * 0
    ipc = ultima.assign(variacion=IPC_SEMANAL)
    return {"nada_cambia": nada, "repetir_semana": ultima, "ipc_general": ipc}


def predecir(carpeta, hasta, salida):
    precios, _ = cargar(carpeta, hasta)
    if hasta not in precios.columns:
        raise SystemExit(f"Falta el extracto del {hasta}")
    objetivo = (dt.date.fromisoformat(hasta) + dt.timedelta(days=7)).isoformat()
    sello = {
        "capa": "precios",
        "sellado_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "datos": [precios.columns[0], hasta],
        "objetivo": objetivo,
        "medida": "variación % media de precios de lista entre las dos fechas y % de productos que cambian, "
        "por cadena; la ciudad es el promedio simple de las cadenas",
        "oficial": "repetir_semana",
        "pronosticos": {n: t.round(3).to_dict("index") for n, t in modelos(precios, hasta).items()},
    }
    if os.path.exists(salida):
        raise SystemExit(f"{salida} ya existe: un sello no se pisa")
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(sello, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(sello, ensure_ascii=False, indent=2))


def corregir(carpeta, ruta):
    with open(ruta, encoding="utf-8") as f:
        sello = json.load(f)
    precios, _ = cargar(carpeta, sello["objetivo"])
    corte, objetivo = sello["datos"][1], sello["objetivo"]
    if objetivo not in precios.columns:
        raise SystemExit(f"Todavía no está el extracto del {objetivo}")
    real = resumen(precios, corte, objetivo)
    print(f"Real, del {corte} al {objetivo}\n{real.round(2).to_string()}\n")
    filas = []
    for nombre, por_cadena in sello["pronosticos"].items():
        p = pd.DataFrame(por_cadena).T
        error = (p - real[["variacion", "cambian"]]).abs().dropna()
        cadenas = error.drop(index="Ciudad")
        filas.append(
            {
                "modelo": nombre + (" (oficial)" if nombre == sello["oficial"] else ""),
                "error_variacion_ciudad": error.variacion["Ciudad"],
                "error_variacion_cadenas": cadenas.variacion.mean(),
                "error_cambian_cadenas": cadenas.cambian.mean(),
            }
        )
    print(pd.DataFrame(filas).set_index("modelo").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="accion", required=True)
    for accion in ("varas", "predecir", "corregir"):
        s = sub.add_parser(accion)
        s.add_argument("carpeta")
        if accion == "predecir":
            s.add_argument("--hasta", required=True)
            s.add_argument("--salida", required=True)
        if accion == "corregir":
            s.add_argument("sello")
    a = ap.parse_args()
    if a.accion == "varas":
        varas(a.carpeta)
    elif a.accion == "predecir":
        predecir(a.carpeta, a.hasta, a.salida)
    else:
        corregir(a.carpeta, a.sello)
