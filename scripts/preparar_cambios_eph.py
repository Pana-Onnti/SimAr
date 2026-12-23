"""Serie nacional trimestral para el piloto de contraste: qué hicieron los hogares (V13 a V17) y qué se sabía de la economía.

Solo entra a la consigna lo que el INDEC publica antes que los microdatos de la EPH: IPC, índice de salarios registrados y
tasas de empleo, desocupación e informalidad (informe de mercado de trabajo; acá se recalculan con los microdatos).

    # zips de la EPH en data/raw/eph/ y, en data/raw/, serie_ipc_divisiones.csv e indice_salarios.csv, todo del INDEC
    python scripts/preparar_cambios_eph.py
"""
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from preparar_contraste_eph import CLAVE, PREGUNTAS, fila, leer

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data/raw"
TRIMESTRES = [(a, t) for a in (2023, 2024, 2025) for t in (1, 2, 3, 4)] + [(2026, 1), (2026, 2)]


def trimestre(q) -> dict:
    a, t = q
    z = zipfile.ZipFile(RAW / f"eph/EPH_usu_{t}_Trim_{a}_txt.zip")
    h = leer(z, "hogar", CLAVE + ["REALIZADA", "PONDERA", *PREGUNTAS])
    p = leer(z, "individual", CLAVE + ["PONDERA", "ESTADO", "CAT_OCUP", "PP07H"])
    h = h[h.REALIZADA == 1]
    w = lambda m: p.PONDERA[m].sum()  # noqa: E731
    ocupados, desocupados, asalariados = p.ESTADO == 1, p.ESTADO == 2, (p.ESTADO == 1) & (p.CAT_OCUP == 3)
    d = {"anio": a, "trim": t, "empleo": 100 * w(ocupados) / p.PONDERA.sum(),
         "desocupacion": 100 * w(desocupados) / w(ocupados | desocupados),
         "informalidad": 100 * w(asalariados & (p.PP07H == 2)) / w(asalariados & p.PP07H.isin([1, 2]))}
    for v in PREGUNTAS:
        f = fila(h, v)
        d[v], d[f"se_{v}"] = f["pct_si"], round(f["margen_pp"] / 1.96, 2)
    return d


def main():
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame(ex.map(trimestre, TRIMESTRES))
    i = pd.read_csv(RAW / "serie_ipc_divisiones.csv", sep=";", decimal=",", encoding="latin-1", dtype={"Codigo": str})
    i = i[(i.Codigo == "0") & (i.Region == "Nacional")]
    ipc = pd.Series(pd.to_numeric(i.Indice_IPC.astype(str).str.replace(",", ".")).to_numpy(),
                    index=pd.PeriodIndex(i.Periodo.astype(str).str[:6].radd("").map(lambda s: f"{s[:4]}-{s[4:]}"), freq="M"))
    s = pd.read_csv(RAW / "indice_salarios.csv", sep=";", decimal=",")
    sal = pd.Series(s.IS_total_registrado.to_numpy(float),
                    index=pd.PeriodIndex(pd.to_datetime(s.periodo, dayfirst=True), freq="M"))
    real = (sal / ipc).dropna()
    meses = [pd.period_range(f"{a}-{3 * t - 2:02d}", periods=3, freq="M") for a, t in TRIMESTRES]
    d["inflacion_anual"] = [100 * (ipc[m].mean() / ipc[m - 12].mean() - 1) for m in meses]
    d["inflacion_mensual"] = [100 * ((ipc[m[-1]] / ipc[m[0] - 1]) ** (1 / 3) - 1) for m in meses]
    d["salario_real"] = [real[m].mean() for m in meses]
    d["salario_real_var"] = [100 * (real[m].mean() / real[m - 12].mean() - 1) for m in meses]
    d["salario_real"] = 100 * d.salario_real / d.salario_real.iloc[0]
    assert np.isfinite(d.to_numpy(float)).all()
    d.round(2).to_csv(RAIZ / "data/contraste/eph_nacional_trimestral.csv", index=False)
    print(d.round(1).to_string())


if __name__ == "__main__":
    main()
