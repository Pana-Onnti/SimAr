"""Préstamos personales de los bancos por trimestre, con las series oficiales del BCRA.

- serie 417 (din3_ser.txt): saldo diario de préstamos personales en pesos al sector privado. Se promedia el trimestre, se
  descuenta el IPC y se compara con el trimestre anterior.
- serie 3786 (tas2_ser.txt): tasa mensual de los personales, % nominal anual. Se promedia el trimestre.

Control: en noviembre de 2026 dan 22,69 billones y 63,8%, contra 22,68 y 63,8 del Informe Monetario Mensual del BCRA.

    # en data/raw/bcra/, de https://www.bcra.gob.ar/consulta-de-series-estadisticas-en-formato-txt/
    python scripts/preparar_credito_bcra.py
"""
import pandas as pd
from preparar_cambios_eph import RAIZ, RAW


def serie(archivo: str, codigo: int) -> pd.Series:
    prefijo = f"{codigo};"
    with open(RAW / "bcra" / archivo, encoding="latin-1") as f:
        filas = [x.strip().split(";") for x in f if x.startswith(prefijo)]
    s = pd.Series([float(x[2]) for x in filas], index=pd.to_datetime([x[1] for x in filas], format="%d/%m/%Y"))
    return s.groupby(s.index.to_period("M")).mean()


def main():
    i = pd.read_csv(RAW / "serie_ipc_divisiones.csv", sep=";", encoding="latin-1", dtype=str)
    i = i[(i.Codigo == "0") & (i.Region == "Nacional")]
    ipc = pd.Series(i.Indice_IPC.str.replace(",", ".").astype(float).to_numpy(),
                    index=pd.PeriodIndex(i.Periodo.str[:4] + "-" + i.Periodo.str[4:], freq="M"))
    saldo, tasa = serie("din3_ser.txt", 417), serie("tas2_ser.txt", 3786)
    trim = lambda s: s.groupby(s.index.asfreq("Q")).agg(["mean", "size"]).query("size == 3")["mean"]  # noqa: E731
    d = pd.DataFrame({"personales_real_var": 100 * trim((saldo / ipc).dropna()).pct_change(), "tasa_personales": trim(tasa)}).dropna()
    d.insert(0, "trim", d.index.quarter)
    d.insert(0, "anio", d.index.year)
    d.round(2).to_csv(RAIZ / "data/contraste/credito_bcra.csv", index=False)
    print(d.round(2).tail(16).to_string(), len(d))


if __name__ == "__main__":
    main()
