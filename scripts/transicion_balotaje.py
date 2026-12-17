"""Transiciones primera vuelta -> balotaje 2023 en Córdoba (inferencia ecológica sobre todos los circuitos).
Son datos de 2023, anteriores a la elección objetivo: no hay filtración. Salida: data/cordoba/transicion_balotaje_2023.csv
    python scripts/transicion_balotaje.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from backtest_dine import B23, shares
from diagnostico_identidades import C23, D, transiciones_ecologicas

s23, _, v23 = shares(D / "dine_2023.csv", B23)
bal = pd.read_csv(D / "dine_2023_balotaje.csv", dtype={"circuito": str})
t = bal.pivot_table(index="circuito", columns="agrupacion_o_tipo", values="votos", aggfunc="sum").fillna(0)
b = pd.DataFrame({"Milei": t["LA LIBERTAD AVANZA"], "Massa": t["UNION POR LA PATRIA"],
                  "Blanco": t["EN BLANCO"] + t["NULO"]})
com = s23.dropna().index.intersection(b.index)
com = com[b.loc[com].sum(axis=1) > 0]
bs = b.loc[com].div(b.loc[com].sum(axis=1), axis=0)
T = transiciones_ecologicas(s23.loc[com, C23], bs, v23.loc[com])
print(f"{len(com)} circuitos de Córdoba. Transiciones primera vuelta -> balotaje (%):")
print((T * 100).round(0).to_string())
T.round(4).to_csv(D / "transicion_balotaje_2023.csv")
