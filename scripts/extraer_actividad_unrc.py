"""Saca la serie mensual de actividad de Río Cuarto de los gráficos vectoriales del informe de la UNRC.

  pip install pdfplumber
  python scripts/extraer_actividad_unrc.py INFORME.pdf 2022-04 2026-06 SALIDA.csv

El informe publica los meses solo como líneas. Cada línea tiene un vértice por mes; la altura se
convierte a índice con las etiquetas del eje y el primer mes de la serie vale 100.
"""
import sys

import numpy as np
import pandas as pd
import pdfplumber

# Página: columnas en el orden en que están dibujadas (verificado contra la leyenda del 2T 2026).
PAGINAS = {
    11: ["total", "total_desestacionalizado", "total_tendencia"],
    12: ["total_control", "comercio", "industria", "servicios"],
}


def extraer(ruta, desde, hasta):
    meses = pd.period_range(desde, hasta, freq="M")
    columnas = {}
    with pdfplumber.open(ruta) as pdf:
        for numero, nombres in PAGINAS.items():
            pagina = pdf.pages[numero - 1]
            eje = [
                (float(w["text"]), (w["top"] + w["bottom"]) / 2)
                for w in pagina.extract_words()
                if w["x0"] < 50 and w["text"].isdigit()
            ]
            por_punto = np.polyfit([y for _, y in eje], [v for v, _ in eje], 1)[0]
            lineas = [c for c in pagina.curves if len(c["pts"]) == len(meses)]
            if len(lineas) != len(nombres):
                raise SystemExit(f"Página {numero}: esperaba {len(nombres)} líneas de {len(meses)} meses")
            for nombre, linea in zip(nombres, lineas):
                y = np.array([p[1] for p in linea["pts"]])
                columnas[nombre] = 100 + por_punto * (y - y[0])
    t = pd.DataFrame(columnas, index=meses.rename("mes"))
    diferencia = (t.total - t.total_control).abs().max()
    if diferencia > 0.5:
        raise SystemExit(f"La serie total no coincide entre los dos gráficos ({diferencia:.2f})")
    return t.drop(columns="total_control")


if __name__ == "__main__":
    ruta, desde, hasta, salida = sys.argv[1:]
    tabla = extraer(ruta, desde, hasta).round(1)
    tabla.to_csv(salida)
    trimestral = tabla.groupby(tabla.index.asfreq("Q")).mean()
    print("Interanual trimestral, para cotejar con la Tabla 1 del informe")
    print((100 * trimestral.pct_change(4)).dropna().round(1).to_string())
