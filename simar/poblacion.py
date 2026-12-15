"""Población sintética: IPF (raking) sobre marginales censales y muestreo de agentes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .mundo import EDADES, EDUC


def ipf(semilla_conjunta: np.ndarray, marg_filas: np.ndarray, marg_cols: np.ndarray,
        tol: float = 1e-9, max_iter: int = 500) -> np.ndarray:
    """Ajusta una tabla conjunta a dos marginales (Deming-Stephan).

    `semilla_conjunta` trae la estructura de asociación (p. ej. de EPH);
    las marginales salen del censo del circuito.
    """
    t = semilla_conjunta.astype(float).copy()
    for _ in range(max_iter):
        t *= (marg_filas / t.sum(axis=1))[:, None]
        t *= (marg_cols / t.sum(axis=0))[None, :]
        if np.abs(t.sum(axis=1) - marg_filas).max() < tol:
            break
    return t / t.sum()


# Asociación edad x educación (PLACEHOLDER: reemplazar por la tabla de EPH del aglomerado).
SEMILLA_EDAD_EDUC = np.array([[0.70, 0.30], [0.62, 0.38], [0.78, 0.22]])


def tabla_celdas(c: pd.Series) -> pd.DataFrame:
    marg_edad = np.array([c[f"p_{e}"] for e in EDADES])
    marg_educ = np.array([1 - c["p_superior"], c["p_superior"]])
    t = ipf(SEMILLA_EDAD_EDUC, marg_edad, marg_educ)
    return pd.DataFrame(
        [(e, d, t[i, j]) for i, e in enumerate(EDADES) for j, d in enumerate(EDUC)],
        columns=["edad", "educ", "peso_censal"],
    )


def muestrear_agentes(circ: pd.DataFrame, por_celda: int = 2) -> pd.DataFrame:
    """Muestreo estratificado: `por_celda` agentes por celda y circuito.

    La representatividad se recupera después con post-estratificación
    (peso_censal / n_agentes_celda), no con el muestreo.
    """
    filas = []
    for _, c in circ.iterrows():
        celdas = tabla_celdas(c)
        for _, cel in celdas.iterrows():
            for k in range(por_celda):
                filas.append({
                    "circuito": c["circuito"], "edad": cel["edad"], "educ": cel["educ"],
                    "nbi": c["nbi"], "empleo_publico": c["empleo_publico"],
                    "peso": cel["peso_censal"] / por_celda,
                    "agente": f"{c['circuito']}-{cel['edad']}-{cel['educ']}-{k}",
                })
    return pd.DataFrame(filas)
