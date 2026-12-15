"""Mundo sintético de Río Cuarto para probar la tubería de punta a punta.

OJO: nada de esto son datos reales. Sirve para tener una "verdad" conocida y
poder medir si la simulación + la corrección de sesgo la recuperan. Cuando
estén los datos reales (Censo 2022, DINE 2019/2023) se reemplaza este módulo
por cargadores en `simar/datos.py` con la misma interfaz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BLOQUES = ["A", "B", "C"]  # ciego de partidos: el modelo nunca ve nombres reales
EDADES = ["16-29", "30-49", "50+"]
EDUC = ["hasta_secundario", "superior"]

# Coeficientes "verdaderos" del logit individual (referencia: bloque C).
# Columnas: intercepto, joven, mayor, superior, nbi, empleo_publico
BETA_VERDAD = {
    "A": np.array([0.3, -0.4, 0.5, -0.3, 0.9, 0.8]),
    "B": np.array([0.5, 0.6, -0.2, 0.4, -0.7, -0.5]),
}


def generar_circuitos(n: int = 60, semilla: int = 7) -> pd.DataFrame:
    """Marginales censales por circuito (proporciones) + electores."""
    rng = np.random.default_rng(semilla)
    joven = rng.beta(4, 9, n)
    mayor = rng.beta(4, 9, n) * (1 - joven)
    superior = rng.beta(3, 6, n)
    nbi = rng.beta(1.5, 12, n)
    publico = rng.beta(2, 10, n)
    return pd.DataFrame(
        {
            "circuito": [f"RC{i:03d}" for i in range(n)],
            "electores": rng.integers(2_000, 9_000, n),
            "p_16-29": joven,
            "p_50+": mayor,
            "p_30-49": 1 - joven - mayor,
            "p_superior": superior,
            "nbi": nbi,
            "empleo_publico": publico,
        }
    )


def _x_individuo(edad: str, educ: str, nbi: float, publico: float) -> np.ndarray:
    return np.array(
        [1.0, edad == "16-29", edad == "50+", educ == "superior", nbi * 5, publico * 5],
        dtype=float,
    )


def prob_verdadera(edad: str, educ: str, nbi: float, publico: float, efecto: np.ndarray) -> np.ndarray:
    x = _x_individuo(edad, educ, nbi, publico)
    logits = np.array([BETA_VERDAD["A"] @ x + efecto[0], BETA_VERDAD["B"] @ x + efecto[1], 0.0])
    e = np.exp(logits - logits.max())
    return e / e.sum()


def resultados_verdaderos(circ: pd.DataFrame, semilla: int = 11) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (elección objetivo, elección anterior) en shares por circuito."""
    rng = np.random.default_rng(semilla)
    efectos = rng.normal(0, 0.25, (len(circ), 2))
    filas = []
    for (_, c), ef in zip(circ.iterrows(), efectos):
        p = np.zeros(3)
        for edad in EDADES:
            for educ in EDUC:
                peso = c[f"p_{edad}"] * (c["p_superior"] if educ == "superior" else 1 - c["p_superior"])
                p += peso * prob_verdadera(edad, educ, c["nbi"], c["empleo_publico"], ef)
        filas.append(p / p.sum())
    objetivo = pd.DataFrame(filas, columns=BLOQUES, index=circ["circuito"])
    # Elección anterior: mismo patrón con un swing nacional y ruido local.
    swing = np.array([0.06, -0.04, -0.02])
    anterior = (objetivo + swing + rng.normal(0, 0.025, objetivo.shape)).clip(0.01)
    anterior = anterior.div(anterior.sum(axis=1), axis=0)
    return objetivo, anterior
