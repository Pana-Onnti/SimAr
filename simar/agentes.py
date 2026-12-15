"""Agentes generativos: biografía, prompt ciego de partidos y backends de LLM.

Backends:
- `SimuladoSesgado`: imita los sesgos típicos de un LLM (comprime la varianza
  hacia el centro e inclina hacia un bloque) sobre la verdad del mundo sintético.
  Sirve para probar que la corrección de sesgo funciona antes de gastar tokens.
- `Claude`: llama a la API de Anthropic (requiere `pip install anthropic` y
  ANTHROPIC_API_KEY). Pide una distribución de probabilidad, no un voto único.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import numpy as np

from .mundo import BLOQUES, prob_verdadera

# Plataformas descriptas sin nombres de partidos ni candidatos (ciego de partidos).
PLATAFORMAS = {
    "A": "Prioriza el rol del Estado, el empleo público, subsidios y control de precios.",
    "B": "Prioriza bajar el gasto y los impuestos, desregular y abrir la economía.",
    "C": "Propone una vía intermedia: orden fiscal gradual con red de contención social.",
}

VARIANTES_PROMPT = [
    "Sos {bio}. Se vota para presidente. Opciones:\n{ops}\n"
    "Respondé SOLO un JSON con la probabilidad de votar cada opción, p. ej. {{\"A\":0.2,\"B\":0.5,\"C\":0.3}}.",
    "Imaginá la vida de esta persona: {bio}. Frente a estas propuestas:\n{ops}\n"
    "¿Con qué probabilidad vota cada una? Devolvé solo JSON con claves A, B, C que sumen 1.",
]


def biografia(a: dict) -> str:
    edad = {"16-29": "una persona joven de entre 16 y 29 años",
            "30-49": "una persona adulta de entre 30 y 49 años",
            "50+": "una persona de 50 años o más"}[a["edad"]]
    educ = "con estudios superiores" if a["educ"] == "superior" else "con estudios hasta el secundario"
    barrio = ("en un barrio con muchas necesidades básicas insatisfechas" if a["nbi"] > 0.15
              else "en un barrio de clase media")
    estado = " Muchos vecinos trabajan en el Estado." if a["empleo_publico"] > 0.2 else ""
    return f"{edad} de Río Cuarto, Córdoba, {educ}, que vive {barrio}.{estado}"


def armar_prompt(a: dict, variante: int) -> str:
    ops = "\n".join(f"{k}: {v}" for k, v in PLATAFORMAS.items())
    return VARIANTES_PROMPT[variante].format(bio=biografia(a), ops=ops)


def _rng(*partes) -> np.random.Generator:
    h = hashlib.sha256("|".join(map(str, partes)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


class SimuladoSesgado:
    """LLM de mentira con sesgos conocidos: compresión + inclinación + ruido."""

    def __init__(self, compresion: float = 0.45, inclinacion=(0.0, -0.35, 0.45), ruido: float = 0.3,
                 efectos_circuito: dict | None = None):
        self.compresion = compresion
        self.inclinacion = np.array(inclinacion)
        self.ruido = ruido
        self.efectos = efectos_circuito or {}

    def distribucion(self, a: dict, variante: int, semilla: int) -> np.ndarray:
        ef = self.efectos.get(a["circuito"], np.zeros(2))
        p = prob_verdadera(a["edad"], a["educ"], a["nbi"], a["empleo_publico"], ef)
        logit = np.log(p) * self.compresion + self.inclinacion
        logit += _rng(a["agente"], variante, semilla).normal(0, self.ruido, 3)
        e = np.exp(logit - logit.max())
        return e / e.sum()


class Claude:
    def __init__(self, modelo: str = "claude-sonnet-5-5", temperatura: float = 1.0):
        import anthropic  # import perezoso: la POC corre sin la dependencia
        self.cliente = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.modelo = modelo
        self.temperatura = temperatura

    def distribucion(self, a: dict, variante: int, semilla: int) -> np.ndarray:
        msg = self.cliente.messages.create(
            model=self.modelo, max_tokens=100, temperature=self.temperatura,
            messages=[{"role": "user", "content": armar_prompt(a, variante)}],
        )
        texto = msg.content[0].text
        m = re.search(r"\{.*\}", texto, re.S)
        d = json.loads(m.group(0)) if m else {}
        p = np.array([max(float(d.get(k, 0)), 1e-4) for k in BLOQUES])
        return p / p.sum()


def simular(agentes, backend, semillas=(0, 1, 2), variantes=(0, 1)) -> np.ndarray:
    """Ensamble: promedio sobre semillas x variantes de prompt. Devuelve (n_agentes, 3)."""
    out = np.zeros((len(agentes), 3))
    for i, a in enumerate(agentes.to_dict("records")):
        out[i] = np.mean([backend.distribucion(a, v, s) for s in semillas for v in variantes], axis=0)
    return out
