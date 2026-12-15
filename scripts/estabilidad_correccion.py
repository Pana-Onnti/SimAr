"""Chequeo gratis de estabilidad de la corrección (sin llamar a la API).

Dentro de los circuitos de TRAIN de la muestra provincial 2025, parte en dos mitades por hash,
estima la corrección en una y la aplica en la otra (y al revés). Compara coeficientes y error.
El test congelado no se toca.
"""
import hashlib
import io
import contextlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import correr_claude_rio_cuarto as m  # noqa: E402

capt = {}
orig = m.elegir_correccion


def espiar(sim, real, train, pesos):
    capt.update(sim=sim, real=real, train=list(train), pesos=pesos)
    return orig(sim, real, train, pesos)


m.elegir_correccion = espiar
sys.argv = ["x", "--ambito", "cordoba", "--eleccion", "2025", "--modelo", "claude-opus-4-6", "--capas",
            "ancla_rama", "--por-celda", "1", "--variantes", "1", "--batch", "--muestra", "150"]
with contextlib.redirect_stdout(io.StringIO()):
    m.main()
sim, real, train, pesos = capt["sim"], capt["real"], capt["train"], capt["pesos"]
cols = list(sim.columns)
mitad = {c: int(hashlib.sha256(f"mitad:{c}".encode()).hexdigest(), 16) % 2 for c in train}
A = [c for c in train if mitad[c] == 0]
B = [c for c in train if mitad[c] == 1]


def coefs(tr):
    zs, zr = m._z(sim), m._z(real.loc[sim.index])
    out = {}
    for k in cols:
        X = np.column_stack([zs.loc[tr, k], np.ones(len(tr))])
        out[k] = np.linalg.lstsq(X, zr.loc[tr, k], rcond=None)[0]
    return out


def err(pred, ev):
    e = (pred.loc[ev, cols] - real.loc[ev, cols]).abs().mean(axis=1) * 100
    return np.average(e, weights=pesos.loc[ev])


print(f"Mitad A: {len(A)} circuitos, mitad B: {len(B)} (todos de train)\n")
ca, cb = coefs(A), coefs(B)
print("Coeficientes (a, b) estimados en cada mitad:")
for k in cols:
    print(f"  {k:6s} A: a={ca[k][0]:5.2f} b={ca[k][1]:+.2f}   B: a={cb[k][0]:5.2f} b={cb[k][1]:+.2f}")
print("\nError ponderado (pp) al aplicar en la OTRA mitad:")
for modo in ["ninguno", "sesgo", "afin"]:
    ab = err(m.recalibrar(sim, real, A, modo), B)
    ba = err(m.recalibrar(sim, real, B, modo), A)
    print(f"  {modo:8s} A->B {ab:5.2f}   B->A {ba:5.2f}")
