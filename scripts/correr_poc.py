"""Corre la POC de punta a punta sobre el mundo sintético de Río Cuarto.

    python scripts/correr_poc.py                 # backend simulado (sin costo)
    python scripts/correr_poc.py --backend claude --circuitos 8   # API real, chico
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simar.agentes import Claude, SimuladoSesgado, simular  # noqa: E402
from simar.evaluacion import (Recalibrador, base_eleccion_anterior, base_regresion_censal,  # noqa: E402
                              congelar, metricas, post_estratificar, split_test)
from simar.mundo import generar_circuitos, resultados_verdaderos  # noqa: E402
from simar.poblacion import muestrear_agentes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["simulado", "claude"], default="simulado")
    ap.add_argument("--circuitos", type=int, default=60)
    ap.add_argument("--semillas", type=int, default=3)
    args = ap.parse_args()

    circ = generar_circuitos(args.circuitos)
    real, anterior = resultados_verdaderos(circ)
    electores = circ.set_index("circuito")["electores"]

    test = split_test(list(circ["circuito"]))
    huella = congelar(test, RAIZ / "splits" / f"test_{args.circuitos}.txt")
    train = [c for c in circ["circuito"] if c not in test]
    test = sorted(test)

    agentes = muestrear_agentes(circ)
    if args.backend == "simulado":
        rng = np.random.default_rng(11)  # mismos efectos locales que el mundo
        efectos = dict(zip(circ["circuito"], rng.normal(0, 0.25, (len(circ), 2))))
        backend = SimuladoSesgado(efectos_circuito=efectos)
    else:
        backend = Claude()

    resultados = {}
    for n_sem in sorted({1, args.semillas}):
        probs = simular(agentes, backend, semillas=tuple(range(n_sem)))
        sim = post_estratificar(agentes, probs)
        recal = Recalibrador().ajustar(sim.loc[train], real, ponderar=electores.loc[train])
        resultados[f"SimAR crudo ({n_sem} semilla/s)"] = sim
        resultados[f"SimAR recalibrado ({n_sem} semilla/s)"] = recal.aplicar(sim)

    resultados["Base: elección anterior + swing"] = base_eleccion_anterior(anterior, real, train)
    resultados["Base: regresión censal"] = base_regresion_censal(circ, real, train)
    resultados["Base: ingenua (1/3 cada uno)"] = pd.DataFrame(1 / 3, index=real.index, columns=real.columns)

    tabla = pd.DataFrame({k: metricas(v, real.loc[test], electores) for k, v in resultados.items()}).T
    print(f"Test congelado: {len(test)} circuitos, huella {huella}. Train: {len(train)}.")
    print("ATENCIÓN: mundo sintético, no son datos reales de Río Cuarto.\n")
    print(tabla.round(2).to_string())
    (RAIZ / "resultados").mkdir(exist_ok=True)
    tabla.round(4).to_csv(RAIZ / "resultados" / f"metricas_{args.backend}.csv")
    (RAIZ / "resultados" / f"corrida_{args.backend}.json").write_text(
        json.dumps({"huella_test": huella, "n_train": len(train), "n_test": len(test)}, indent=2))


if __name__ == "__main__":
    main()
