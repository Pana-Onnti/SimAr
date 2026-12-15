"""Split congelado, post-estratificación, recalibración, líneas de base y métricas."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .mundo import BLOQUES

EPS = 1e-6


# ---------- Split congelado ----------

def split_test(circuitos: list[str], frac: float = 0.3, sal: str = "simar-rc-v1") -> set[str]:
    """Asignación determinística por hash: no depende del orden ni de los datos."""
    return {c for c in circuitos
            if int(hashlib.sha256(f"{sal}:{c}".encode()).hexdigest(), 16) % 1000 < frac * 1000}


def congelar(test: set[str], ruta: Path) -> str:
    """Escribe la lista de test y devuelve su huella. Si ya existe, exige que coincida."""
    contenido = "\n".join(sorted(test)) + "\n"
    huella = hashlib.sha256(contenido.encode()).hexdigest()[:16]
    if ruta.exists():
        previo = ruta.read_text()
        if previo != contenido:
            raise RuntimeError(f"El test congelado en {ruta} cambió. No se toca el test.")
    else:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(contenido)
    return huella


# ---------- Agregación ----------

def post_estratificar(agentes: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    """Share por circuito = suma ponderada por peso censal de la celda."""
    df = agentes[["circuito", "peso"]].copy()
    for j, b in enumerate(BLOQUES):
        df[b] = probs[:, j] * df["peso"]
    agg = df.groupby("circuito")[BLOQUES + ["peso"]].sum()
    return agg[BLOQUES].div(agg["peso"], axis=0)


# ---------- Recalibración (se estima SOLO en train) ----------

def _log_ratio(p: pd.DataFrame) -> np.ndarray:
    lp = np.log(p[BLOQUES].clip(EPS).to_numpy())
    return lp[:, :-1] - lp[:, [-1]]  # referencia: último bloque


def _desde_log_ratio(z: np.ndarray, index) -> pd.DataFrame:
    z = np.column_stack([z, np.zeros(len(z))])
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return pd.DataFrame(e / e.sum(axis=1, keepdims=True), columns=BLOQUES, index=index)


class Recalibrador:
    """Ajuste afín en log-ratios: z_real ≈ a_k · z_sim + b_k, por bloque.

    Corrige la compresión (a_k > 1) y la inclinación (b_k) del LLM.
    """

    def ajustar(self, sim: pd.DataFrame, real: pd.DataFrame, ponderar=None):
        zs, zr = _log_ratio(sim), _log_ratio(real.loc[sim.index])
        w = np.ones(len(zs)) if ponderar is None else np.asarray(ponderar, float)
        self.coef = []
        for k in range(zs.shape[1]):
            X = np.column_stack([zs[:, k], np.ones(len(zs))])
            W = np.diag(w)
            self.coef.append(np.linalg.solve(X.T @ W @ X, X.T @ W @ zr[:, k]))
        return self

    def aplicar(self, sim: pd.DataFrame) -> pd.DataFrame:
        zs = _log_ratio(sim)
        z = np.column_stack([a * zs[:, k] + b for k, (a, b) in enumerate(self.coef)])
        return _desde_log_ratio(z, sim.index)


# ---------- Líneas de base ----------

def base_eleccion_anterior(anterior: pd.DataFrame, real: pd.DataFrame, train) -> pd.DataFrame:
    """Elección anterior + swing uniforme estimado en train."""
    swing = (real.loc[train] - anterior.loc[train]).mean()
    p = (anterior + swing).clip(EPS)
    return p.div(p.sum(axis=1), axis=0)


def base_regresion_censal(circ: pd.DataFrame, real: pd.DataFrame, train, lam: float = 1e-2):
    """Ridge sobre log-ratios con covariables censales, ajustado en train."""
    cols = ["p_16-29", "p_50+", "p_superior", "nbi", "empleo_publico"]
    X = circ.set_index("circuito")[cols]
    Xd = np.column_stack([np.ones(len(X)), X.to_numpy()])
    tr = X.index.isin(list(train))
    zr = _log_ratio(real.loc[X.index])
    B = np.linalg.solve(Xd[tr].T @ Xd[tr] + lam * np.eye(Xd.shape[1]), Xd[tr].T @ zr[tr])
    return _desde_log_ratio(Xd @ B, X.index)


# ---------- Métricas ----------

def metricas(pred: pd.DataFrame, real: pd.DataFrame, electores: pd.Series) -> dict:
    p, r = pred.loc[real.index, BLOQUES], real[BLOQUES]
    w = electores.loc[real.index].to_numpy()
    err = (p - r).abs().to_numpy() * 100
    total_pred = (p.to_numpy() * w[:, None]).sum(0) / w.sum()
    total_real = (r.to_numpy() * w[:, None]).sum(0) / w.sum()
    return {
        "MAE_circuito_pp": float(err.mean()),
        "RMSE_circuito_pp": float(np.sqrt((err ** 2).mean())),
        "error_total_ciudad_pp": float(np.abs(total_pred - total_real).max() * 100),
        "logscore": float(-(r.to_numpy() * np.log(p.clip(EPS).to_numpy())).sum(1).mean()),
        # Si la predicción no distingue (empate), no cuenta como acierto.
        "acierta_ganador_%": float(((p.to_numpy().argmax(1) == r.to_numpy().argmax(1))
                                    & (np.ptp(p.to_numpy(), axis=1) > EPS)).mean() * 100),
    }
