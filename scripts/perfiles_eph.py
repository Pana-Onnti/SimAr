"""Perfiles de agentes con personas reales y anónimas de la EPH de Río Cuarto, sin llamar a la API.

Hoy la población sortea cada rasgo por separado (informalidad, cobertura, jubilación, rama) y usa una tabla de edad por
educación inventada. Acá cada agente copia la combinación completa de rasgos de una persona encuestada ("donante").

Construcción: EPH 2024 y 2025. Examen: EPH 1T y 2T 2026. La EPH vuelve a encuestar las mismas viviendas, así que las
viviendas que aparecen en el examen se sacan de la construcción.

    python scripts/perfiles_eph.py --bajar            # baja los 10 zips del INDEC a data/raw/eph/
    python scripts/perfiles_eph.py                    # mide y guarda data/contraste/perfiles_eph_*.csv
    python scripts/perfiles_eph.py --salida X.csv     # además escribe 1.000 agentes de la ciudad, ajustados al Censo 2022
"""
import argparse
import itertools
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))
from preparar_contraste_eph import CLAVE, PREGUNTAS, leer  # noqa: E402

from simar.poblacion import SEMILLA_EDAD_EDUC, ipf  # noqa: E402

CARPETA = RAIZ / "data/raw/eph"
URL = "https://www.indec.gob.ar/ftp/cuadros/menusuperior/eph/"
CONSTRUCCION = [(a, t) for a in (2024, 2025) for t in (1, 2, 3, 4)]
EXAMEN = [(2026, 1), (2026, 2)]
RIO_CUARTO, GRAN_CORDOBA = 36, 13
CIUDAD = ["165", "186", "188"]
EDADES = ["16-29", "30-49", "50+"]
RAMAS = ["agro", "industria", "construccion", "comercio", "transporte", "estado", "educacion_salud", "servicios",
         "domestico"]
RASGOS = ["sexo", "edad", "educ", "situacion", "cobertura", "rama"]


def rama(cod) -> str:
    if pd.isna(cod):
        return "no trabaja"
    d = int(cod) if cod < 100 else int(cod) // 100
    for hasta, nombre in [(3, "agro"), (39, "industria"), (40, "construccion"), (48, "comercio"), (53, "transporte"),
                          (56, "comercio"), (82, "servicios"), (84, "estado"), (88, "educacion_salud"),
                          (96, "servicios"), (98, "domestico")]:
        if d <= hasta:
            return nombre
    return "servicios"


def cargar(anio: int, trim: int) -> pd.DataFrame:
    z = zipfile.ZipFile(CARPETA / f"EPH_usu_{trim}_Trim_{anio}_txt.zip")
    jub = ["V2_01_M", "V2_02_M", "V2_03_M"]
    p = leer(z, "individual", CLAVE + ["AGLOMERADO", "PONDERA", "CH03", "CH04", "CH06", "CH08", "CH10", "NIVEL_ED", "ESTADO", "CAT_OCUP",
                                       "COMPONENTE", "IPCF",
                                       "EMPLEO", "PP04B_COD", "DECCFR", *jub])
    h = leer(z, "hogar", CLAVE + ["REALIZADA", "II7", "IX_TOT", "IX_MEN10", *PREGUNTAS])
    d = p.merge(h[h.REALIZADA == 1].drop(columns="REALIZADA"), on=CLAVE, validate="m:1")
    d = d[(d.CH06 >= 16) & d.ESTADO.isin([1, 2, 3])].copy()
    ocupado = d.ESTADO == 1
    jubilado = (d[jub].clip(lower=0).sum(axis=1) > 0) & ~ocupado
    d["sexo"] = np.where(d.CH04 == 2, "mujer", "varon")
    d["edad"] = pd.cut(d.CH06, [15, 29, 49, 130], labels=EDADES).astype(str)
    d["educ"] = np.where(d.NIVEL_ED.isin([5, 6]), "superior", "hasta_secundario")
    d["situacion"] = np.select(
        [ocupado & (d.EMPLEO == 1), ocupado, jubilado, d.ESTADO == 2],
        ["registrado", "informal", "jubilado", "desocupado"], "otro inactivo")
    d["cobertura"] = np.where(d.CH08.isin([4]), "sin", "con")
    d["rama"] = np.where(ocupado, d.PP04B_COD.map(rama), "no trabaja")
    d["decil"] = pd.to_numeric(d.DECCFR, errors="coerce")
    d["decil"] = d.decil.where(d.decil.between(1, 10))  # 12 y 13: sin ingresos o sin respuesta
    d["inquilino"] = d.II7 == 3
    return d.assign(anio=anio, trim=trim)


def conjuntas(d: pd.DataFrame, w: np.ndarray, rasgos=RASGOS) -> pd.Series:
    """Porcentaje de la población en cada cruce de a dos rasgos (todos los pares)."""
    s = {}
    for a, b in itertools.combinations(rasgos, 2):
        t = pd.Series(w).groupby([d[a].to_numpy(), d[b].to_numpy()]).sum() / w.sum() * 100
        s.update({(a, b, x, y): v for (x, y), v in t.items()})
    return pd.Series(s)


def error(p: pd.Series, q: pd.Series) -> float:
    """Distancia de variación total promedio entre pares de rasgos: qué porcentaje de gente está en el cruce equivocado."""
    dif = p.sub(q, fill_value=0).abs()
    return float(dif.groupby(level=[0, 1]).sum().mean() / 2)


def metodo_actual(b: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """La lógica de poblacion() + agregar_capas(), con los totales de la EPH de construcción en lugar del Censo."""
    w = b.PONDERA.to_numpy(float)
    prom = lambda m, f=slice(None): np.average(np.asarray(m)[f], weights=w[f])  # noqa: E731
    pe = np.array([prom(b.edad == e) for e in EDADES])
    ps = prom(b.educ == "superior")
    t = ipf(SEMILLA_EDAD_EDUC, pe, np.array([1 - ps, ps]))
    k = rng.choice(6, n, p=t.ravel())
    ocup = b.situacion.isin(["registrado", "informal"]).to_numpy()
    d = pd.DataFrame({"edad": np.array(EDADES)[k // 2], "educ": np.array(["hasta_secundario", "superior"])[k % 2]})
    d["sexo"] = np.where(rng.random(n) < prom(b.sexo == "mujer"), "mujer", "varon")
    informal = rng.random(n) < prom(b.situacion == "informal", ocup)
    jub = (d.edad == "50+") & (rng.random(n) < min(1, 2 * prom(b.situacion == "jubilado")))
    d["situacion"] = np.where(jub, "jubilado", np.where(informal, "informal", "registrado"))
    d["cobertura"] = np.where(rng.random(n) < prom(b.cobertura == "sin"), "sin", "con")
    pr = np.array([prom(b.rama == r, ocup) for r in RAMAS])
    d["rama"] = np.where(jub, "no trabaja", rng.choice(RAMAS, n, p=pr / pr.sum()))
    return d


def rastrillar(d: pd.DataFrame, w0: np.ndarray, metas: list, iters: int = 200) -> np.ndarray:
    """Raking. metas: lista de (máscara del universo, categoría por fila, {categoría: proporción})."""
    w = w0.astype(float) / w0.sum()
    for _ in range(iters):
        for univ, cat, meta in metas:
            tot = w[univ].sum()
            fac = np.ones(len(w))
            for c, p in meta.items():
                m = univ & (cat == c)
                if w[m].sum() > 0:
                    fac[m] = p * tot / w[m].sum()
            w = w * fac
        w /= w.sum()
    return w


def ajustar_a_totales(fuente: pd.DataFrame, objetivo: pd.DataFrame) -> np.ndarray:
    todos = np.ones(len(fuente), bool)
    wo = objetivo.PONDERA.to_numpy(float)
    metas = []
    for r in RASGOS:
        t = (pd.Series(wo).groupby(objetivo[r].to_numpy()).sum() / wo.sum()).to_dict()
        t.update({c: 0.0 for c in set(fuente[r]) - set(t)})
        metas.append((todos, fuente[r].to_numpy(), t))
    return rastrillar(fuente, fuente.PONDERA.to_numpy(), metas)


def ajustar_a_censo(d: pd.DataFrame, c: pd.Series, ramas: pd.Series) -> np.ndarray:
    """Pesos de los donantes para que la población tenga los totales del Censo 2022 en el circuito.
    La informalidad y la desocupación quedan como en la EPH: el Censo las mide con otra pregunta y es de 2022."""
    todos = np.ones(len(d), bool)
    ocup = d.situacion.isin(["registrado", "informal"]).to_numpy()
    metas = [(todos, d.edad.to_numpy(), {e: c[f"p_{e}"] for e in EDADES}),
             (todos, d.educ.to_numpy(), {"superior": c.p_superior, "hasta_secundario": 1 - c.p_superior}),
             (todos, d.cobertura.to_numpy(), {"sin": c.sin_cobertura, "con": 1 - c.sin_cobertura}),
             (ocup, d.rama.to_numpy(), ramas.to_dict())]
    return rastrillar(d, d.PONDERA.to_numpy(), metas)


def logistica(X, y, w, l2):
    X1 = np.c_[np.ones(len(X)), X]
    b = np.zeros(X1.shape[1])
    R = np.eye(len(b)) * l2
    R[0, 0] = 0
    w = w / w.mean()
    for _ in range(30):
        p = 1 / (1 + np.exp(-X1 @ b))
        H = (X1 * (w * p * (1 - p))[:, None]).T @ X1 + R
        b += np.linalg.solve(H, X1.T @ (w * (y - p)) - R @ b)
    return b


def dummies(d, cols):
    return pd.get_dummies(d[cols].astype(str), drop_first=True).astype(float)


def valor_del_perfil(b: pd.DataFrame, e: pd.DataFrame, rng, reps: int) -> pd.DataFrame:
    """¿Conocer el perfil ayuda a saber qué hizo cada hogar de Río Cuarto en 2026? Logística en 2024-25, examen en 2026.
    Se informa cuánto baja el error cuadrático (Brier) respecto de decirles a todos el promedio local de 2024-25."""
    b, e = b[b.CH03 == 1].copy(), e[e.CH03 == 1].copy()
    juegos = {"sexo y edad": ["sexo", "edad"],
              "perfil completo": ["sexo", "edad", "educ", "situacion", "cobertura", "dec", "inquilino", "ninos", "tam"]}
    for d in (b, e):
        d["dec"] = pd.cut(d.decil, [0, 2, 4, 6, 8, 10]).astype(str)
        d["ninos"], d["tam"] = d.IX_MEN10 > 0, d.IX_TOT.clip(upper=5)
    filas = []
    for v, texto in PREGUNTAS.items():
        bb, ee = b[b[v].isin([1, 2])], e[e[v].isin([1, 2])]
        yb, ye = (bb[v] == 1).to_numpy(float), (ee[v] == 1).to_numpy(float)
        wb, we = bb.PONDERA.to_numpy(float), ee.PONDERA.to_numpy(float)
        base = (np.average(yb, weights=wb) - ye) ** 2
        viv = pd.factorize(ee.CODUSU)[0]
        for nombre, cols in juegos.items():
            Xb = dummies(bb, cols)
            Xe = dummies(ee, cols).reindex(columns=Xb.columns, fill_value=0)
            coef = logistica(Xb.to_numpy(), yb, wb, l2=5.0)
            err = (1 / (1 + np.exp(-np.c_[np.ones(len(Xe)), Xe.to_numpy()] @ coef)) - ye) ** 2
            mejora = lambda w: 100 * (1 - (w * err).sum() / (w * base).sum())  # noqa: E731
            bs = [mejora(we * np.bincount(rng.integers(0, viv.max() + 1, viv.max() + 1), minlength=viv.max() + 1)[viv])
                  for _ in range(reps)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            filas.append({"pregunta": texto, "hogares_examen": len(ee), "pct_real_2026": 100 * np.average(ye, weights=we),
                          "pct_2024_25": 100 * np.average(yb, weights=wb), "perfil": nombre,
                          "mejora_pct": mejora(we), "ic_lo": lo, "ic_hi": hi})
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bajar", action="store_true")
    ap.add_argument("--salida")
    ap.add_argument("--reps", type=int, default=300)
    args = ap.parse_args()
    if args.bajar:
        CARPETA.mkdir(parents=True, exist_ok=True)
        for a, t in CONSTRUCCION + EXAMEN:
            f = CARPETA / f"EPH_usu_{t}_Trim_{a}_txt.zip"
            if not f.exists():
                urllib.request.urlretrieve(URL + f.name, f)

    rng = np.random.default_rng(20261223)
    ex = pd.concat([cargar(*q) for q in EXAMEN], ignore_index=True)
    co = pd.concat([cargar(*q) for q in CONSTRUCCION], ignore_index=True)
    antes = len(co[co.AGLOMERADO == RIO_CUARTO])
    co = co[~co.CODUSU.isin(set(ex.CODUSU))].reset_index(drop=True)
    exr = ex[ex.AGLOMERADO == RIO_CUARTO].reset_index(drop=True)
    b = co[co.AGLOMERADO == RIO_CUARTO].reset_index(drop=True)
    cba = co[co.AGLOMERADO == GRAN_CORDOBA].reset_index(drop=True)
    print(f"Río Cuarto, 16 años o más: construcción {len(b)} de {antes} registros ({b.CODUSU.nunique()} viviendas), "
          f"examen {len(exr)} ({exr.CODUSU.nunique()} viviendas)")
    we = exr.PONDERA.to_numpy(float)
    print("Situación en el examen (%):", (100 * pd.Series(we).groupby(exr.situacion).sum() / we.sum()).round(1).to_dict())

    actual = metodo_actual(b, 200_000, rng)
    indep = pd.DataFrame({r: rng.choice(b[r], 200_000, p=b.PONDERA / b.PONDERA.sum()) for r in RASGOS})
    uno = np.ones(200_000)
    pobl = {
        "método actual (rasgos sorteados por separado)": (actual, uno),
        "por separado, pero con las 5 situaciones": (indep, uno),
        "donantes de los 31 aglomerados": (co, co.PONDERA.to_numpy(float)),
        "donantes de Gran Córdoba": (cba, cba.PONDERA.to_numpy(float)),
        "donantes de Gran Córdoba con totales de Río Cuarto": (cba, ajustar_a_totales(cba, b)),
        "donantes de Río Cuarto": (b, b.PONDERA.to_numpy(float)),
    }
    P = {k: conjuntas(*v) for k, v in pobl.items()}
    q = conjuntas(exr, we)
    viv = pd.factorize(exr.CODUSU)[0]
    m = viv.max() + 1
    boots = {k: [] for k in P}
    ruido = []
    for _ in range(args.reps):
        qb = conjuntas(exr, we * np.bincount(rng.integers(0, m, m), minlength=m)[viv])
        ruido.append(error(qb, q))
        for k in P:
            boots[k].append(error(P[k], qb))
    ref = np.array(boots["donantes de Río Cuarto"])
    filas = []
    for k in P:
        dif = np.percentile(np.array(boots[k]) - ref, [2.5, 97.5])
        filas.append({"poblacion": k, "error_pct": error(P[k], q), "dif_vs_rio_cuarto_lo": dif[0], "dif_vs_rio_cuarto_hi": dif[1]})
    tab = pd.DataFrame(filas).round(2)
    tab.to_csv(RAIZ / "data/contraste/perfiles_eph_poblacion.csv", index=False)
    print(tab.to_string(index=False), f"\nRuido muestral del examen: {np.mean(ruido):.2f}")
    for k in list(P)[:1] + list(P)[-1:]:
        dif = pd.DataFrame({"modelo": P[k], "real": q}).fillna(0)
        dif["dif"] = dif.modelo - dif.real
        print("\nPeores cruces,", k)
        print(dif.reindex(dif.dif.abs().sort_values(ascending=False).index).head(8).round(1).to_string())

    val = valor_del_perfil(b, exr, rng, args.reps).round(1)
    val.to_csv(RAIZ / "data/contraste/perfiles_eph_consumo.csv", index=False)
    print("\n" + val.to_string(index=False))

    if args.salida:
        censo = pd.read_csv(RAIZ / "data/censo_circuitos_rio_cuarto.csv", dtype={"circuito": str}).set_index("circuito")
        ramas = pd.read_csv(RAIZ / "data/censo_ramas_rio_cuarto.csv", dtype={"circuito": str}).set_index("circuito")
        don = pd.concat([b, exr], ignore_index=True)  # ya medido, el uso final aprovecha también 2026
        n = (1000 * censo.poblacion[CIUDAD] / censo.poblacion[CIUDAD].sum()).round().astype(int)
        n.iloc[-1] += 1000 - n.sum()
        partes = []
        for c in CIUDAD:
            w = ajustar_a_censo(don, censo.loc[c], ramas.loc[c])
            s = don.iloc[rng.choice(len(don), n[c], p=w)].assign(circuito=c)
            fit = np.average(don.educ == "superior", weights=w), np.average(don.cobertura == "sin", weights=w)
            print(f"circuito {c}: {n[c]} agentes, donantes efectivos {1 / (w**2).sum():.0f}, "
                  f"superior {fit[0]:.3f} (censo {censo.p_superior[c]}), sin cobertura {fit[1]:.3f} (censo {censo.sin_cobertura[c]})")
            partes.append(s)
        s = pd.concat(partes, ignore_index=True)
        s["agente"] = [f"rc-{i:04d}" for i in range(len(s))]
        s = s.rename(columns={"CH06": "edad_anios", "decil": "decil_ingreso", "IX_TOT": "personas_hogar", "IX_MEN10": "menores_10"})
        cols = ["agente", "circuito", "sexo", "edad_anios", *RASGOS[2:], "decil_ingreso", "inquilino", "personas_hogar", "menores_10"]
        s[cols].to_csv(args.salida, index=False)
        print(s[cols].head(5).to_string())


if __name__ == "__main__":
    main()
