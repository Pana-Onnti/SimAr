"""Rol económico de los agentes y muestra de empresas de Río Cuarto, con datos públicos y sin llamar a la API.

1) A cada agente ocupado de la ciudad le copia el rol (patrón, cuenta propia, asalariado), el tamaño del lugar donde
   trabaja y el ingreso laboral de una persona anónima de la EPH de Río Cuarto parecida (3T 2025 a 2T 2026).
2) Del padrón de establecimientos productivos (CEP XXI, 2022) toma las empresas de la ciudad con al menos un empleado
   registrado, las agrupa por rubro y tamaño, y sortea las que se entrevistan. No guarda identificadores ni ubicación.

    python scripts/roles_economicos.py --agentes agentes_ciudad_1000.csv --salida-agentes roles.csv

Crudos en data/raw/: EPH_usu_{t}_Trim_{año}_txt.zip (INDEC, carpeta eph/), establecimientos.csv y actividades.csv
(cdn.produccion.gob.ar/cdn-cep/establecimientos-productivos/).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from preparar_contraste_eph import leer  # noqa: E402

TRIMESTRES = [(2025, 3), (2025, 4), (2026, 1), (2026, 2)]
RIO_CUARTO, DEPARTAMENTO = 36, 14098
CAJA = {"lat": (-33.17, -33.07), "lon": (-64.42, -64.28)}  # ciudad de Río Cuarto, rectángulo aproximado
ROL = {1: "patrón", 2: "cuenta propia", 3: "asalariado", 4: "familiar sin sueldo"}
GENTE = {1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6 a 10", 7: "11 a 25", 8: "26 a 40", 9: "41 a 100", 10: "101 a 200",
         11: "201 a 500", 12: "más de 500"}
TAMANIOS = ["a. 1-9", "b. 10-49", "c. 50-199", "d. 200-499"]
# Sin servicios públicos, consorcios, asociaciones, sindicatos, bancos ni Estado: no son empresas que contraten como tales
EXCLUIDAS = ("35", "36", "64", "84", "94", "97", "99")


def rama(cod) -> str:
    d = int(cod) if cod < 100 else int(cod) // 100
    for hasta, nombre in [(3, "agro"), (39, "industria"), (40, "construccion"), (48, "comercio"), (53, "transporte"),
                          (56, "comercio"), (82, "servicios"), (84, "estado"), (88, "educacion_salud"),
                          (96, "servicios"), (98, "domestico")]:
        if d <= hasta:
            return nombre
    return "servicios"


def ocupados() -> pd.DataFrame:
    import zipfile
    partes = []
    for anio, t in TRIMESTRES:
        z = zipfile.ZipFile(RAIZ / f"data/raw/eph/EPH_usu_{t}_Trim_{anio}_txt.zip")
        partes.append(leer(z, "individual", ["CODUSU", "AGLOMERADO", "PONDERA", "CH04", "CH06", "NIVEL_ED", "ESTADO", "CAT_OCUP", "EMPLEO",
                                             "PP04B_COD", "PP04C", "P21"]))
    d = pd.concat(partes)
    d = d[(d.AGLOMERADO == RIO_CUARTO) & (d.ESTADO == 1) & d.CAT_OCUP.isin(ROL)].copy()
    d["rol"] = d.CAT_OCUP.map(ROL)
    d["sexo"] = np.where(d.CH04 == 2, "mujer", "varon")
    d["edad"] = pd.cut(d.CH06, [0, 29, 49, 130], labels=["16-29", "30-49", "50+"]).astype(str)
    d["situacion"] = np.where(d.EMPLEO == 1, "registrado", "informal")
    d["rama"] = d.PP04B_COD.map(lambda c: "sin dato" if pd.isna(c) else rama(c))
    d["gente"] = d.PP04C.map(GENTE)
    d["ingreso_laboral"] = d.P21.where(d.P21 > 0)
    return d


def asignar_roles(a: pd.DataFrame, d: pd.DataFrame, rng) -> pd.DataFrame:
    a = a.copy()
    a["edad"] = pd.cut(a.edad_anios, [0, 29, 49, 130], labels=["16-29", "30-49", "50+"]).astype(str)
    niveles = [["situacion", "rama", "sexo", "edad"], ["situacion", "rama", "sexo"], ["situacion", "rama"], ["situacion"]]
    grupos = [{k: g for k, g in d.groupby(n)} for n in niveles]
    filas = []
    for r in a.to_dict("records"):
        if r["situacion"] not in ("registrado", "informal"):
            filas.append({"rol": "no trabaja"})
            continue
        for n, g in zip(niveles, grupos):
            c = g.get(tuple(r[x] for x in n))
            if c is not None and c.CODUSU.nunique() >= 5:
                break
        x = c.iloc[rng.choice(len(c), p=c.PONDERA / c.PONDERA.sum())]
        filas.append({"rol": x.rol, "gente_en_el_trabajo": x.gente, "ingreso_laboral": x.ingreso_laboral})
    return pd.concat([a.drop(columns="edad"), pd.DataFrame(filas, index=a.index)], axis=1)


def vertical(c: str) -> str:
    d = c[:2]
    if c == "692000":
        return "estudio contable"
    if d in ("01", "02", "03"):
        return "agro y contratistas rurales"
    if d in ("86", "75"):
        return "salud y veterinaria"
    if d in ("55", "56", "90", "93"):
        return "gastronomía, hoteles y eventos"
    return {"46": "mayorista y distribución", "45": "comercio minorista y autos", "47": "comercio minorista y autos",
            "41": "construcción", "42": "construcción", "43": "construcción", "49": "transporte y logística",
            "52": "transporte y logística"}.get(d, "industria" if "10" <= d <= "33" else "otros servicios")


def empresas() -> pd.DataFrame:
    e = pd.read_csv(RAIZ / "data/raw/establecimientos.csv", dtype={"clae6": str})
    e = e[(e.in_departamentos == DEPARTAMENTO) & (e.anio == e.anio.max())
          & e.lat.between(*CAJA["lat"]) & e.lon.between(*CAJA["lon"])].copy()
    act = pd.read_csv(RAIZ / "data/raw/actividades.csv", dtype={"clae6": str})
    act["clae6"] = act.clae6.str.zfill(6)
    e["clae6"] = e.clae6.str.zfill(6)
    e = e[~e.clae6.str[:2].isin(EXCLUIDAS)]
    e["rango"] = e.empleo.map(TAMANIOS.index)
    e = e.sort_values("rango", ascending=False).groupby("cuit").agg(
        clae6=("clae6", "first"), rango=("rango", "first"), locales=("sucursal", "size")).reset_index(drop=True)
    e["tamanio"] = e.rango.map(lambda i: TAMANIOS[i][3:])
    e["vertical"] = e.clae6.map(vertical)
    return e.merge(act.drop_duplicates("clae6")[["clae6", "clae6_desc"]], on="clae6", how="left")


def duenio(r: pd.Series) -> dict:
    nivel = {1: "primaria incompleta", 2: "primaria completa", 3: "secundaria incompleta", 4: "secundaria completa",
             5: "terciario o universitario sin terminar", 6: "terciario o universitario completo"}
    return {"duenio_sexo": r.sexo, "duenio_edad": int(r.CH06 // 10 * 10), "duenio_estudios": nivel.get(r.NIVEL_ED, "sin instrucción")}


OFICIOS = {"construccion": "albañilería, instalaciones y refacciones por cuenta propia", "comercio": "comercio propio sin empleados",
           "transporte": "fletes y transporte con vehículo propio", "servicios": "servicios por cuenta propia",
           "agro": "trabajos rurales por cuenta propia"}
RAMA_VERTICAL = {"agro y contratistas rurales": "agro", "comercio minorista y autos": "comercio", "construcción": "construccion",
                 "industria": "industria", "mayorista y distribución": "comercio", "transporte y logística": "transporte",
                 "gastronomía, hoteles y eventos": "comercio", "salud y veterinaria": "educacion_salud"}


def agregar_duenios(s: pd.DataFrame, d: pd.DataFrame, rng) -> pd.DataFrame:
    """Dueño o dueña: rasgos de un patrón de la EPH de la misma rama. Suma contratistas y cuentapropistas sin empleados."""
    sortear = lambda c: c.iloc[rng.choice(len(c), p=c.PONDERA / c.PONDERA.sum())]  # noqa: E731
    pat = d[d.rol == "patrón"]
    filas = []
    for v in s.vertical:
        c = pat[pat.rama == RAMA_VERTICAL.get(v, "servicios")]
        filas.append(duenio(sortear(c if len(c) >= 5 else pat)))
    s = pd.concat([s, pd.DataFrame(filas)], axis=1)
    cp = [{"empresa": f"c{i:02d}", "locales": 1, "tamanio": "0", "vertical": "contratista o cuentapropista", "clae6_desc": txt,
           "grande": False, "sistema": "planillas" if i % 2 else "sistema",
           **duenio(sortear(d[(d.rol == "cuenta propia") & (d.rama == r)]))} for i, (r, txt) in enumerate(OFICIOS.items())]
    return pd.concat([s, pd.DataFrame(cp)], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agentes")
    ap.add_argument("--salida-agentes")
    args = ap.parse_args()
    rng = np.random.default_rng(27)
    d = ocupados()
    print("EPH Río Cuarto, ocupados (%):", (d.groupby("rol").PONDERA.sum() / d.PONDERA.sum() * 100).round(1).to_dict())
    if args.agentes:
        r = asignar_roles(pd.read_csv(args.agentes), d, rng)
        t = r[r.rol != "no trabaja"].rol.value_counts(normalize=True) * 100
        print("Agentes ocupados (%):", t.round(1).to_dict())
        if args.salida_agentes:
            r.to_csv(args.salida_agentes, index=False)
    e = empresas()
    print(f"{len(e)} empresas con empleados registrados en la ciudad (2022)")
    print(pd.crosstab(e.vertical, e.tamanio, margins=True).to_string())
    # Entrevistadas: 4 por vertical, la mitad con menos de 10 empleados y la mitad con 10 o más
    s = pd.concat([g.sample(2, random_state=27) for _, g in e.assign(grande=e.rango > 0).groupby(["vertical", "grande"]) if len(g) >= 2])
    s = s.drop(columns=["rango", "clae6"]).reset_index(drop=True)
    s.insert(0, "empresa", [f"e{i:02d}" for i in range(len(s))])
    # Si usa sistema de gestión no sale de ningún dato: se reparte mitad y mitad dentro de cada par, y se informa aparte
    s["sistema"] = np.where(np.arange(len(s)) % 2 == 0, "sistema", "planillas")
    s["locales"] = s.locales.clip(upper=3)
    s = agregar_duenios(s, d, rng)
    s.to_csv(RAIZ / "data/economia/empresas_entrevistadas.csv", index=False)
    print(s.to_string(max_colwidth=60))


if __name__ == "__main__":
    main()
