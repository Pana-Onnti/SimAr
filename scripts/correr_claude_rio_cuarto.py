"""Primera corrida real de SimAR: agentes con Claude sobre el Censo 2022 de Río Cuarto,
evaluados contra la DINE 2023 en el mismo test congelado que las líneas de base.

    export ANTHROPIC_API_KEY=...   # o `ant auth login`
    python scripts/correr_claude_rio_cuarto.py --variantes 2 --por-celda 2
    python scripts/correr_claude_rio_cuarto.py --eleccion 2025 --modelo claude-opus-4-6   # sin contaminación

Las respuestas se guardan en data/respuestas_claude.jsonl (se puede cortar y retomar).
OJO contaminación: el modelo probablemente vio los resultados de 2023. Este backtest
es un chequeo de la tubería con datos reales, no una prueba de capacidad predictiva.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from simar.evaluacion import split_test  # noqa: E402
from simar.poblacion import SEMILLA_EDAD_EDUC, ipf  # noqa: E402

sys.path.insert(0, str(RAIZ / "scripts"))
from backtest_dine import B19, B23, shares  # noqa: E402

B25 = {"ALIANZA LA LIBERTAD AVANZA": "LLA", "ALIANZA PROVINCIAS UNIDAS": "PU",
       "DEFENDAMOS CÓRDOBA": "DC", "ALIANZA FUERZA PATRIA": "FP"}
CIUDAD = {"165", "186", "188"}
EDADES = {"16-29": "entre 16 y 29 años", "30-49": "entre 30 y 49 años", "50+": "50 años o más"}

# Ciego de partidos: plataformas sin nombres de partidos ni candidatos.
OPCIONES_2023 = {
    "A": "Un economista que nunca gobernó, se presenta contra 'la casta' política, propone dolarizar, "
         "cerrar el Banco Central y recortar fuerte el gasto público.",
    "B": "El gobernador actual de la provincia de Córdoba, propone un camino intermedio, federal y "
         "productivo, con eje en el interior y el campo.",
    "C": "La oposición tradicional de centroderecha: orden, seguridad y bajar el gasto con un "
         "equipo con experiencia de gobierno.",
    "D": "El ministro de Economía del gobierno nacional actual: continuidad, Estado presente, "
         "subsidios y defensa del empleo y los derechos sociales.",
    "E": "Izquierda u otra opción minoritaria.",
}
OPCIONES_2025 = {
    "A": "La lista del gobierno nacional actual, que bajó la inflación con un ajuste fuerte del gasto, "
         "desregulación y apertura; pide apoyo en el Congreso para seguir con las reformas.",
    "B": "La lista del peronismo cordobés y el exgobernador de la provincia, aliado con otros gobernadores: "
         "un camino del medio, federal y productivo, ni ajuste salvaje ni vuelta al pasado.",
    "C": "Una lista peronista cordobesa crítica del ajuste, con dirigentes de tradición en el peronismo "
         "provincial, que defiende jubilados, salud y educación pública.",
    "D": "La oposición peronista nacional alineada con el gobierno anterior, de confrontación abierta con "
         "el gobierno actual.",
    "E": "Radicales, libertarios disidentes, izquierda u otra opción minoritaria.",
}
# v2 (2026-12-16): C y D describían listas genéricas y atractivas, y SimAR las sobreestimaba. Se reescriben con hechos
# públicos previos a la elección (origen y peso histórico en Córdoba), sin mirar el test.
OPCIONES_2025_V2 = dict(OPCIONES_2025,
    C="Una lista nueva y chica, armada por una dirigente que se fue del peronismo cordobés oficial tras una pelea "
      "interna; tiene poca estructura en la provincia, critica el ajuste y defiende jubilados, salud y educación pública.",
    D="El kirchnerismo en Córdoba, alineado con el gobierno nacional anterior y de confrontación abierta con el actual. "
      "En Córdoba es históricamente minoritario: en la primera vuelta de 2023 el peronismo nacional sacó alrededor "
      "del 13% en la provincia.")

# v3 (2026-12-17): puente de continuidad. El diagnóstico en train mostró que los votantes 2023 del gobernador se
# reparten (50% a B) cuando en la realidad fueron muy leales (~90%). Hecho público previo a la elección: la lista B
# la encabeza el mismo exgobernador por el que votaron en 2023. Sigue sin nombres.
OPCIONES_2025_V3 = dict(OPCIONES_2025_V2,
    B="La lista encabezada por el mismo exgobernador de Córdoba que fue candidato a presidente en 2023, con el "
      "peronismo cordobés y aliado con otros gobernadores: un camino del medio, federal y productivo, ni ajuste "
      "salvaje ni vuelta al pasado.")

# Con nombres reales (2026-12-17). Opus 4.6 (corte ago-2025) conoce a los candidatos pero no el resultado.
# Listas y cabezas según el cierre de listas del 17/08/2025 (ver docs/fichas_listas_2025.md).
OPCIONES_2025_NOMBRES = {
    "A": "La Libertad Avanza, el partido del presidente Javier Milei. Encabeza Gonzalo Roca.",
    "B": "Provincias Unidas, encabezada por Juan Schiaretti, exgobernador de Córdoba y candidato a presidente en 2023, "
         "con el peronismo cordobés del gobernador Martín Llaryora y aliado con otros gobernadores.",
    "C": "Defendamos Córdoba, la lista de Natalia de la Sota, que se fue del peronismo cordobés oficial.",
    "D": "Fuerza Patria, el kirchnerismo en Córdoba. Encabeza Pablo Carro.",
    "E": "Otra lista: los radicales de Ramón Mestre, el PRO de Oscar Agost Carreño (que compite separado de LLA), "
         "Encuentro por la República, el Frente de Izquierda, libertarios disidentes u otras.",
}
# Fichas de identidad: quién es, cómo se presenta y cómo la ven sus votantes y sus críticos. Todo de fuentes
# previas a la veda (detalle y enlaces en docs/fichas_listas_2025.md).
FICHAS_2025 = {
    "A": "La Libertad Avanza, el partido del presidente Javier Milei. Encabeza Gonzalo Roca, sin trayectoria "
         "en cargos públicos; la campaña dice \"Roca es Milei\" y \"La Libertad Avanza o Argentina retrocede\". "
         "Sus votantes la ven como el gobierno que bajó la inflación, puso orden y enfrenta al kirchnerismo y a la casta. "
         "Sus críticos hablan de ajuste a jubilados y universidades, improvisación y del escándalo de los audios de "
         "coimas en la agencia de discapacidad.",
    "B": "Provincias Unidas. Encabeza Juan Schiaretti, exgobernador de Córdoba y candidato a presidente en 2023, con el "
         "peronismo cordobés del gobernador Martín Llaryora y gobernadores de otros partidos. Se presenta como "
         "\"oposición no salvaje\": acepta el equilibrio fiscal pero \"no a los hachazos\", y defiende el interior, el "
         "campo y la producción. Sus votantes la ven como la gestión cordobesa, seria y federal, lejos del kirchnerismo. "
         "Sus críticos la ven tibia y ambigua: acompañó leyes de Milei y se dice opositora.",
    "C": "Defendamos Córdoba. Encabeza Natalia de la Sota, hija del exgobernador José Manuel de la Sota, que se fue del "
         "peronismo cordobés oficial. Su eje es decir basta al ajuste de Milei, que castiga a la clase media, "
         "diferenciándose también del kirchnerismo. Sus votantes valoran que votó en contra de las leyes de Milei. Sus "
         "críticos dicen que divide al peronismo y que es una lista chica, sin estructura.",
    "D": "Fuerza Patria, el kirchnerismo en Córdoba, alineado con Cristina Fernández de Kirchner. Encabeza Pablo Carro. "
         "Se presenta como el freno nacional a Milei. Sus votantes lo ven como la defensa de los derechos y del Estado "
         "presente. Sus críticos, muchos en Córdoba, lo asocian al gobierno anterior, la inflación y el centralismo "
         "porteño. En la primera vuelta de 2023 el peronismo nacional sacó alrededor del 13% en la provincia.",
    "E": OPCIONES_2025_NOMBRES["E"],
}
VOTO_2023_NOMBRES = {"LLA": "a Javier Milei", "HNP": "a Juan Schiaretti, entonces gobernador de Córdoba",
                     "JxC": "a Patricia Bullrich (Juntos por el Cambio)", "UxP": "a Sergio Massa (Unión por la Patria)",
                     "Otros": "a Myriam Bregman (izquierda) u otra opción minoritaria"}
CONTEXTO_CAMPANA_2025_NOMBRES = (
    "Contexto de la campaña, tal como se conocía antes de votar: en septiembre, en la elección de la provincia de "
    "Buenos Aires, el peronismo de Axel Kicillof le ganó a La Libertad Avanza por más de 13 puntos. Después hubo "
    "nervios en los mercados y presión sobre el dólar, y el gobierno de Donald Trump anunció un fuerte apoyo "
    "financiero a la Argentina, dejando entender que dependía de que Milei siguiera. La campaña quedó polarizada: "
    "el oficialismo la planteó como seguir con el cambio o volver al pasado; la oposición, como un freno al ajuste."
)

VARIANTES_2025 = [
    "Es octubre de 2025 en Argentina y se eligen diputados nacionales. La inflación bajó mucho respecto "
    "de 2023, pero hay ajuste y la actividad está despareja. Sos {bio}\n\nOpciones en Córdoba:\n{ops}\n\n"
    "Pensá como esta persona, con sus intereses y su entorno. Devolvé la probabilidad de que vote cada "
    "opción (suman 1).",
    "Imaginá a {bio} Es la elección legislativa de octubre de 2025: la inflación bajó, pero muchos sienten "
    "el ajuste en el bolsillo.\n\nListas a diputados en Córdoba:\n{ops}\n\n¿Con qué probabilidad vota cada "
    "una? Las probabilidades suman 1.",
]
# Variante "swing": el agente parte de su voto 2023 y solo decide si algo lo hizo cambiar.
VARIANTES_SWING_2025 = [
    "Es octubre de 2025 en Argentina y se eligen diputados nacionales. La inflación bajó mucho respecto "
    "de 2023, pero hay ajuste y la actividad está despareja. Sos {bio}\n\nOpciones en Córdoba:\n{ops}\n\n"
    "Partí de tu voto de 2023: la mayoría de la gente sigue votando en la misma línea que la vez anterior. "
    "Primero identificá qué opción de hoy es la continuidad más natural de ese voto. Después pensá si algo "
    "concreto de estos dos años, en tu vida o en tu entorno, te haría cambiar, y a cuál. Devolvé la "
    "probabilidad de que vote cada opción (suman 1).",
]

# Contexto de campaña: solo hechos públicos antes de la veda del 26/10/2025, contados sin nombres y con las dos lecturas.
CONTEXTO_CAMPANA_2025 = (
    "Contexto de la campaña, tal como se conocía antes de votar: en septiembre, en la elección de la provincia de "
    "Buenos Aires, el peronismo le ganó al gobierno nacional por más de 13 puntos. Después hubo nervios en los "
    "mercados y presión sobre el dólar, y el gobierno de Estados Unidos anunció un fuerte apoyo financiero a la "
    "Argentina, dejando entender que dependía de que el rumbo económico siguiera. La campaña quedó muy polarizada: "
    "para muchos la elección era un sí o un no al gobierno nacional. El oficialismo la planteó como seguir con el "
    "cambio o volver al pasado; la oposición peronista, como un freno al ajuste. Las listas del medio quedaron "
    "apretadas entre los dos polos."
)

ELECCIONES = {
    "2023": {"cols": ["LLA", "HNP", "JxC", "UxP", "Otros"], "opciones": OPCIONES_2023,
             "archivo": "data/dine_rio_cuarto_2023.csv", "mapa": B23,
             "anterior": ("data/dine_rio_cuarto_2019.csv", B19)},
    "2025": {"cols": ["LLA", "PU", "DC", "FP", "Otros"], "opciones": OPCIONES_2025,
             "archivo": "data/dine_rio_cuarto_2025_diputados.csv", "mapa": B25,
             "anterior": ("data/dine_rio_cuarto_2023.csv", B23)},
}

VARIANTES_2023 = [
    "Es octubre de 2023 en Argentina, la inflación anual supera el 100% y hay elección presidencial. "
    "Sos {bio}\n\nOpciones:\n{ops}\n\nPensá como esta persona, con sus intereses y su entorno. "
    "Devolvé la probabilidad de que vote cada opción (suman 1).",
    "Imaginá a {bio} Es la primera vuelta presidencial de octubre de 2023, con inflación de tres "
    "dígitos y salarios que no alcanzan.\n\nPropuestas:\n{ops}\n\n¿Con qué probabilidad vota cada una? "
    "Las probabilidades suman 1.",
]
ELECCIONES["2023"]["variantes"] = VARIANTES_2023
ELECCIONES["2025"]["variantes"] = VARIANTES_2025
ESQUEMA = {
    "type": "json_schema",
    "schema": {"type": "object", "properties": {k: {"type": "number"} for k in "ABCDE"},
               "required": list("ABCDE"), "additionalProperties": False},
}


# Voto único (2026-12-17): el agente elige una sola opción en vez de repartir probabilidades. Se guarda como p one-hot.
ESQUEMA_VOTO = {
    "type": "json_schema",
    "schema": {"type": "object", "properties": {"voto": {"type": "string", "enum": list("ABCDE")}},
               "required": ["voto"], "additionalProperties": False},
}


# Emociones primero (2026-12-22, idea de Onnti): el voto es más emocional que razonado, y las razones que da la gente
# muchas veces se arman después (Nisbett y Wilson 1977; Haidt). El agente dice qué siente por cada opción y vota sin
# justificar. Las emociones salen solo de su perfil; no se guardan, solo el voto.
EMOCIONES = ["esperanza", "bronca", "miedo", "rechazo"]
ESQUEMA_EMO = {
    "type": "json_schema",
    "schema": {"type": "object", "properties": {
        "emociones": {"type": "object", "properties": {
            k: {"type": "object", "properties": {e: {"type": "integer", "enum": [0, 1, 2, 3]} for e in EMOCIONES},
                "required": EMOCIONES, "additionalProperties": False} for k in "ABCDE"},
            "required": list("ABCDE"), "additionalProperties": False},
        **{k: {"type": "number"} for k in "ABCDE"}},
        "required": ["emociones"] + list("ABCDE"), "additionalProperties": False},
}


def leer_p(texto: str) -> dict:
    d = json.loads(texto)
    if "emociones" in d:
        return {k: d[k] for k in "ABCDE"}
    if "voto" in d:
        return {k: float(k == d["voto"]) for k in "ABCDE"}
    return d


# Sub-identidad saliente (2026-12-17): la simpatía partidaria del donante LAPOP ya estaba en la biografía pero no movía
# nada (UCR y PRO respondían igual). Acá va al principio y con fuerza, más el voto en el balotaje 2023.
IDENTIDAD_SALIENTE = {1708: "Ante todo sos radical: te sentís parte de la UCR de toda la vida.",
                      1709: "Ante todo te identificás con el PRO.",
                      1707: "Ante todo te identificás con Juntos por el Cambio.",
                      1710: "Ante todo te identificás con la Coalición Cívica.",
                      1701: "Ante todo te identificás con el kirchnerismo.", 1705: "Ante todo te identificás con el kirchnerismo.",
                      1702: "Ante todo sos peronista, pero no kirchnerista.", 1703: "Ante todo sos peronista, pero no kirchnerista.",
                      1706: "Ante todo sos peronista, pero no kirchnerista.",
                      1712: "Ante todo te identificás con Milei.", 1713: "Ante todo te identificás con la izquierda."}


# Con esfuerzo alto el modelo piensa más antes de contestar: hace falta más techo de tokens (el pensamiento cuenta).
MAX_TOKENS = {"low": 4000, "medium": 16000, "high": 16000, "max": 32000}
SALIDA_SUPUESTA = {"low": 45, "medium": 1500, "high": 3000, "max": 6000}  # tokens de salida por llamada si no hay medición
PRECIOS = {"claude-opus-5-5": (4e-6, 20e-6), "claude-opus-4-6": (5e-6, 25e-6), "claude-sonnet-5-5": (2e-6, 10e-6)}


RAMAS = {"agro": "el campo (agricultura o ganadería)", "industria": "la industria", "construccion": "la construcción",
         "comercio": "el comercio o la gastronomía", "transporte": "el transporte o la logística",
         "estado": "la administración pública", "educacion_salud": "la educación o la salud",
         "servicios": "servicios profesionales o financieros", "domestico": "el servicio doméstico o changas en hogares"}
VOTO_2023 = {"LLA": "al economista outsider anti-casta que terminó ganando la presidencia",
             "HNP": "al entonces gobernador de Córdoba", "JxC": "a la candidata de la oposición de centroderecha",
             "UxP": "al ministro de Economía del gobierno peronista de ese momento",
             "Otros": "a la izquierda u otra opción minoritaria"}


def agregar_capas(agentes: pd.DataFrame, previa: pd.DataFrame, ramas: pd.DataFrame, semilla: int = 1,
                  minimo: float = 0.0):
    """Capa 1 (ancla): cada agente se abre en una copia por voto 2023, pesada por el resultado real
    del circuito. Capa 2 (economía): rama de actividad sorteada según el censo del circuito."""
    rng = np.random.default_rng(semilla)
    filas = []
    for a in agentes.to_dict("records"):
        fila = previa.loc[a["circuito"]]
        fila = fila[fila > minimo] / fila[fila > minimo].sum()  # copias chicas se omiten y se repesa
        for bloque, share in fila.items():
            b = dict(a, agente=f"{a['agente']}-{bloque}", voto_previo=bloque, peso=a["peso"] * share)
            if not b["jubilado"]:
                pr = ramas.loc[a["circuito"]]
                b["rama"] = rng.choice(pr.index, p=pr.to_numpy() / pr.sum())
            filas.append(b)
    return pd.DataFrame(filas)


RANGOS = {"16-29": (16, 29), "30-49": (30, 49), "50+": (50, 99)}


def agregar_sexo_edad(agentes: pd.DataFrame, se: pd.DataFrame) -> pd.DataFrame:
    """Sexo según la proporción de mujeres del circuito y edad concreta según su pirámide quinquenal (Censo 2022).
    Sorteo por hash del id del agente: reproducible y el mismo agente siempre recibe lo mismo."""
    import hashlib
    def u(clave, a):
        return int(hashlib.sha256(f"simar-{clave}-v1:{a}".encode()).hexdigest()[:8], 16) / 16**8
    sexos, anios = [], []
    for a in agentes.to_dict("records"):
        c = se.loc[a["circuito"]]
        sexos.append("mujer" if u("sexo", a["agente"]) < c["p_mujer"] else "varon")
        lo, hi = RANGOS[a["edad"]]
        pesos = {e: c.get(f"n_{e // 5 * 5:02d} A {e // 5 * 5 + 4:02d}", 0) / 5 for e in range(lo, hi + 1)}
        tot = sum(pesos.values())
        acum, x = 0.0, u("edad", a["agente"]) * tot
        for e, w in pesos.items():
            acum += w
            if acum >= x:
                break
        anios.append(e)
    return agentes.assign(sexo=sexos, edad_anios=anios)


def agregar_eph(agentes: pd.DataFrame, censo: pd.DataFrame, ramas: pd.DataFrame, seccion: dict | None) -> pd.DataFrame:
    """Reemplaza los rasgos sorteados por separado por el perfil completo de una persona anónima de la EPH.
    Donantes: Gran Córdoba para la capital y Río Cuarto para el resto de la provincia, 3T 2024 a 2T 2025 (antes de la
    elección de 2025), de 18 años o más (ya podían votar en 2023). El donante respeta la edad y el estudio del agente y se
    sortea por hash con los pesos que ajustan la muestra al Censo 2022 del circuito. No cambia voto 2023 ni valores LAPOP."""
    import hashlib

    from perfiles_eph import GRAN_CORDOBA, RIO_CUARTO, ajustar_a_censo, cargar
    d = pd.concat([cargar(*q) for q in ((2024, 3), (2024, 4), (2025, 1), (2025, 2))], ignore_index=True)
    d = d[d.CH06 >= 18]
    pools = {g: d[d.AGLOMERADO == g].reset_index(drop=True) for g in (GRAN_CORDOBA, RIO_CUARTO)}
    pesos, filas = {}, []
    for a in agentes.to_dict("records"):
        c = a["circuito"]
        capital = seccion is not None and str(seccion.get(c, "")).upper() == "CAPITAL"
        pool = pools[GRAN_CORDOBA if capital else RIO_CUARTO]
        if c not in pesos:
            pesos[c] = ajustar_a_censo(pool, censo.loc[c], ramas.loc[c])
        w = pesos[c] * ((pool.edad == a["edad"]) & (pool.educ == a["educ"])).to_numpy()
        u = int(hashlib.sha256(f"simar-eph-v1:{a['agente']}".encode()).hexdigest()[:8], 16) / 16**8
        x = pool.iloc[min(int(np.searchsorted(np.cumsum(w), u * w.sum(), side="right")), len(pool) - 1)]
        filas.append({"sexo": x.sexo, "edad_anios": int(x.CH06), "rama": x.rama if x.rama in RAMAS else None,
                      "eph": {k: x[k] for k in ("NIVEL_ED", "CH10", "CAT_OCUP", "situacion", "cobertura", "decil", "inquilino",
                                                "IX_TOT", "IX_MEN10", "V13", "V14", "V15", "V16", "V17")},
                      # para encontrar a la misma persona un año antes (scripts/piloto_cambio.py); no va a la consigna ni se guarda
                      "eph_id": tuple(x[k] for k in ("anio", "trim", "CODUSU", "NRO_HOGAR", "COMPONENTE", "CH04", "CH06", "IPCF"))})
    return agentes.drop(columns=["rama"]).reset_index(drop=True).join(pd.DataFrame(filas))


def perfil_eph(e: dict) -> str:
    """Estudio, trabajo, salud, hogar y cómo llega a fin de mes, tal como lo respondió una persona de la EPH."""
    educ = {1: "No terminaste la primaria", 2: "Terminaste la primaria", 3: "Hiciste parte del secundario",
            4: "Terminaste el secundario", 5: "Hiciste parte de una carrera terciaria o universitaria",
            6: "Tenés un título terciario o universitario", 7: "No fuiste a la escuela"}[int(e["NIVEL_ED"])]
    if e["CH10"] == 1:
        educ += " y seguís estudiando"
    cuenta = {1: "sos dueño/a de un negocio con empleados", 2: "trabajás por tu cuenta",
              4: "trabajás en el negocio familiar"}.get(int(e["CAT_OCUP"]), "sos empleado/a")
    trabajo = {"registrado": f"{cuenta}, con aportes", "informal": f"{cuenta}, sin aportes",
               "jubilado": "cobrás una jubilación o pensión", "desocupado": "estás sin trabajo y buscando"}.get(
                   e["situacion"], "no trabajás ni buscás trabajo")
    salud = "no tenés obra social ni prepaga" if e["cobertura"] == "sin" else "tenés cobertura de salud"
    n, m = int(e["IX_TOT"]), int(e["IX_MEN10"])
    hogar = "Vivís solo/a" if n == 1 else f"Vivís con {n - 1} persona{'s' if n > 2 else ''} más"
    if m:
        hogar += f" ({m} {'es menor' if m == 1 else 'son menores'} de 10 años)"
    hogar += " en una vivienda alquilada" if e["inquilino"] else ""
    if e["decil"] == e["decil"]:
        nivel = "bajos" if e["decil"] <= 3 else "medios" if e["decil"] <= 7 else "altos"
        hogar += f", y los ingresos de tu hogar son {nivel} para el país"
    cosas = {"V13": "gastaron ahorros", "V14": "pidieron plata prestada a familiares o amigos",
             "V15": "pidieron un préstamo a un banco o financiera", "V16": "compraron en cuotas o al fiado",
             "V17": "vendieron pertenencias"}
    si = [t for k, t in cosas.items() if e[k] == 1]
    if si:
        mes = f" En los últimos meses, para mantenerse, en tu casa {', '.join(si[:-1]) + ' y ' if len(si) > 1 else ''}{si[-1]}."
    elif all(e[k] == 2 for k in cosas):
        mes = " En los últimos meses, en tu casa no hizo falta gastar ahorros, pedir prestado ni comprar en cuotas o al fiado."
    else:
        mes = ""
    return f"{educ}, {trabajo} y {salud}. {hogar}.{mes}"


def lugar(cid: str, c: pd.Series, seccion: dict | None) -> str:
    if seccion is None:  # departamento Río Cuarto
        return ("la ciudad de Río Cuarto" if cid in CIUDAD else
                "un pueblo rural del departamento Río Cuarto" if c["rural"] > 0.3 else
                "una localidad chica del departamento Río Cuarto, Córdoba")
    dep = str(seccion.get(cid, "")).title()
    if dep.upper() == "CAPITAL":
        return "la ciudad de Córdoba"
    if c["poblacion"] > 40_000:
        return f"una ciudad del departamento {dep}, provincia de Córdoba"
    if c["rural"] > 0.3:
        return f"una zona rural del departamento {dep}, provincia de Córdoba"
    return f"una localidad del departamento {dep}, provincia de Córdoba"


def poblacion(censo: pd.DataFrame, por_celda: int, semilla: int = 0, seccion: dict | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    filas = []
    for cid, c in censo.iterrows():
        t = ipf(SEMILLA_EDAD_EDUC, np.array([c["p_16-29"], c["p_30-49"], c["p_50+"]]),
                np.array([1 - c["p_superior"], c["p_superior"]]))
        for i, edad in enumerate(EDADES):
            for j, educ in enumerate(["hasta_secundario", "superior"]):
                for k in range(por_celda):
                    filas.append({
                        "agente": f"{cid}-{edad}-{educ}-{k}", "circuito": cid, "edad": edad, "educ": educ,
                        "informal": bool(rng.random() < c["informalidad"]),
                        "sin_cobertura": bool(rng.random() < c["sin_cobertura"]),
                        "jubilado": bool(edad == "50+" and rng.random() < min(1, c["jubilados"] * 2)),
                        "peso": t[i, j] * c["poblacion"] / por_celda,
                        "lugar": lugar(cid, c, seccion),
                        "nbi": c["nbi"], "desocupacion": c["desocupacion"],
                    })
    return pd.DataFrame(filas)


def biografia(a: dict) -> str:
    educ = "terminaste estudios terciarios o universitarios (o los estás cursando)" if a["educ"] == "superior" \
        else "estudiaste hasta el secundario como máximo"
    trabajo = "estás jubilado/a" if a["jubilado"] else \
        "trabajás en negro o por tu cuenta, sin aportes" if a["informal"] else "tenés un trabajo registrado"
    salud = "no tenés obra social ni prepaga" if a["sin_cobertura"] else "tenés obra social o prepaga"
    barrio = (f"En tu zona el {a['nbi']*100:.0f}% de los hogares tiene necesidades básicas insatisfechas "
              f"y la desocupación es del {a['desocupacion']*100:.0f}%.")
    quien = f"una persona de {EDADES[a['edad']]}"
    if isinstance(a.get("sexo"), str):  # capa sexo y edad concreta del censo
        quien = f"{'una mujer' if a['sexo'] == 'mujer' else 'un varón'} de {a['edad_anios']} años"
    texto = (f"{quien} que vive en {a['lugar']}. {educ.capitalize()}, {trabajo} "
             f"y {salud}. {barrio}")
    if isinstance(a.get("eph"), dict):  # perfil completo de una persona de la EPH en lugar de los rasgos sueltos
        texto = f"{quien} que vive en {a['lugar']}. {perfil_eph(a['eph'])} {barrio}"
    if a.get("saliente") is True:
        vb = a.get("lp_vb11")
        ident = IDENTIDAD_SALIENTE.get(int(vb) if vb == vb and vb is not None else -1,
                                       "No te identificás con ningún partido.")
        primera, resto = texto.split(". ", 1)
        texto = f"{primera}. {ident} {resto}"
    if isinstance(a.get("rama"), str):
        texto += f" Trabajás en {RAMAS[a['rama']]}."
    if isinstance(a.get("voto_previo"), str) and a.get("oculta_voto_previo") is not True:
        voto = (VOTO_2023_NOMBRES if a.get("con_nombres") is True else VOTO_2023)[a["voto_previo"]]
        texto += f" En la primera vuelta presidencial de 2023 votaste {voto}."
        if isinstance(a.get("balotaje"), str):
            texto += f" En el balotaje votaste {a['balotaje']}."
    if isinstance(a.get("lapop"), str):  # capa 3: encuestado real de LAPOP 2023
        from preparar_lapop import actitudes, valores
        r = {k[3:]: v for k, v in a.items() if k.startswith("lp_")}
        texto += valores(r) if a.get("lapop_modo") == "valores" else actitudes(r)
    return texto


def preguntar(cliente, a: dict, v: int, cfg: dict, modelo: str, esfuerzo: str = "low") -> dict:
    ops = "\n".join(f"{k}: {t}" for k, t in cfg["opciones"].items())
    pedido = dict(model=modelo, max_tokens=MAX_TOKENS[esfuerzo], output_config={"effort": esfuerzo, "format": cfg.get("esquema", ESQUEMA)},
                  messages=[{"role": "user", "content": cfg["variantes"][v].format(bio=biografia(a), ops=ops)}])
    if modelo in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"):
        r = cliente.beta.messages.create(**pedido, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    else:  # p. ej. claude-opus-4-6 (corte de entrenamiento ago-2025, anterior a la elección 2025)
        r = cliente.messages.create(**pedido, thinking={"type": "adaptive"})
    if r.stop_reason == "refusal":
        return {"agente": a["agente"], "variante": v, "error": "refusal"}
    if r.stop_reason == "max_tokens":
        return {"agente": a["agente"], "variante": v, "error": "max_tokens"}
    d = leer_p(next(b.text for b in r.content if b.type == "text"))
    return {"agente": a["agente"], "variante": v, "p": d, "modelo": r.model,
            "tokens_in": r.usage.input_tokens, "tokens_out": r.usage.output_tokens}


def _z(p):
    lp = np.log(p.clip(1e-4))
    return lp.sub(lp.mean(axis=1), axis=0)


def recalibrar(sim: pd.DataFrame, real: pd.DataFrame, train, modo: str = "afin") -> pd.DataFrame:
    """z_k = log p_k - media_j log p_j. modo: 'ninguno', 'sesgo' (z + b_k) o 'afin' (a_k z + b_k).
    Se estima solo con los circuitos de `train`."""
    if modo == "ninguno":
        return sim.copy()
    zs, zr = _z(sim), _z(real.loc[sim.index])
    out = zs.copy()
    for k in sim.columns:
        if modo == "sesgo":
            out[k] = zs[k] + (zr.loc[train, k] - zs.loc[train, k]).mean()
        else:
            X = np.column_stack([zs.loc[train, k], np.ones(len(train))])
            a, b = np.linalg.lstsq(X, zr.loc[train, k], rcond=None)[0]
            out[k] = a * zs[k] + b
    e = np.exp(out.sub(out.max(axis=1), axis=0))
    return e.div(e.sum(axis=1), axis=0)


def nivel_encuestas(s_prev: pd.DataFrame, votos_prev: pd.Series, prov_prev: dict) -> pd.Series:
    """Capa 3: nivel del departamento según el promedio de encuestas provinciales previas a la elección,
    ajustado por cuánto se apartó el departamento de la provincia en 2023 (todo información pre-elección)."""
    e = pd.read_csv(RAIZ / "data/encuestas_cordoba_2025.csv")
    cols = ["LLA", "PU", "DC", "FP", "Otros"]
    e[cols] = e[cols].apply(lambda c: c.fillna(c.mean()))
    prom = e[cols].div(e[cols].sum(axis=1), axis=0).mean()
    dep = s_prev.mul(votos_prev, axis=0).sum() / votos_prev.sum()
    ratio = {"LLA": dep["LLA"] / prov_prev["LLA"], "PU": dep["HNP"] / prov_prev["HNP"],
             "DC": dep["UxP"] / prov_prev["UxP"], "FP": dep["UxP"] / prov_prev["UxP"],
             "Otros": (dep["JxC"] + dep["Otros"]) / (prov_prev["JxC"] + prov_prev["Otros"])}
    t = prom * pd.Series(ratio)
    return t / t.sum()


def calibrar_nivel(sim: pd.DataFrame, objetivo: pd.Series, pesos: pd.Series, iter_: int = 50) -> pd.DataFrame:
    """Corre cada bloque en log hasta que el total ponderado del departamento iguale al objetivo."""
    lp = np.log(sim.clip(1e-4))
    for _ in range(iter_):
        p = np.exp(lp.sub(lp.max(axis=1), axis=0))
        p = p.div(p.sum(axis=1), axis=0)
        tot = p.mul(pesos.loc[p.index], axis=0).sum() / pesos.loc[p.index].sum()
        lp = lp + np.log(objetivo[sim.columns] / tot)
    p = np.exp(lp.sub(lp.max(axis=1), axis=0))
    return p.div(p.sum(axis=1), axis=0)


# Córdoba provincia, presidente 2023 (generales, votos positivos), de los CSV de la DINE.
PROV_CBA_2023 = {"LLA": 0.3355, "HNP": 0.2901, "JxC": 0.2263, "UxP": 0.1342, "Otros": 0.0139}


def elegir_correccion(sim, real, train, pesos) -> str:
    """Validación cruzada dejando un circuito afuera, solo dentro de train."""
    def err(modo):
        e = []
        for c in train:
            resto = [t for t in train if t != c]
            p = recalibrar(sim, real, resto, modo).loc[c]
            e.append((p - real.loc[c, sim.columns]).abs().mean() * pesos.loc[c])
        return sum(e)
    return min(["ninguno", "sesgo", "afin"], key=err)


def cliente_api():
    """Cliente probado con un pedido gratis (contar tokens) antes de gastar. Las keys de organización exigen el header
    anthropic-workspace-id: se toma de ANTHROPIC_WORKSPACE_ID o se busca (el único workspace, o el que se llame Default).
    No imprime nombres ni IDs. Misma lógica que scripts/piloto_consumo_eph.py."""
    import os

    import anthropic

    def probar(c):
        c.messages.count_tokens(model="claude-opus-4-6", messages=[{"role": "user", "content": "hola"}])
        return c

    cliente = anthropic.Anthropic()
    if ws := os.environ.get("ANTHROPIC_WORKSPACE_ID"):
        return probar(cliente.with_options(default_headers={"anthropic-workspace-id": ws}))
    try:
        return probar(cliente)
    except anthropic.BadRequestError as e:
        if "workspace" not in str(e).lower():
            raise
    r = cliente.get("/v1/organizations/workspaces", cast_to=object,
                    options={"params": {"include_default": "true", "limit": 1000}})
    todos = [w for w in r["data"] if not w.get("archived_at")]
    elegidos = todos if len(todos) == 1 else [w for w in todos if w["name"].lower() in ("default", "default workspace")]
    if len(elegidos) != 1:
        raise SystemExit(f"La key ve {len(todos)} workspaces y no sé cuál usar: definí ANTHROPIC_WORKSPACE_ID.")
    return probar(cliente.with_options(default_headers={"anthropic-workspace-id": elegidos[0]["id"]}))


def correr_batch(pendientes, cfg, modelo, cache: Path, mapa_opc, esfuerzo: str = "low"):
    """Manda lo pendiente por la Batch API, espera y agrega las respuestas al caché.
    Si se corta, se vuelve a correr: recupera el lote guardado en <cache>.lote.json."""
    import time

    cliente = cliente_api()
    lote_f = cache.with_suffix(".lote.json")
    if lote_f.exists():
        lote = json.loads(lote_f.read_text())
    else:
        ops = "\n".join(f"{k}: {t}" for k, t in cfg["opciones"].items())
        reqs, ids = [], {}
        for i, (a, v) in enumerate(pendientes):
            cid = f"r{i}"
            ids[cid] = [a["agente"], v]
            reqs.append({"custom_id": cid, "params": {
                "model": modelo, "max_tokens": MAX_TOKENS[esfuerzo], "thinking": {"type": "adaptive"},
                "output_config": {"effort": esfuerzo, "format": cfg.get("esquema", ESQUEMA)},
                "messages": [{"role": "user", "content": cfg["variantes"][v].format(bio=biografia(a), ops=ops)}]}})
        lotes = []
        for j in range(0, len(reqs), 10_000):
            b = cliente.messages.batches.create(requests=reqs[j:j + 10_000])
            lotes.append(b.id)
            print("Lote creado:", b.id)
        lote = {"lotes": lotes, "ids": ids}
        lote_f.write_text(json.dumps(lote))
    for bid in lote["lotes"]:
        while (b := cliente.messages.batches.retrieve(bid)).processing_status != "ended":
            print(f"  {bid}: {b.request_counts.processing} en proceso, {b.request_counts.succeeded} listas")
            time.sleep(60)
        with cache.open("a") as f:
            for r in cliente.messages.batches.results(bid):
                agente, v = lote["ids"][r.custom_id]
                if r.result.type != "succeeded":
                    print("  falló", r.custom_id, r.result.type)
                    continue
                m = r.result.message
                if m.stop_reason in ("refusal", "max_tokens"):
                    d = {"agente": agente, "variante": v, "error": m.stop_reason,
                         "tokens_in": m.usage.input_tokens, "tokens_out": m.usage.output_tokens}
                else:
                    d = {"agente": agente, "variante": v, "p": leer_p(next(x.text for x in m.content if x.type == "text")),
                         "modelo": m.model, "tokens_in": m.usage.input_tokens, "tokens_out": m.usage.output_tokens}
                f.write(json.dumps(d) + "\n")
    lote_f.rename(lote_f.with_suffix(".hecho.json"))


def comparar_con_real(nuevo: pd.DataFrame, ref: pd.DataFrame, cols: list, nombre: str, reps: int = 2000):
    """Distancia (variación total, pp) entre las transiciones 2023 -> 2025 de los agentes y las reales estimadas en train,
    promedio de las filas de voto 2023. IC 95% de la diferencia por bootstrap pareado de agentes dentro de cada voto."""
    T = pd.read_csv(RAIZ / "data/cordoba/transicion_2023_2025_train.csv", index_col=0)[cols]
    rng = np.random.default_rng(0)
    en, er = np.zeros(reps + 1), np.zeros(reps + 1)
    votos = sorted(nuevo.voto_previo.unique())
    for v in votos:
        i = np.where((nuevo.voto_previo == v).to_numpy())[0]
        idx = np.vstack([i, i[rng.integers(0, len(i), (reps, len(i)))]])
        for e, X in ((en, nuevo), (er, ref)):
            e += np.abs(X[cols].to_numpy()[idx].mean(axis=1) - T.loc[v].to_numpy()).sum(axis=1) / 2 * 100 / len(votos)
    d = en - er
    print(f"Distancia a las transiciones reales (pp): nuevo {en[0]:.1f}, {nombre} {er[0]:.1f}; "
          f"diferencia {d[0]:+.1f}, IC95% [{np.percentile(d[1:], 2.5):+.1f}; {np.percentile(d[1:], 97.5):+.1f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variantes", type=int, default=2)
    ap.add_argument("--por-celda", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eleccion", choices=list(ELECCIONES), default="2023")
    ap.add_argument("--modelo", default="claude-opus-5-5")
    ap.add_argument("--capas", default="", help="'ancla_rama' suma voto 2023 y rama de actividad (solo 2025); "
                    "'ancla_rama_lapop' además actitudes de un encuestado LAPOP 2023 compatible; "
                    "'ancla_rama_swing' mismos agentes, prompt que parte del voto 2023 y pregunta si cambia; "
                    "'ancla_rama_swing_valores' swing + identidad, valores y polarización de un encuestado LAPOP; "
                    "'ancla_rama_swing_valores_opc2' lo mismo con C y D redescriptas; "
                    "'_opc3' suma el puente de continuidad en B; '_nombres' listas y candidatos con nombre real; "
                    "'_fichas' fichas de identidad con nombres; '_fichas_ctx' fichas + contexto de campaña")
    ap.add_argument("--ambito", choices=["rio_cuarto", "cordoba"], default="rio_cuarto")
    ap.add_argument("--batch", action="store_true", help="usar la Batch API (50%% más barata, asincrónica)")
    ap.add_argument("--muestra", type=int, default=0, help="usar N circuitos sorteados por hash (0 = todos)")
    ap.add_argument("--piloto", default="", help="p. ej. 'HNP:100,JxC:100,LLA:50,UxP:50': solo esos agentes por voto 2023, "
                    "sorteados por hash entre circuitos de TRAIN; imprime transiciones y no evalúa test")
    ap.add_argument("--sin-ejemplo", action="store_true", help="no imprimir la biografía de ejemplo (logs públicos)")
    ap.add_argument("--esfuerzo", choices=list(MAX_TOKENS), default="low",
                    help="effort de la API; distinto de low va a otro archivo de respuestas (sufijo _esf-...)")
    ap.add_argument("--ajustar-al-tope", action="store_true",
                    help="con --piloto: si no entra en el tope, achica los cupos en vez de cortar")
    ap.add_argument("--tope-usd", type=float, default=0, help="si el costo estimado supera este tope, no manda nada")
    ap.add_argument("--comparar", default="", help="con --piloto: capa ya cacheada contra la cual comparar los mismos agentes")
    ap.add_argument("--solo-costo", action="store_true", help="estimar llamadas y costo sin llamar a la API")
    ap.add_argument("--guardar-agentes", default="", help="guardar los agentes y la consigna en un pickle y salir, sin llamar a "
                    "la API (trae respuestas de LAPOP: no subirlo a ningún lado)")
    args = ap.parse_args()
    cfg = ELECCIONES[args.eleccion]
    COLS = cfg["cols"]
    MAPA_OPC = dict(zip("ABCDE", COLS))

    def ruta(rel: str) -> Path:
        """Archivos de Río Cuarto en data/, los de la provincia en data/cordoba/."""
        if args.ambito == "rio_cuarto":
            return RAIZ / rel
        return RAIZ / "data/cordoba" / (Path(rel).name.replace("dine_rio_cuarto_", "dine_")
                                        .replace("_rio_cuarto", ""))

    censo = pd.read_csv(ruta("data/censo_circuitos_rio_cuarto.csv"), dtype={"circuito": str}).set_index("circuito")
    s23, _, votos23 = shares(ruta(cfg["archivo"]), cfg["mapa"])  # s23 = elección objetivo
    s19, _, votos19 = shares(ruta(cfg["anterior"][0]), cfg["anterior"][1])  # s19 = elección anterior
    seccion = None
    if args.ambito == "cordoba":
        seccion = pd.read_csv(ruta(cfg["archivo"]), dtype={"circuito": str}).groupby("circuito")["seccion"].first().to_dict()
    s23 = s23[COLS]
    comunes = s23.index.intersection(s19.index).intersection(censo.index)
    comunes = comunes.intersection(censo.index[(censo["poblacion"] >= (200 if args.ambito == "cordoba" else 1)) & censo.notna().all(axis=1)])
    if args.muestra:
        import hashlib
        orden = sorted(comunes, key=lambda c: hashlib.sha256(f"simar-muestra-v1:{c}".encode()).hexdigest())
        comunes = pd.Index(sorted(orden[:args.muestra]))
    agentes = poblacion(censo.loc[comunes], args.por_celda, seccion=seccion)
    if args.capas.startswith("ancla_rama"):
        assert args.eleccion == "2025"
        ramas = pd.read_csv(ruta("data/censo_ramas_rio_cuarto.csv"), dtype={"circuito": str}).set_index("circuito")
        comunes = comunes.intersection(ramas.index)
        agentes = agentes[agentes.circuito.isin(comunes)]
        agentes = agregar_capas(agentes, s19.loc[comunes, ELECCIONES["2023"]["cols"]], ramas,
                                minimo=0.0 if args.ambito == "rio_cuarto" else 0.03)
    CON_VALORES = ("ancla_rama_swing_valores", "ancla_rama_swing_valores_opc2", "ancla_rama_swing_valores_opc3",
                   "ancla_rama_swing_valores_nombres", "ancla_rama_swing_valores_fichas", "ancla_rama_swing_valores_fichas_ctx",
                   "ancla_rama_swing_valores_opc2_voto",
                   "ancla_rama_swing_valores_nombres_sub", "ancla_rama_swing_valores_opc2_sexo",
                   "ancla_rama_swing_valores_opc2_emo", "ancla_rama_swing_valores_opc2_eph",
                   "ancla_rama_swing_valores_opc2_eph_sin23")
    if args.capas in ("ancla_rama_swing", "ancla_rama_swing_ctx") + CON_VALORES:
        vs = VARIANTES_SWING_2025
        if args.capas.endswith("_ctx"):
            ctx = CONTEXTO_CAMPANA_2025_NOMBRES if "_fichas" in args.capas else CONTEXTO_CAMPANA_2025
            vs = [v.replace("\n\nOpciones en Córdoba:", " " + ctx + "\n\nOpciones en Córdoba:") for v in vs]
        cfg = dict(cfg, variantes=vs)
        args.variantes = 1
    if args.capas.endswith("_ctx"):
        print("Consigna:", cfg["variantes"][0][:900])
    if args.capas.endswith(("_opc2", "_opc2_voto", "_opc2_sexo", "_opc2_emo", "_opc2_eph", "_opc2_eph_sin23")):
        cfg = dict(cfg, opciones=OPCIONES_2025_V2)
    if args.capas.endswith("_emo"):  # cambia solo el paso de razonar por el de sentir; el ancla en 2023 queda igual
        cfg = dict(cfg, esquema=ESQUEMA_EMO, salida=300, variantes=[v.replace(
            "Después pensá si algo concreto de estos dos años, en tu vida o en tu entorno, te haría cambiar, y a cuál. "
            "Devolvé la probabilidad de que vote cada opción (suman 1).",
            "Después, sin razonarlo, fijate qué sentís hoy por cada opción: esperanza, bronca, miedo y rechazo, de 0 "
            "(nada) a 3 (mucho). Con eso, sin justificar nada, devolvé la probabilidad de que vote cada opción (suman 1).")
            for v in cfg["variantes"]])
        assert "sin razonarlo" in cfg["variantes"][0]
    if args.capas.endswith("_sin23"):
        cfg = dict(cfg, variantes=[v.replace(
            "Partí de tu voto de 2023: la mayoría de la gente sigue votando en la misma línea que la vez anterior. "
            "Primero identificá qué opción de hoy es la continuidad más natural de ese voto. Después pensá si algo "
            "concreto de estos dos años, en tu vida o en tu entorno, te haría cambiar, y a cuál. ",
            "Pensá qué opción va mejor con tu vida, tus valores y tu entorno, y si algo concreto de estos dos años "
            "pesa en tu decisión. ") for v in cfg["variantes"]])
        assert "tu voto de 2023" not in cfg["variantes"][0]
    if args.capas.endswith("_voto"):
        cfg = dict(cfg, esquema=ESQUEMA_VOTO, variantes=[v.replace(
            "Devolvé la probabilidad de que vote cada opción (suman 1).",
            "El día de la elección votás una sola lista: devolvé la letra de la opción que votás.") for v in cfg["variantes"]])
    if args.capas.endswith("_opc3"):
        cfg = dict(cfg, opciones=OPCIONES_2025_V3)
    if args.capas.endswith("_nombres") or args.capas.endswith("_nombres_sub"):
        cfg = dict(cfg, opciones=OPCIONES_2025_NOMBRES)
    if "_fichas" in args.capas:
        cfg = dict(cfg, opciones=FICHAS_2025)
    if args.capas == "ancla_rama_lapop" or args.capas in CON_VALORES:
        import preparar_lapop as L
        don = L.donantes(L.cargar())
        valores_ = "_valores" in args.capas
        agentes = L.asignar(agentes, don, por_partido=valores_).assign(lapop_modo="valores" if valores_ else "actitudes")
        extra = don.set_index("id").drop(columns=["peso", "edad", "educ", "jubilado", "partido"]).add_prefix("lp_")
        agentes = agentes.join(extra, on="lapop")
        print(f"Capa LAPOP: {agentes.lapop.nunique()} encuestados distintos para {len(agentes)} agentes")
        agentes["con_nombres"] = args.capas.endswith("_nombres") or "_fichas" in args.capas or "_nombres_sub" in args.capas
        if args.capas.endswith("_sexo"):
            agentes = agregar_sexo_edad(agentes, pd.read_csv(ruta("data/censo_sexo_edad.csv"), dtype={"circuito": str})
                                        .set_index("circuito"))
            print("Mujeres entre los agentes (ponderado):", round(float(np.average(agentes.sexo == "mujer", weights=agentes.peso)), 3))
        if args.capas.endswith(("_eph", "_eph_sin23")):
            agentes = agregar_eph(agentes, censo, ramas, seccion)
            print("Situación de los agentes (%):", (agentes.eph.map(lambda e: e["situacion"]).value_counts(normalize=True) * 100).round(0).to_dict())
        if args.capas.endswith("_sin23"):  # peso cero: el agente conserva su id y sus pesos, pero no se le dice qué votó
            agentes["oculta_voto_previo"] = True
        if args.capas.endswith("_sub"):
            import hashlib
            agentes["saliente"] = True
            Tb = pd.read_csv(ruta("data/transicion_balotaje_2023.csv"), index_col=0)  # de 2023: sin filtración
            txt = {"Milei": "a Javier Milei", "Massa": "a Sergio Massa", "Blanco": "en blanco"}
            def bal(a):
                u = int(hashlib.sha256(f"simar-balotaje-v1:{a}".encode()).hexdigest()[:8], 16) / 16**8
                fila = Tb.loc[a.split("-")[-1]].cumsum()
                return txt[fila.index[(fila > u).argmax()]]
            agentes["balotaje"] = [bal(x) for x in agentes.agente]
        if not args.sin_ejemplo:  # la biografía trae respuestas de un encuestado LAPOP: no va a logs públicos
            print("Ejemplo:", biografia(agentes.iloc[0].to_dict()))

    sufijo = "" if (args.eleccion, args.modelo) == ("2023", "claude-opus-5-5") else f"_{args.eleccion}_{args.modelo}"
    sufijo += f"_{args.capas}" if args.capas else ""
    sufijo += f"_esf-{args.esfuerzo}" if args.esfuerzo != "low" else ""
    sufijo += f"_m{args.muestra}" if args.muestra else ""
    cache = ruta(f"data/respuestas_claude{sufijo}.jsonl")
    cache.parent.mkdir(exist_ok=True)
    hechas = {}
    if cache.exists():
        for l in cache.read_text().splitlines():
            d = json.loads(l)
            hechas[(d["agente"], d["variante"])] = d
    if args.piloto:
        import hashlib
        test_m = set((RAIZ / f"splits/test_dine_{args.ambito}_{args.eleccion}_m{args.muestra}.txt").read_text().split())
        cupos = {k: int(n) for k, n in (x.split(":") for x in args.piloto.split(","))}
        pool = agentes[~agentes.circuito.isin(test_m) & agentes.voto_previo.isin(cupos)]
        pool = pool.assign(_h=[hashlib.sha256(f"simar-piloto-v1:{a}".encode()).hexdigest() for a in pool.agente])
        agentes = pd.concat([g.sort_values("_h").head(cupos[k]) for k, g in pool.groupby("voto_previo")]).drop(columns="_h")
    if args.guardar_agentes:
        pd.to_pickle((agentes, cfg), args.guardar_agentes)
        return
    pendientes = [(a, v) for a in agentes.to_dict("records") for v in range(args.variantes)
                  if (a["agente"], v) not in hechas]
    print(f"{len(comunes)} circuitos, {len(agentes)} agentes x {args.variantes} variantes; pendientes {len(pendientes)}")
    pin, pout = PRECIOS[args.modelo]
    factor = 0.5 if args.batch else 1.0
    ops_ = "\n".join(f"{k}: {t}" for k, t in cfg["opciones"].items())
    tin_est = sum(len(cfg["variantes"][v].format(bio=biografia(a), ops=ops_)) for a, v in pendientes) / 2.4  # ~2,4 car./token (calibrado con opc2)
    # Tokens de salida por llamada: lo medido en este mismo archivo si hay al menos 10 respuestas, si no un supuesto.
    medidas = [d["tokens_out"] for d in hechas.values() if "tokens_out" in d]
    tout_ll = round(np.mean(medidas)) if len(medidas) >= 10 else cfg.get("salida", SALIDA_SUPUESTA[args.esfuerzo])
    gastado = sum(d.get("tokens_in", 0) * pin + d.get("tokens_out", 0) * pout for d in hechas.values()) * factor
    costo_est = (tin_est * pin + len(pendientes) * tout_ll * pout) * factor
    print(f"Costo estimado de lo pendiente: US$ {costo_est:.2f}{' (Batch API)' if args.batch else ''} "
          f"({tout_ll} tokens de salida por llamada{', medido' if len(medidas) >= 10 else ', supuesto'}); "
          f"ya gastado en este archivo: US$ {gastado:.2f}")
    if args.piloto and args.ajustar_al_tope and args.tope_usd and pendientes and gastado + costo_est * 1.5 > args.tope_usd:
        f = max(args.tope_usd - gastado, 0) / (costo_est * 1.5)  # achica todos los cupos en la misma proporción
        cupos = {k: max(int(n * f), 0) for k, n in cupos.items()}
        agentes = pd.concat([g.head(cupos[k]) for k, g in agentes.groupby("voto_previo", sort=False)])
        pend_ = {(a["agente"], v) for a, v in pendientes}
        pendientes = [(a, v) for a in agentes.to_dict("records") for v in range(args.variantes) if (a["agente"], v) in pend_]
        costo_est *= len(pendientes) / max(len(pend_), 1)
        print(f"Cupos achicados al tope: {cupos}; pendientes {len(pendientes)}, estimado US$ {costo_est:.2f}")
    if args.tope_usd and pendientes and gastado + costo_est * 1.5 > args.tope_usd:  # margen 1,5x: el estimador ya subestimó
        print(f"Cortado: ya gastado US$ {gastado:.2f} + estimado x1,5 US$ {costo_est * 1.5:.2f} supera el tope de US$ {args.tope_usd:.2f}")
        return
    if args.solo_costo:
        return
    if pendientes and args.batch:
        correr_batch(pendientes, cfg, args.modelo, cache, MAPA_OPC, args.esfuerzo)
        hechas = {}
        for l in cache.read_text().splitlines():
            d = json.loads(l)
            hechas[(d["agente"], d["variante"])] = d
    elif pendientes:
        import anthropic
        cliente = cliente_api()
        with ThreadPoolExecutor(args.workers) as ex, cache.open("a") as f:
            futs = [ex.submit(preguntar, cliente, a, v, cfg, args.modelo, args.esfuerzo) for a, v in pendientes]
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    d = fu.result()
                except anthropic.APIError as e:
                    print("error:", type(e).__name__, getattr(e, "message", e))
                    continue
                hechas[(d["agente"], d["variante"])] = d
                f.write(json.dumps(d) + "\n")
                f.flush()
                if i % 100 == 0:
                    print(f"  {i}/{len(pendientes)}")

    resp = [d for d in hechas.values() if "p" in d and d["variante"] < args.variantes]
    if args.piloto:
        ids = set(agentes.agente)
        Pp = pd.DataFrame([{**{MAPA_OPC[k]: max(v, 0) for k, v in d["p"].items()}, "agente": d["agente"]}
                           for d in resp if d["agente"] in ids]).groupby("agente")[COLS].mean()
        Ap = agentes.set_index("agente").join(Pp.div(Pp.sum(axis=1), axis=0), how="inner")
        print("Transiciones del piloto (% promedio por voto 2023, sin ponderar):")
        print((Ap.groupby("voto_previo")[COLS].mean() * 100).round(0).to_string())
        for nombre in filter(None, args.comparar.split(",")):
            ref = cache.with_name(cache.name.replace(f"_{args.capas}_", f"_{nombre}_")
                                  .replace(f"_esf-{args.esfuerzo}_", "_"))  # la referencia es siempre esfuerzo bajo
            if not ref.exists():
                print(f"Sin respuestas guardadas de '{nombre}': no se compara")
                continue
            R = pd.DataFrame([{**{MAPA_OPC[k]: max(v, 0) for k, v in d["p"].items()}, "agente": d["agente"]}
                              for d in map(json.loads, ref.read_text().splitlines()) if "p" in d and d["agente"] in ids])
            R = R.groupby("agente")[COLS].mean()
            Ar = agentes.set_index("agente").join(R.div(R.sum(axis=1), axis=0), how="inner")
            print(f"Mismos agentes con '{nombre}':")
            print((Ar.groupby("voto_previo")[COLS].mean() * 100).round(0).to_string())
            print("Cuánto de la respuesta explica solo el voto 2023 (R², 100% = todos los del mismo voto contestan igual):")
            comun = Ap.index.intersection(Ar.index)
            for nom, X in (("nuevo", Ap.loc[comun]), (nombre, Ar.loc[comun])):
                tot = ((X[COLS] - X[COLS].mean()) ** 2).sum().sum()
                den = ((X[COLS] - X.groupby("voto_previo")[COLS].transform("mean")) ** 2).sum().sum()
                print(f"  {nom}: R² {100 * (1 - den / tot):.0f}%; agentes {len(X)}")
            comparar_con_real(Ap.loc[comun], Ar.loc[comun], COLS, nombre)
        if args.comparar:
            tk = [d["tokens_out"] for d in hechas.values() if d["agente"] in ids and "tokens_out" in d]
            if tk:
                print(f"Tokens de salida por llamada: media {np.mean(tk):.0f}, máx {max(tk)}; "
                      f"cortadas por techo: {sum(d.get('error') == 'max_tokens' for d in hechas.values())}")
            if "eph" in Ap:
                print("Con el perfil EPH, según si el hogar gastó ahorros, pidió prestado o vendió cosas (descriptivo, sin criterio):")
                ap_ = Ap.eph.map(lambda e: "sí" if any(e[k] == 1 for k in ("V13", "V14", "V15", "V17")) else "no").rename("apretado")
                t = Ap.groupby(["voto_previo", ap_])[COLS].mean() * 100
                print(t.round(0).assign(n=Ap.groupby(["voto_previo", ap_]).size()).to_string())
            if "sexo" in Ap:
                print("Con la capa nueva, por sexo (p media de cada lista):")
                print((Ap.groupby(["voto_previo", "sexo"])[COLS].mean() * 100).round(0).to_string())
        return
    tin = sum(d["tokens_in"] for d in resp)
    tout = sum(d["tokens_out"] for d in resp)
    print(f"Respuestas válidas: {len(resp)}; rechazos: {sum('error' in d for d in hechas.values())}; "
          f"tokens in/out: {tin}/{tout}; costo aprox US$ {tin * PRECIOS[args.modelo][0] + tout * PRECIOS[args.modelo][1]:.2f}")
    P = pd.DataFrame([{**{MAPA_OPC[k]: max(v, 0) for k, v in d["p"].items()}, "agente": d["agente"]} for d in resp])
    P = P.groupby("agente")[COLS].mean()
    P = P.div(P.sum(axis=1), axis=0)
    A = agentes.set_index("agente").join(P, how="inner")
    sim = A[COLS].mul(A["peso"], axis=0).groupby(A["circuito"]).sum()
    sim = sim.div(sim.sum(axis=1), axis=0)

    comunes = comunes.intersection(sim.index)  # circuitos sin agentes (p. ej. sin votos en la elección previa)
    validos = s23.notna().all(axis=1) & (votos23 > 0)
    comunes = comunes[validos.reindex(comunes).fillna(False).to_numpy() & s19.reindex(comunes).notna().all(axis=1).to_numpy()]
    test = sorted(split_test(list(comunes), sal="simar-rc-dine-v1"))
    congelado = RAIZ / (f"splits/test_dine_{args.ambito}{'' if args.eleccion == '2023' else '_' + args.eleccion}"
                        f"{f'_m{args.muestra}' if args.muestra else ''}.txt")
    if congelado.exists():
        assert congelado.read_text().split() == test, "cambió el test congelado"
    else:
        congelado.write_text("\n".join(test) + "\n")
    train = [c for c in comunes if c not in test]
    modo = elegir_correccion(sim, s23, train, votos23)
    print(f"Corrección elegida por validación cruzada en train: {modo}")
    w = votos23.loc[test]
    prom = s23.loc[train].mul(votos23.loc[train], axis=0).sum() / votos23.loc[train].sum()
    preds = {
        "Promedio del departamento (base)": pd.DataFrame([prom] * len(test), index=test),
        "SimAR crudo (Claude)": sim.loc[test],
        "SimAR recalibrado en train": recalibrar(sim, s23, train).loc[test],
        f"SimAR con corrección elegida en train ({modo})": recalibrar(sim, s23, train, modo).loc[test],
    }
    # Afilado: el LLM "cubre sus apuestas" con probabilidades planas. p_k^g / sum p^g por agente, g elegido en train.
    def agregar(g):
        Pg = A[COLS].clip(lower=1e-6) ** g
        Pg = Pg.div(Pg.sum(axis=1), axis=0)
        sg = Pg.mul(A["peso"], axis=0).groupby(A["circuito"]).sum()
        return sg.div(sg.sum(axis=1), axis=0)
    grilla = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    err_tr = {g: float(np.average((agregar(g).loc[train, COLS] - s23.loc[train, COLS]).abs().mean(axis=1),
                                  weights=votos23.loc[train])) for g in grilla}
    g_opt = min(err_tr, key=err_tr.get)
    print(f"Afilado elegido en train: g = {g_opt} (error train por g: { {g: round(e*100, 2) for g, e in err_tr.items()} })")
    preds[f"SimAR afilado (g={g_opt}, elegido en train)"] = agregar(g_opt).loc[test]
    if args.eleccion == "2025":
        obj = nivel_encuestas(s19.loc[comunes, ELECCIONES["2023"]["cols"]], votos19.loc[comunes], PROV_CBA_2023)
        print("Nivel del departamento según encuestas (%):", (obj * 100).round(1).to_dict())
        preds["Encuestas solas, mismo nivel en todos los circuitos (base)"] = pd.DataFrame([obj[COLS]] * len(test), index=test)
        preds["SimAR + nivel de encuestas"] = calibrar_nivel(sim, obj, votos19).loc[test]
    # Elección anterior -> objetivo, regresión en log-ratios (ridge, lambda por LOO en train).
    from backtest_dine import elegir_lambda, log_ratio, desde_lr
    ant_cols = list(s19.columns)
    X = np.column_stack([np.ones(len(comunes)), log_ratio(s19.loc[comunes, ant_cols])])
    Z = log_ratio(s23.loc[comunes])
    tr = comunes.isin(train)
    lam = elegir_lambda(X[tr], Z[tr])
    B = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ Z[tr])
    preds["Elección anterior -> objetivo (base)"] = desde_lr(X[~tr] @ B, COLS, comunes[~tr])
    # Mezcla SimAR crudo + base en log-ratios; peso w elegido con predicciones de la base fuera de muestra (5 folds en train).
    idx_tr = np.where(tr)[0]
    folds = np.array_split(np.random.default_rng(0).permutation(idx_tr), 5)
    Zb_tr = np.zeros((len(idx_tr), Z.shape[1]))
    pos = {j: i for i, j in enumerate(idx_tr)}
    for f in folds:
        fit = np.setdiff1d(idx_tr, f)
        Bf = np.linalg.solve(X[fit].T @ X[fit] + lam * np.eye(X.shape[1]), X[fit].T @ Z[fit])
        Zb_tr[[pos[j] for j in f]] = X[f] @ Bf
    Zs = log_ratio(sim.loc[comunes, COLS])
    def mezcla(w, Zb, filas, idx):
        return desde_lr(w * Zs[filas] + (1 - w) * Zb, COLS, idx)
    tr_idx = comunes[tr]
    err_w = {w: float(np.average((mezcla(w, Zb_tr, idx_tr, tr_idx)[COLS] - s23.loc[tr_idx, COLS]).abs().mean(axis=1),
                                 weights=votos23.loc[tr_idx])) for w in np.round(np.arange(0, 1.01, 0.1), 1)}
    w_opt = min(err_w, key=err_w.get)
    print(f"Mezcla elegida en train: w_SimAR = {w_opt} (error train por w: { {w: round(e*100, 2) for w, e in err_w.items()} })")
    preds[f"Mezcla SimAR crudo + base (w={w_opt}, elegido en train)"] = mezcla(w_opt, X[~tr] @ B, np.where(~tr)[0], comunes[~tr])

    def mae(p):
        err = (p[COLS] - s23.loc[test, COLS]).abs().mean(axis=1) * 100
        return float(err.mean()), float(np.average(err, weights=w))
    tabla = pd.DataFrame({k: dict(zip(["MAE_pp", "MAE_ponderado_pp"], mae(v))) for k, v in preds.items()}).T
    print(f"\nElección {args.eleccion}, modelo {args.modelo}. Test congelado ({len(test)} circuitos):")
    print(tabla.round(2).to_string())
    total = lambda p: (p[COLS].mul(w, axis=0).sum() / w.sum() * 100).round(1)  # noqa: E731
    # ¿La diferencia contra la línea de base es más que ruido? Bootstrap pareado sobre circuitos de test.
    def errs(p):
        return ((p.loc[test, COLS] - s23.loc[test, COLS]).abs().mean(axis=1) * 100).to_numpy()
    e_sim = errs(preds[f"SimAR con corrección elegida en train ({modo})"])
    e_base = errs(preds["Elección anterior -> objetivo (base)"])
    rng = np.random.default_rng(0)
    ww = w.to_numpy()
    difs = []
    for _ in range(2000):
        i = rng.integers(0, len(test), len(test))
        difs.append(np.average(e_sim[i], weights=ww[i]) - np.average(e_base[i], weights=ww[i]))
    lo, hi = np.percentile(difs, [2.5, 97.5])
    clave_mezcla = next(k for k in preds if k.startswith("Mezcla"))
    e_mez = errs(preds[clave_mezcla])
    rng_m = np.random.default_rng(1)
    d_mez = [np.average(e_mez[i], weights=ww[i]) - np.average(e_base[i], weights=ww[i])
             for i in (rng_m.integers(0, len(test), len(test)) for _ in range(2000))]
    print(f"Mezcla menos 'elección anterior' (pp ponderado): {np.average(e_mez, weights=ww) - np.average(e_base, weights=ww):.2f}, "
          f"IC95% bootstrap [{np.percentile(d_mez, 2.5):.2f}, {np.percentile(d_mez, 97.5):.2f}]")
    print(f"\nSimAR corregido menos 'elección anterior' (pp ponderado): {np.average(e_sim, weights=ww) - np.average(e_base, weights=ww):.2f}, "
          f"IC95% bootstrap [{lo:.2f}, {hi:.2f}]")
    print("\nTotal en test, real vs SimAR crudo vs recalibrado:")
    print(pd.DataFrame({"real": total(s23.loc[test]), "crudo": total(preds["SimAR crudo (Claude)"]),
                        "recalibrado": total(preds["SimAR recalibrado en train"])}).to_string())
    print("\nError absoluto medio por bloque en test (pp, ponderado):")
    print(pd.DataFrame({k: ((preds[k].loc[test, COLS] - s23.loc[test, COLS]).abs().mul(w, axis=0).sum() / w.sum() * 100)
                        for k in ["SimAR crudo (Claude)", "Elección anterior -> objetivo (base)"]}).round(2).to_string())
    tabla.round(4).to_csv(RAIZ / f"resultados/backtest_claude{sufijo}.csv")


if __name__ == "__main__":
    main()
