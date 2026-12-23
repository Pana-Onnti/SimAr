"""Voto con el cambio REAL de cada hogar entre un año y el siguiente (panel de la EPH) y la consigna replanteada.

De los 300 agentes de `perfil-eph` se usan los que copian a una persona que la EPH también encuestó un año antes (la
rotación de la encuesta decide quiénes: es casi un sorteo). Tres respuestas de los mismos agentes:
- foto_vieja: `perfil-eph`, ya pagada (foto del hogar, consigna que parte del voto 2023);
- foto_nueva: la misma foto con la consigna replanteada. Contra foto_vieja mide el efecto de la CONSIGNA;
- cambio_nueva: foto + qué cambió de verdad en ese hogar, consigna replanteada. Contra foto_nueva mide el efecto de los DATOS.

    python scripts/piloto_cambio.py --estimar | --evaluar | (nada: corre y evalúa)
"""
import argparse
import json
import sys
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd
from piloto_sensibilidad import COLS, ESQUEMA_RAZON, M, MODELO, NUEVO, VIEJO
from preparar_contraste_eph import CLAVE, leer

from perfiles_eph import CARPETA

SALIDA = M.RAIZ / "data/cordoba/respuestas_cambio_claude-opus-4-6.jsonl"
FOTO_VIEJA = M.RAIZ / "data/cordoba/respuestas_claude_2025_claude-opus-4-6_ancla_rama_swing_valores_opc2_eph_m150.jsonl"
TOPE_USD = 1.4
# IPC nacional, nivel general, mes central de cada trimestre (INDEC, serie_ipc_divisiones.csv)
IPC = {(2023, 3): 2044.2832, (2023, 4): 2816.0628, (2024, 1): 4825.7881, (2024, 2): 6073.717,
       (2024, 3): 6883.441, (2024, 4): 7491.431, (2025, 1): 8052.9927, (2025, 2): 8714.4871}
APRIETE = ["V13", "V14", "V15", "V17"]


def hace_un_anio(anio, trim):
    z = zipfile.ZipFile(CARPETA / f"EPH_usu_{trim}_Trim_{anio - 1}_txt.zip")
    n = next(n for n in z.namelist() if "individual" in n.lower() and n.endswith(".txt") and "MACOSX" not in n)
    con_empleo = "EMPLEO" in pd.read_csv(z.open(n), sep=";", nrows=0).columns  # el INDEC la publica desde el 4T 2023
    p = leer(z, "individual", CLAVE + ["COMPONENTE", "CH04", "CH06", "CH08", "ESTADO", "IPCF"] + ["EMPLEO"] * con_empleo)
    h = leer(z, "hogar", CLAVE + ["REALIZADA", *APRIETE])
    d = p.merge(h[h.REALIZADA == 1], on=CLAVE)
    if not con_empleo:
        d["EMPLEO"] = np.nan
    return d.set_index(CLAVE + ["COMPONENTE"])


def cambio(a: dict, antes: pd.DataFrame):
    """Texto con lo que cambió y si al hogar le fue mejor (1), igual (0) o peor (-1). None si no estaba un año antes."""
    anio, trim, cod, hog, comp, sexo, edad, ipcf = a["eph_id"]
    if (cod, hog, comp) not in antes.index:
        return None
    x, e = antes.loc[(cod, hog, comp)], a["eph"]
    if x.CH04 != sexo or not 0 <= edad - x.CH06 <= 2:
        return None  # se mudó otra familia a la misma vivienda
    f, saldo = [], 0
    ocupado = e["situacion"] in ("registrado", "informal")
    if x.ESTADO == 1 and not ocupado:
        f.append("dejaste de trabajar" if e["situacion"] != "desocupado" else "perdiste el trabajo")
        saldo -= e["situacion"] == "desocupado"
    elif x.ESTADO == 2 and ocupado:
        f.append("conseguiste trabajo")
        saldo += 1
    elif x.ESTADO == 3 and ocupado:
        f.append("empezaste a trabajar")
    elif ocupado and x.EMPLEO == 1 and e["situacion"] == "informal":
        f.append("pasaste de un trabajo con aportes a uno sin aportes")
        saldo -= 1
    elif ocupado and x.EMPLEO == 2 and e["situacion"] == "registrado":
        f.append("pasaste de un trabajo sin aportes a uno con aportes")
        saldo += 1
    if x.CH08 == 4 and e["cobertura"] == "con":
        f.append("ahora tenés cobertura de salud y antes no")
        saldo += 1
    elif x.CH08 in (1, 2, 12) and e["cobertura"] == "sin":
        f.append("perdiste la obra social o prepaga")
        saldo -= 1
    if ipcf > 0 and x.IPCF > 0:
        r = (ipcf / x.IPCF) / (IPC[anio, trim] / IPC[anio - 1, trim])
        if r >= 1.2:
            f.append("los ingresos de tu hogar le ganaron con claridad a la inflación")
            saldo += 1
        elif r <= 1 / 1.2:
            f.append("los ingresos de tu hogar quedaron bastante por debajo de la inflación")
            saldo -= 1
        else:
            f.append("los ingresos de tu hogar subieron más o menos como la inflación")
    if all(e[k] in (1, 2) for k in APRIETE) and x[APRIETE].isin([1, 2]).all():
        hoy, ayer = any(e[k] == 1 for k in APRIETE), bool((x[APRIETE] == 1).any())
        if hoy and not ayer:
            f.append("empezaron a usar ahorros, pedir prestado o vender cosas para llegar a fin de mes, cosa que antes no hacían")
            saldo -= 1
        elif ayer and not hoy:
            f.append("dejaron de usar ahorros, pedir prestado o vender cosas para llegar a fin de mes")
            saldo += 1
        elif hoy:
            f.append("siguen usando ahorros, pidiendo prestado o vendiendo cosas para llegar a fin de mes")
    if not f:
        return None
    lista = f[0] if len(f) == 1 else ", ".join(f[:-1]) + " y " + f[-1]
    return f"En el último año, con el gobierno actual: {lista}.", int(np.sign(saldo))


def armar():
    with tempfile.TemporaryDirectory() as t:  # el pickle trae respuestas de LAPOP: se borra acá mismo
        f = f"{t}/agentes.pkl"
        viejo, sys.argv = sys.argv, ["x", *("--eleccion 2025 --modelo claude-opus-4-6 --ambito cordoba --muestra 150 --por-celda 1 "
                                            "--variantes 1 --sin-ejemplo --capas ancla_rama_swing_valores_opc2_eph").split(),
                                     "--piloto", "HNP:100,JxC:100,LLA:50,UxP:50", "--guardar-agentes", f]
        try:
            M.main()
        finally:
            sys.argv = viejo
        agentes, cfg = pd.read_pickle(f)
    ops = "\n".join(f"{k}: {x}" for k, x in cfg["opciones"].items())
    antes = {q: hace_un_anio(*q) for q in {a[:2] for a in agentes.eph_id}}
    pedidos = []
    for a in agentes.to_dict("records"):
        c = cambio(a, antes[a["eph_id"][:2]])
        if c is None:
            continue
        for arm in ("foto_nueva", "cambio_nueva"):
            bio = M.biografia(a)
            if arm == "cambio_nueva":
                bio = bio.replace(" En tu zona el ", f" {c[0]} En tu zona el ", 1)
                assert c[0] in bio
            texto = cfg["variantes"][0].format(bio=bio, ops=ops)
            assert VIEJO in texto
            pedidos.append({"agente": a["agente"], "brazo": arm, "saldo": c[1], "texto": texto.replace(VIEJO, NUEVO), "cambio": c[0]})
    return pedidos


def correr(pedidos):
    cliente = M.cliente_api()
    lote = cliente.messages.batches.create(requests=[{"custom_id": f"r{i}", "params": {
        "model": MODELO, "max_tokens": 1500, "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low", "format": ESQUEMA_RAZON},
        "messages": [{"role": "user", "content": p["texto"]}]}} for i, p in enumerate(pedidos)])
    print("Lote creado:", lote.id)
    while cliente.messages.batches.retrieve(lote.id).processing_status != "ended":
        time.sleep(30)
    with SALIDA.open("w") as f:
        for r in cliente.messages.batches.results(lote.id):
            p = pedidos[int(r.custom_id[1:])]
            if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
                print("  sin respuesta válida:", r.custom_id, r.result.type)
                continue
            m = r.result.message
            d = json.loads(next(x.text for x in m.content if x.type == "text"))
            # ni la razón ni el texto del cambio se guardan: solo si al hogar le fue mejor, igual o peor
            f.write(json.dumps({**{k: p[k] for k in ("agente", "brazo", "saldo")}, "p": {k: d[k] for k in "ABCDE"},
                                "tokens_in": m.usage.input_tokens, "tokens_out": m.usage.output_tokens}) + "\n")


def evaluar(reps=4000):
    d = [json.loads(x) for x in SALIDA.read_text().splitlines()]
    d += [{**json.loads(x), "brazo": "foto_vieja"} for x in FOTO_VIEJA.read_text().splitlines()]
    P = pd.DataFrame([{"agente": r["agente"], "brazo": r["brazo"], **{c: max(r["p"][k], 0) for k, c in zip("ABCDE", COLS)}}
                      for r in d if "p" in r])
    P[COLS] = P[COLS].div(P[COLS].sum(axis=1), axis=0)
    B = {b: g.set_index("agente")[COLS] for b, g in P.groupby("brazo")}
    ids = sorted(set.intersection(*(set(x.index) for x in B.values())))
    B = {b: x.loc[ids] for b, x in B.items()}
    voto = pd.Series(ids).str.rsplit("-", n=1).str[1].to_numpy()
    saldo = pd.Series({r["agente"]: r["saldo"] for r in d if "saldo" in r}).loc[ids].to_numpy()
    usd = sum(r["tokens_in"] * 5e-6 + r["tokens_out"] * 25e-6 for r in d if "saldo" in r) / 2
    print(f"{len(ids)} agentes en los tres brazos {dict(pd.Series(voto).value_counts())}; costo US$ {usd:.2f}")
    print("Al hogar le fue (mejor/igual/peor):", {k: int((saldo == v).sum()) for k, v in (("mejor", 1), ("igual", 0), ("peor", -1))})
    T = pd.read_csv(M.RAIZ / "data/cordoba/transicion_2023_2025_train.csv", index_col=0)[COLS]
    rng = np.random.default_rng(0)
    votos = sorted(set(voto))
    idx = {v: (lambda i: np.vstack([i, i[rng.integers(0, len(i), (reps, len(i)))]]))(np.where(voto == v)[0]) for v in votos}
    dist = {b: sum(np.abs(x.to_numpy()[idx[v]].mean(axis=1) - T.loc[v].to_numpy()).sum(axis=1) * 50 for v in votos) / len(votos)
            for b, x in B.items()}
    for b in ("foto_vieja", "foto_nueva", "cambio_nueva"):
        x = B[b]
        r2 = 1 - ((x - x.groupby(voto).transform("mean")) ** 2).sum().sum() / ((x - x.mean()) ** 2).sum().sum()
        print(f"\n{b}: distancia a lo real {dist[b][0]:.1f} pp; R² del voto 2023 {100 * r2:.0f}%")
        print((x.groupby(voto).mean() * 100).round(0).to_string())
    print()
    for nom, a, b in (("TOTAL (cambio_nueva - foto_vieja)", "cambio_nueva", "foto_vieja"),
                      ("CONSIGNA (foto_nueva - foto_vieja)", "foto_nueva", "foto_vieja"),
                      ("DATOS (cambio_nueva - foto_nueva)", "cambio_nueva", "foto_nueva")):
        x = dist[a] - dist[b]
        print(f"{nom}: {x[0]:+.1f} pp, IC95% [{np.percentile(x[1:], 2.5):+.1f}; {np.percentile(x[1:], 97.5):+.1f}]")
    dif = (B["cambio_nueva"].LLA - B["foto_nueva"].LLA).to_numpy() * 100
    print("Cambio en P(LLA) por contar qué le pasó al hogar (pp, descriptivo):",
          {k: round(float(dif[saldo == v].mean()), 1) for k, v in (("mejor", 1), ("igual", 0), ("peor", -1)) if (saldo == v).any()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimar", action="store_true")
    ap.add_argument("--evaluar", action="store_true")
    args = ap.parse_args()
    if args.evaluar:
        return evaluar()
    pedidos = armar()
    costo = sum(len(p["texto"]) / 2.4 * 5e-6 + 135 * 25e-6 for p in pedidos) / 2
    print(f"{len(pedidos)} llamadas, costo estimado US$ {costo:.2f} (Batch API)")
    if args.estimar:
        u = pd.DataFrame([p for p in pedidos if p["brazo"] == "cambio_nueva"])
        print(u.agente.str.rsplit("-", n=1).str[1].value_counts().to_dict(), u.saldo.value_counts().to_dict())
        for t in u.cambio.head(12):
            print("-", t)
        return
    if costo > TOPE_USD:
        sys.exit(f"Supera el tope de US$ {TOPE_USD}: no se manda nada")
    correr(pedidos)
    evaluar()


if __name__ == "__main__":
    main()
