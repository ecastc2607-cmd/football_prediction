"""
¿Sirve apostar solo donde Rushbet o BWIN pagan más que el precio justo de Pinnacle?
Medición con partidos de 2026 ya jugados (dic-2026). Resultados: docs/plan_de_banca.md.

    python -m src.value_backtest [desde AAAA-MM]

Cada partido se revisa 12, 6, 3 y 1,5 horas antes. Si una casa paga de más, se supone que la
apuesta se hace MEDIA HORA después, a la cuota de ese momento y solo si la ventaja sigue ahí.
Dos medidas:
  - valor contra el cierre: cuota tomada x probabilidad justa de cierre de Pinnacle - 1.
  - resultado real, con el marcador, los córners y las tarjetas del partido.
Usa las mismas funciones que la app (value_feed y bank_plan), así que también las prueba.

Datos: data/external/oddspapi/prepartido_<liga>.jsonl.xz, creados con `pack()` a partir de la
descarga de oddspapi_data.download_prematch().
"""
from __future__ import annotations

import gzip
import json
import lzma
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import bank_plan, config, tips_log, value_feed
from .oddspapi_data import DATA_DIR, GRID, PREMATCH_DIR
from .timezones import to_bogota

# minuto en que se detecta -> minuto en que se apuesta
CHECKS = {720: 690, 360: 330, 180: 150, 90: 60}
BOOKS = {"rushbet.co": "Rushbet", "bwin": "BWIN"}
WRONG_GAIN = 0.05


def pack(real: dict[str, dict], solo: list[str] | None = None) -> None:
    """Junta la descarga en un archivo por liga, solo con los mercados del plan. `real`:
    {fixtureId: {"goles": [local, visita], "corners": n, "amarillas": n, "rojas": n}}. `solo`: no toca
    los archivos de las demás ligas."""
    catalogo = {str(k) for k in value_feed._catalog()}
    ligas: dict[str, list] = {}
    for ruta in sorted(PREMATCH_DIR.glob("*.json.gz")):
        with gzip.open(ruta, "rt", encoding="utf-8") as f:
            d = json.load(f)
        if solo and d["liga"] not in solo:
            continue
        d["odds"] = {b: {k: v for k, v in x.items() if k.split(":")[0] in catalogo} for b, x in d["odds"].items()}
        d["real"] = real.get(d["fixtureId"])
        if d["odds"].get("pinnacle"):
            ligas.setdefault(d["liga"], []).append(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
    for liga, filas in ligas.items():
        (DATA_DIR / f"prepartido_{liga}.jsonl.xz").write_bytes(lzma.compress("\n".join(filas).encode("utf-8")))


def _read(ruta: Path):
    for linea in lzma.decompress(ruta.read_bytes()).decode("utf-8").splitlines():
        yield json.loads(linea)


def matches():
    for ruta in sorted(DATA_DIR.glob("prepartido_*.jsonl.xz")):
        yield from _read(ruta)


def _at(precios: dict, i: int) -> dict[int, dict[int, dict]]:
    """Cuotas de una casa en el momento i de GRID, con la forma que espera value_feed."""
    salida: dict = {}
    for k, serie in precios.items():
        if serie[i] > 1:
            mid, oid = k.split(":")
            salida.setdefault(int(mid), {})[int(oid)] = {"price": serie[i]}
    return salida


def wrong_match(m: dict, catalog: dict) -> bool:
    """¿Rushbet o BWIN traen las cuotas de OTRO partido? Pasa en ~2% de la descarga, casi todo antes de
    septiembre (Real Madrid-Levante a 2.25). Se nota porque cubrir todos los lados entre las dos casas
    daría más de WRONG_GAIN de ganancia segura, algo que con cuotas reales no ocurre."""
    a, b = (m["odds"].get(x, {}) for x in BOOKS)
    lados: dict = {}
    for k in a.keys() & b.keys():
        lados.setdefault(int(k.split(":")[0]), []).append(k)
    for mid, ks in lados.items():
        if len(ks) != len(catalog[mid]["outcomes"]) or value_feed.MARKETS[catalog[mid]["marketName"]] == "Doble oportunidad":
            continue
        for t in CHECKS:
            i = GRID.index(t)
            q = [(a[k][i], b[k][i]) for k in ks]
            if min(min(x) for x in q) > 1 and sum(1 / max(x) for x in q) <= 1 / (1 + WRONG_GAIN):
                return True
    return False


def detections(m: dict, catalog: dict, checks: dict[int, int] = CHECKS) -> list[dict]:
    """Opciones con ventaja de un partido en cada revisión (antes de elegir una)."""
    pin = m["odds"]["pinnacle"]
    cierre = value_feed.fair_table(_at(pin, GRID.index(1)), catalog)
    filas = []
    for t, t2 in checks.items():
        justas = value_feed.fair_table(_at(pin, GRID.index(t)), catalog)
        for book, casa in BOOKS.items():
            for k, serie in m["odds"].get(book, {}).items():
                mid, oid = map(int, k.split(":"))
                c = catalog[mid]
                mercado = value_feed.MARKETS[c["marketName"]]
                linea = value_feed._line(mercado, c)
                if linea is not None and (linea * 2 % 1 or (mercado in value_feed.TOTALS and linea % 1 == 0)
                                          or (mercado == "Hándicap asiático" and linea == 0)):
                    continue
                lado = dict(zip(sorted(o["outcomeId"] for o in c["outcomes"]), value_feed._sides(mercado)))[oid]
                clave, q, qe = (mercado, linea, lado), serie[GRID.index(t)], serie[GRID.index(t2)]
                p, pc = justas.get(clave), cierre.get(clave)
                if not p or not pc or q <= 1:
                    continue
                if not (bank_plan.MIN_EDGE <= q * p - 1 <= value_feed.MAX_EDGE
                        and bank_plan.LEG_ODDS[0] <= q <= bank_plan.LEG_ODDS[1]):
                    continue
                filas.append({"liga": m["liga"], "fixture": m["fixtureId"], "inicio": m["kickoff"], "home": m["home"],
                              "away": m["away"], "revision": t, "casa": casa, "mercado": mercado, "linea": linea,
                              "lado": lado, "prob": p, "cuota_vista": q, "cuota": qe, "prob_cierre": pc,
                              "ventaja": q * p - 1, "real": m.get("real")})
    return filas


def settle(r) -> float:
    """Ganancia por peso con el resultado real; NaN si falta el dato."""
    real = r.real or {}
    mercado, pick = value_feed.log_pick(r.mercado, r.lado, r.linea, r.home, r.away)
    stats = None
    if mercado == "Corners" and real.get("corners") is not None:
        stats = {"home": {"corners": real["corners"]}, "away": {}}
    elif mercado == "Tarjetas" and real.get("amarillas") is not None:
        stats = {"home": {"tarjetas_amarillas": real["amarillas"], "tarjetas_rojas": real["rojas"]}, "away": {}}
    elif not real.get("goles"):
        return np.nan
    x = tips_log.leg_outcome(mercado, pick, *(real.get("goles") or (0, 0)), stats=stats, home_team=r.home, away_team=r.away)
    return np.nan if x is None else 0.0 if x == tips_log.VOID else r.cuota - 1 if x else -1.0


def bets(since: str = "") -> tuple[pd.DataFrame, int]:
    """(una apuesta por partido: la mejor opción de la primera revisión que sirva, partidos mirados)."""
    catalog, filas, n = value_feed._catalog(), [], 0
    for m in matches():
        if m["kickoff"] >= since and not wrong_match(m, catalog):
            n += 1
            filas += detections(m, catalog)
    d = pd.DataFrame(filas)
    d["orden"] = d["ventaja"] ** 2 / (d["cuota_vista"] - 1)
    d = d.sort_values("orden", ascending=False).drop_duplicates(["fixture", "revision"])
    d = d[d["cuota"] * d["prob"] - 1 >= bank_plan.MIN_EDGE]  # a la media hora sigue valiendo la pena
    d = d.sort_values("revision", ascending=False).drop_duplicates("fixture")
    d["valor"] = d["cuota"] * d["prob_cierre"] - 1
    d["ganancia"] = [settle(r) for r in d.itertuples()]
    return d, n


def _league_days(ruta: Path, since: str, review: int) -> list[tuple[str, str, list[dict]]]:
    """[(día en Colombia, liga, opciones con ventaja)] de cada partido de un archivo."""
    codigo = {v.split(" (")[0]: k for k, v in config.PLAN_LEAGUES.items()}
    nombre = ruta.name[len("prepartido_"):-len(".jsonl.xz")]
    liga = codigo.get(nombre, nombre)
    if liga not in value_feed.TOURNAMENTS:
        return []
    catalog = value_feed._catalog()
    return [(to_bogota(m["kickoff"][:19] + "Z").date().isoformat(), liga,
             [r for r in detections(m, catalog, {review: CHECKS[review]})
              if not (r["casa"] == "BWIN" and r["mercado"] in ("Corners", "Tarjetas"))])
            for m in _read(ruta) if m["kickoff"] >= since and not wrong_match(m, catalog)]


@lru_cache(maxsize=1)
def _days(since: str = "", review: int = 180) -> dict[str, list[dict]]:
    """{día: opciones con ventaja} como las ve la app: las ligas que cubre y sin córners ni tarjetas de BWIN."""
    rutas, dias = sorted(DATA_DIR.glob("prepartido_*.jsonl.xz")), {}
    with ProcessPoolExecutor(4) as ex:  # una liga por proceso: tarda ~2 minutos en vez de 4
        for filas in ex.map(_league_days, rutas, [since] * len(rutas), [review] * len(rutas)):
            for dia, liga, opciones in filas:
                dias.setdefault(dia, {}).setdefault(liga, []).append(opciones)
    salida = {}
    for dia, ligas in sorted(dias.items()):
        usa = [x for x in ligas if x in value_feed.MAIN_LEAGUES]
        if sum(len(ligas[x]) for x in usa) < value_feed.FEW_MATCHES:
            usa += sorted((x for x in ligas if x not in usa), key=lambda x: -len(ligas[x]))[:value_feed.MAX_EXTRA]
        salida[dia] = [r for x in usa for opciones in ligas[x] for r in opciones]
    return salida


def replay(singles: bool = False, since: str = "", review: int = 180) -> pd.DataFrame:
    """El plan de la app día por día, con una revisión `review` minutos antes. Una fila por boleto."""
    filas = []
    for dia, vistas in _days(since, review).items():
        opciones, dato = [], {}
        for r in vistas:
            o = bank_plan.Option(r["liga"], r["inicio"], r["home"], r["away"], r["mercado"],
                                 f"{r['lado']} {r['linea']}", r["prob"], r["cuota_vista"], r["casa"])
            opciones.append(o)
            dato[id(o)] = pd.Series(r)
        for b in bank_plan.plan(opciones, 1_000_000, singles=singles):
            legs = [dato[id(o)] for o in b.legs]
            if any(l["cuota"] * l["prob"] - 1 < bank_plan.MIN_EDGE for l in legs):
                continue  # a la media hora ya no paga lo mínimo: no se apuesta
            pagos = [settle(l) + 1 for l in legs]
            filas.append({"dia": dia, "tipo": b.kind, "parte": b.stake / 1_000_000,
                          "cuota": float(np.prod([l["cuota"] for l in legs])),
                          "prob": float(np.prod([l["prob_cierre"] for l in legs])), "ganancia": float(np.prod(pagos)) - 1})
    return pd.DataFrame(filas)


def replay_summary(d: pd.DataFrame) -> dict:
    z = d["ganancia"].dropna()
    v = d["cuota"] * d["prob"] - 1
    return {"boletos": len(d), "días": d["dia"].nunique(), "cuota": round(d["cuota"].median(), 2),
            "acierto esperado %": round(100 * d["prob"].mean(), 1), "ganados": int((z > 0).sum()), "perdidos": int((z < 0).sum()),
            "valor al cierre %": round(100 * v.mean(), 1), "±": round(100 * v.sem(), 1),
            "real %": round(100 * z.mean(), 1), "± ": round(100 * z.sem(), 1)}


def summary(d: pd.DataFrame, by: str) -> pd.DataFrame:
    def fila(g):
        z = g["ganancia"].dropna()
        return pd.Series({"apuestas": len(g), "cuota": g["cuota"].median(), "ventaja vista %": 100 * g["ventaja"].mean(),
                          "valor al cierre %": 100 * g["valor"].mean(), "±": 100 * g["valor"].std() / len(g) ** .5,
                          "con resultado": len(z), "resultado real %": 100 * z.mean(), "± ": 100 * z.std() / max(len(z), 1) ** .5})
    return d.groupby(by).apply(fila).round(1)


if __name__ == "__main__":
    datos, partidos = bets(sys.argv[1] if len(sys.argv) > 1 else "")
    datos["periodo"] = np.where(datos["inicio"] >= "2026-09", "sep-dic", "ene-ago")
    datos["total"] = "todas"
    print(f"{partidos} partidos, {len(datos)} con apuesta")
    for por in ("total", "periodo", "casa", "mercado", "liga"):
        print(summary(datos, por).to_string(), "\n")
    print("El plan de la app, día por día (boletos):")
    print(pd.DataFrame({n: replay_summary(replay(s, sys.argv[1] if len(sys.argv) > 1 else ""))
                        for n, s in ((bank_plan.PLAN_NAME, False), (bank_plan.SINGLES_NAME, True))}).T.to_string())
