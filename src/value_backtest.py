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

import numpy as np
import pandas as pd

from . import bank_plan, tips_log, value_feed
from .oddspapi_data import DATA_DIR, GRID, PREMATCH_DIR

# minuto en que se detecta -> minuto en que se apuesta
CHECKS = {720: 690, 360: 330, 180: 150, 90: 60}
BOOKS = {"rushbet.co": "Rushbet", "bwin": "BWIN"}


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


def matches():
    for ruta in sorted(DATA_DIR.glob("prepartido_*.jsonl.xz")):
        for linea in lzma.decompress(ruta.read_bytes()).decode("utf-8").splitlines():
            yield json.loads(linea)


def _at(precios: dict, i: int) -> dict[int, dict[int, dict]]:
    """Cuotas de una casa en el momento i de GRID, con la forma que espera value_feed."""
    salida: dict = {}
    for k, serie in precios.items():
        if serie[i] > 1:
            mid, oid = k.split(":")
            salida.setdefault(int(mid), {})[int(oid)] = {"price": serie[i]}
    return salida


def detections(m: dict, catalog: dict) -> list[dict]:
    """Opciones con ventaja de un partido en cada revisión (antes de elegir una)."""
    pin = m["odds"]["pinnacle"]
    cierre = value_feed.fair_table(_at(pin, GRID.index(1)), catalog)
    filas = []
    for t, t2 in CHECKS.items():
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
        if m["kickoff"] >= since:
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
