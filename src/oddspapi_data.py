"""
Descargas de OddsPapi (Rushbet CO, BetPlay) guardadas en el repositorio para no
gastar dos veces las 250 consultas del mes (decisión del usuario, dic-2026).

Todo lo que cuesta consulta pasa por `cached()`: si el archivo ya existe, no se
vuelve a pedir. El historial de cuotas (/historical-odds) no gasta consultas,
pero solo sirve para partidos terminados y admite una llamada cada 3 segundos.
"""
from __future__ import annotations

import gzip
import json
import time

import requests

from . import config
from .oddspapi import BASE_URL, api_key

DATA_DIR = config.ROOT_DIR / "data" / "external" / "oddspapi"
SOCCER = 10
BOOKS = ("rushbet.co", "betplay")


class OddsPapiError(RuntimeError):
    """Error del API; el mensaje nunca lleva la URL (contiene la clave)."""


def get(path: str, **params):
    """Una llamada al API. Lanza OddsPapiError con el código, sin la URL."""
    clave = api_key()
    if not clave:
        raise OddsPapiError("Falta ODDSPAPI_KEY")
    for _ in range(3):
        try:
            r = requests.get(f"{BASE_URL}{path}", params={**params, "apiKey": clave}, timeout=60)
        except requests.RequestException:
            raise OddsPapiError(f"{path}: sin conexión") from None
        if r.status_code == 429 and "RATE_LIMITED" in r.text:
            time.sleep(4)
            continue
        break
    if not r.ok:
        raise OddsPapiError(f"{path}: error {r.status_code} {r.text[:200].replace(clave, '***')}")
    return r.json()


def cached(nombre: str, path: str, **params):
    """Respuesta guardada en data/external/oddspapi/<nombre>.json.gz, o pedida una sola vez."""
    ruta = DATA_DIR / f"{nombre}.json.gz"
    if ruta.exists():
        with gzip.open(ruta, "rt", encoding="utf-8") as f:
            return json.load(f)
    datos = get(path, **params)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False)
    tmp.replace(ruta)
    return datos


# --- Historial de Rushbet de los partidos que ya tenemos con fotos de BWIN en vivo ----

TOURNAMENTS = {"PL": 17, "PD": 8, "SA": 23, "BL1": 35, "FL1": 34, "PPL": 238, "CL": 7, "EL": 679, "ECL": 34480}
# marketId -> {outcomeId: clave de odds_api.PRICE_KEYS} (de /markets, fútbol, 90 minutos)
OUTCOMES = {
    "101": {"101": "home", "102": "draw", "103": "away"},
    "1010": {"1010": "over", "1011": "under"},
    "104": {"104": "btts_yes", "105": "btts_no"},
    "101902": {"101902": "dc_1x", "101903": "dc_12", "101904": "dc_x2"},
}
HISTORY_DIRS = {"rushbet.co": DATA_DIR / "rushbet", "pinnacle": DATA_DIR / "pinnacle"}
HISTORY_EVERY = 3.1  # segundos entre llamadas a /historical-odds (límite del API: 3)


def compact(resp: dict, book: str, kickoff: str) -> dict:
    """{clave: [[segundos desde el inicio, cuota, activa 0/1], ...]} en orden de tiempo."""
    from datetime import datetime

    def seg(t):
        return round((datetime.fromisoformat(t[:19]) - datetime.fromisoformat(kickoff[:19])).total_seconds())

    mercados = ((resp.get("bookmakers") or {}).get(book) or {}).get("markets") or {}
    salida = {}
    for mid, outs in OUTCOMES.items():
        for oid, clave in outs.items():
            jug = ((mercados.get(mid) or {}).get("outcomes") or {}).get(oid, {}).get("players") or {}
            filas = [[seg(x["createdAt"]), x["price"], int(bool(x["active"]))] for x in jug.get("0") or [] if x.get("price")]
            if filas:
                salida[clave] = sorted(filas, key=lambda f: f[0])
    return salida


def matched_fixtures() -> list[dict]:
    """Partidos de OddsPapi que también están en live_odds_snapshots: [{fixture, event_id, code}]."""
    import pandas as pd

    from . import odds_api

    lv = pd.read_csv(config.ROOT_DIR / "data" / "tracking" / "live_odds_snapshots.csv",
                     usecols=["competition", "event_id", "commence_time", "home_team", "away_team"]).drop_duplicates("event_id")
    salida = []
    for code in TOURNAMENTS:
        ruta = DATA_DIR / f"fixtures_{code}.json.gz"
        if not ruta.exists():
            continue
        eventos = [{"commence_time": f["startTime"][:19] + "Z", "home_team": f["participant1Name"],
                    "away_team": f["participant2Name"], "fixture": f} for f in cached(f"fixtures_{code}", "")]
        for r in lv[lv["competition"] == code].itertuples():
            m = odds_api.find_event(eventos, r.home_team, r.away_team, r.commence_time)
            if m:
                salida.append({"fixture": m["fixture"], "event_id": r.event_id, "code": code})
    return salida


def download_history(book: str = "rushbet.co") -> None:
    """Baja lo que falte (no gasta consultas). Se puede cortar y volver a correr."""
    import random

    carpeta = HISTORY_DIRS[book]
    carpeta.mkdir(parents=True, exist_ok=True)
    pend = [p for p in matched_fixtures() if not (carpeta / f"{p['event_id'].split(':')[-1]}.json.gz").exists()]
    random.Random(7).shuffle(pend)  # así lo bajado a medias sigue siendo una muestra pareja
    print(f"{len(pend)} partidos por bajar", flush=True)
    malos = 0
    for i, p in enumerate(pend, 1):
        t0, f = time.time(), p["fixture"]
        try:
            resp = get("/historical-odds", fixtureId=f["fixtureId"], bookmakers=book)
            datos = {"event_id": p["event_id"], "code": p["code"], "fixtureId": f["fixtureId"],
                     "kickoff": f["startTime"], "home": f["participant1Name"], "away": f["participant2Name"],
                     "odds": compact(resp, book, f["startTime"])}
            ruta = carpeta / f"{p['event_id'].split(':')[-1]}.json.gz"
            tmp = ruta.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as fh:
                json.dump(datos, fh, ensure_ascii=False, separators=(",", ":"))
            tmp.replace(ruta)
            malos = 0
        except OddsPapiError as e:
            malos += 1
            print(f"{f['participant1Name']} - {f['participant2Name']}: {e}", flush=True)
            if malos >= 8:
                print("Demasiados errores seguidos: se detiene.", flush=True)
                return
        if i % 50 == 0:
            print(f"{i}/{len(pend)}", flush=True)
        time.sleep(max(0.0, HISTORY_EVERY - (time.time() - t0)))
    print("Listo.", flush=True)


# --- Prepartido de tres casas en todos los mercados en común ---------------------------
# Pregunta (dic-2026): apostando solo cuando BWIN o Rushbet pagan más que el precio justo
# de Pinnacle, ¿hay ventaja, en qué ligas y en qué mercados? Se guarda la cuota de cada
# opción en unos momentos fijos antes del inicio (GRID), no toda la serie: pesa mucho menos.
# Los pares separados por 30 min sirven para simular que la apuesta se hace media hora
# después de detectarla, si la cuota sigue ahí (OddsPapi ve a Rushbet con retraso).

LEAGUES = {**TOURNAMENTS, "Colombia": 241, "Argentina": 155, "Brasil": 325, "Chile": 27665, "Ecuador": 240,
           "Perú": 406, "Uruguay": 278, "Paraguay": 693, "Bolivia": 33980, "Suecia": 40, "Noruega": 20,
           "Finlandia": 41, "Irlanda": 192, "Polonia": 202, "Croacia": 170, "Rumania": 152,
           "Corea del Sur": 410, "Japón 2": 402,
           "Championship": 18, "League One": 24, "Bélgica": 38, "Escocia": 36, "Serie B": 53, "Turquía": 52,
           "Egipto": 808, "Arabia Saudita": 955, "Emiratos": 971, "Marruecos": 937, "Tailandia": 1032, "Copa de Turquía": 96}
PREMATCH_DIR = DATA_DIR / "prepartido"
PREMATCH_BOOKS = ("pinnacle", "rushbet.co", "bwin")
PREMATCH_SAMPLE = 35  # partidos por liga poco común
GRID = (2880, 2850, 1440, 1410, 720, 690, 360, 330, 180, 150, 90, 60, 30, 1)  # minutos antes del inicio


def grid_prices(resp: dict, book: str, kickoff: str) -> dict:
    """{"mercado:opción": [cuota activa en cada momento de GRID, o 0]} de una casa."""
    import bisect
    from datetime import datetime

    ko = datetime.fromisoformat(kickoff[:19])
    salida = {}
    for mid, m in (((resp.get("bookmakers") or {}).get(book) or {}).get("markets") or {}).items():
        for oid, o in (m.get("outcomes") or {}).items():
            filas = sorted((datetime.fromisoformat(x["createdAt"][:19]), x["price"] or 0, bool(x["active"]))
                           for x in (o.get("players") or {}).get("0") or [])
            tiempos = [(f[0] - ko).total_seconds() / 60 for f in filas]
            fila = []
            for g in GRID:
                j = bisect.bisect_right(tiempos, -g) - 1
                fila.append(filas[j][1] if j >= 0 and filas[j][2] else 0)
            if any(fila):
                salida[f"{mid}:{oid}"] = fila
    return salida


def _fixtures(liga: str) -> list[dict]:
    """Partidos terminados de 2026 de una liga (1 consulta la primera vez, después guardada)."""
    f = cached(f"fixtures_T{LEAGUES[liga]}", "/fixtures", tournamentId=LEAGUES[liga], statusId=2,
               **{"from": "2026-01-15T00:00:00Z", "to": "2026-12-22T00:00:00Z"})
    return sorted(f, key=lambda x: x["fixtureId"])


def download_prematch(ligas: list[str] | None = None, desde: str = "", muestra: int = 150) -> None:
    """Historial gratis de las tres casas. Reanudable. Primero mezcla los partidos con foto
    de BWIN y las ligas poco comunes; al final, el resto de las ligas principales.
    Con `ligas`: solo esas, hasta `muestra` partidos al azar de cada una a partir de `desde`."""
    import random

    PREMATCH_DIR.mkdir(parents=True, exist_ok=True)
    azar = random.Random(7)
    primero = [(p["code"], p["fixture"]) for p in matched_fixtures()] if not ligas else []
    resto = []
    for liga in ligas or LEAGUES:
        try:
            f = _fixtures(liga)
        except OddsPapiError as e:
            print(f"{liga}: {e}", flush=True)
            time.sleep(1.2)
            continue
        if ligas:
            f = [x for x in f if x["startTime"] >= desde]
            primero += [(liga, x) for x in azar.sample(f, min(muestra, len(f)))]
        elif liga in TOURNAMENTS:
            resto += [(liga, x) for x in f]
        else:
            primero += [(liga, x) for x in azar.sample(f, min(PREMATCH_SAMPLE, len(f)))]
        print(f"{liga}: {len(f)} partidos", flush=True)
        time.sleep(1.2)
    azar.shuffle(primero)
    azar.shuffle(resto)
    vistos, pend = set(), []
    for liga, f in primero + resto:
        if f["fixtureId"] not in vistos and not (PREMATCH_DIR / f"{f['fixtureId']}.json.gz").exists():
            pend.append((liga, f))
        vistos.add(f["fixtureId"])
    print(f"{len(pend)} partidos por bajar", flush=True)
    malos = 0
    for i, (liga, f) in enumerate(pend, 1):
        t0 = time.time()
        try:
            resp = get("/historical-odds", fixtureId=f["fixtureId"], bookmakers=",".join(PREMATCH_BOOKS))
            casas = {b: grid_prices(resp, b, f["startTime"]) for b in PREMATCH_BOOKS}
            # Solo mercados que también tiene Pinnacle: sin referencia no hay precio justo.
            comunes = {k.split(":")[0] for k in casas["pinnacle"]}
            casas = {b: {k: v for k, v in c.items() if k.split(":")[0] in comunes} for b, c in casas.items()}
            datos = {"liga": liga, "fixtureId": f["fixtureId"], "kickoff": f["startTime"],
                     "home": f["participant1Name"], "away": f["participant2Name"], "odds": casas}
            ruta = PREMATCH_DIR / f"{f['fixtureId']}.json.gz"
            tmp = ruta.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as fh:
                json.dump(datos, fh, ensure_ascii=False, separators=(",", ":"))
            tmp.replace(ruta)
            malos = 0
        except OddsPapiError as e:
            malos += "404" not in str(e)  # sin historial de ese partido: no es una falla del servicio
            print(f"{liga} {f['participant1Name']}: {str(e)[:120]}", flush=True)
            if malos >= 20:
                print("Demasiados errores seguidos: se detiene.", flush=True)
                return
            time.sleep(5 * malos)
        if i % 100 == 0:
            print(f"{i}/{len(pend)}", flush=True)
        time.sleep(max(0.0, HISTORY_EVERY - (time.time() - t0)))
    print("Listo.", flush=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["prepartido"]:  # prepartido [desde AAAA-MM-DD liga liga ...]
        download_prematch(sys.argv[3:] or None, "".join(sys.argv[2:3]))
        raise SystemExit
    for casa in sys.argv[1:] or list(HISTORY_DIRS):
        print(casa, flush=True)
        download_history(casa)
