"""
Árbitro de cada partido (365scores) y qué tan estricto es con las tarjetas.
TARJETAS: solo información en la Jornada (no entra en el modelo). FALTAS: el
árbitro SÍ ajusta lo esperado en FOUL_LEAGUES (ver el bloque de faltas abajo).

Medido antes de agregarlo (27-dic-2026, cada árbitro solo con sus partidos
anteriores): entre árbitros suaves y estrictos hay ~0.5 tarjetas por partido,
pero la mejora de la predicción es chica y no concluyente (854 partidos de 5
ligas, log-loss +0.0039 ±0.0032; Premier no mejora; solo Serie A dio señal,
+0.018 ±0.008 en 194) y no le gana a la cuota de BWIN (385 partidos: "más" con
estrictos y "menos" con suaves, ROI -7% ±6). Volver a medir Serie A con más
partidos antes de usarlo para algo más.

Se guarda en data/tracking/events_365/referees.csv (un renglón por partido
jugado; lo alimenta events365 en cada corrida de la captura). Las tarjetas
salen de events.csv, así que todo se cruza por el id de partido de 365.

Descarga inicial de los partidos ya guardados:
    python -m src.referees
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import config, scores365

COLUMNS = ["game_id", "referee_id", "referee"]
MIN_GAMES = 8       # con menos partidos no se le pone etiqueta
PRIOR_GAMES = 20    # partidos "fantasma" al promedio: con pocos, el factor queda cerca de 1
STRICT, SOFT = 1.05, 0.95


def _path():
    from .events365 import DIR
    return DIR / "referees.csv"


def load() -> pd.DataFrame:
    ruta = _path()
    return pd.read_csv(ruta) if ruta.exists() else pd.DataFrame(columns=COLUMNS)


def from_game(game: dict | None) -> tuple[int | None, str]:
    """(id, nombre) del árbitro principal del detalle de un partido de 365."""
    for o in (game or {}).get("officials") or []:
        if o.get("id") and o.get("name"):
            return int(o["id"]), str(o["name"]).strip()
    return None, ""


def fetch(game_id: int) -> tuple[int | None, str]:
    """Árbitro designado de un partido por jugar (None si aún no se publica)."""
    return from_game((scores365._get("/game/", {"gameId": int(game_id)}) or {}).get("game"))


def profiles(games: pd.DataFrame, events: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    """Por árbitro (índice referee_id): partidos, promedio de tarjetas por
    partido y factor = tarjetas reales / esperadas según los equipos y la liga
    (1.10 = 10% más de lo esperado), acercado a 1 con pocos partidos."""
    columnas = ["partidos", "promedio", "factor"]
    if games.empty or events.empty or refs.empty:
        return pd.DataFrame(columns=columnas)
    # Un partido sin ningún evento es falta de datos, no un partido sin tarjetas.
    g = games[games["game_id"].isin(events["game_id"])].copy()
    # Como las cuenta la casa: la roja vale 2 (la segunda amarilla de un expulsado no viene aparte).
    valor = events["type"].map({"Yellow Card": 1, "Red Card": config.STAT_WEIGHT["tarjetas_rojas"]}).dropna()
    tarjetas = valor.groupby(events["game_id"]).sum()
    g["t"] = g["game_id"].map(tarjetas).fillna(0)
    media = g.groupby("competition")["t"].transform("mean")
    # Cuántas tarjetas hay en los partidos de cada equipo frente a su liga (encogido).
    lados = pd.concat([g.assign(equipo=g[c], media=media)[["competition", "equipo", "t", "media"]]
                       for c in ("home_team", "away_team")])
    s = lados.groupby(["competition", "equipo"]).agg(t=("t", "sum"), n=("t", "size"), media=("media", "first"))
    fuerza = ((s["t"] + 15 * s["media"]) / ((s["n"] + 15) * s["media"])).to_dict()
    g["esperado"] = [m * fuerza.get((c, h), 1) * fuerza.get((c, a), 1)
                     for m, c, h, a in zip(media, g["competition"], g["home_team"], g["away_team"])]
    g["media"] = media
    d = g.merge(refs.dropna(subset=["referee_id"])[["game_id", "referee_id"]], on="game_id")
    r = d.groupby("referee_id").agg(partidos=("t", "size"), promedio=("t", "mean"), t=("t", "sum"),
                                    esperado=("esperado", "sum"), media=("media", "mean"))
    fantasma = PRIOR_GAMES * r["media"]
    r["factor"] = (r["t"] + fantasma) / (r["esperado"] + fantasma)
    r.index = r.index.astype(int)
    return r[columnas]


def label(factor: float, partidos: int) -> str:
    if partidos < MIN_GAMES:
        return "pocos partidos"
    return "estricto" if factor >= STRICT else "suave" if factor <= SOFT else "medio"


def describe(referee_id: int | None, name: str, perfiles: pd.DataFrame) -> str:
    """Texto de la celda: 'Michael Oliver · suave · 3.6 tarj. en 40 partidos'."""
    if not name:
        return "Sin designar"
    if referee_id is None or referee_id not in perfiles.index:
        return f"{name} · sin historial"
    p = perfiles.loc[referee_id]
    n = int(p["partidos"])
    return f"{name} · {label(p['factor'], n)} · {p['promedio']:.1f} tarj. en {n} partido{'s' if n != 1 else ''}"


# --- Faltas: el árbitro entra en el modelo (dic-2026) ------------------------------
# Medido con el modelo de la app en 1.667 partidos (cada árbitro solo con sus
# partidos anteriores): log-loss del total de faltas +0.0132 ±0.0023, y barajando
# los árbitros 100 veces nunca se acerca. Por liga: COL +0.021, SA +0.022, PD
# +0.010; Premier dudosa, Francia no concluyente y Alemania nada: por eso solo
# estas tres. No hay cuotas de faltas guardadas: no se sabe si le gana a la casa.
FOUL_LEAGUES = ("COL", "SA", "PD")
DESIGNATED_DAYS = 8           # hasta cuántos días antes se busca el designado
_DESIGNATED: dict = {}        # liga -> (vence, [{home_team, away_team, commence_time, referee_id, referee}])
_FOULS: dict = {}             # liga -> (versión de los archivos, perfiles)
_LOCK = threading.Lock()


def _designated(competition: str) -> list[dict]:
    """Partidos próximos (o en juego) de la liga con su árbitro. Se recuerda 1
    hora; si 365 no respondió, solo 5 minutos."""
    with _LOCK:
        vence, partidos = _DESIGNATED.get(competition, (0, []))
        if time.time() < vence:
            return partidos
        ahora = datetime.now(timezone.utc)
        desde, hasta = ((ahora + d).strftime("%Y-%m-%dT%H:%M:%SZ")
                        for d in (timedelta(hours=-4), timedelta(days=DESIGNATED_DAYS)))
        juegos = scores365.games(competition, desde, hasta)
        with ThreadPoolExecutor(max_workers=5) as pool:
            arbitros = list(pool.map(lambda g: fetch(g["id"]), juegos))
        partidos = [{"home_team": (g.get("homeCompetitor") or {}).get("name") or "",
                     "away_team": (g.get("awayCompetitor") or {}).get("name") or "",
                     "commence_time": scores365._utc(g.get("startTime")), "referee_id": i, "referee": n}
                    for g, (i, n) in zip(juegos, arbitros)]
        _DESIGNATED[competition] = (time.time() + (3600 if partidos else 300), partidos)
        return partidos


def foul_table(matches: pd.DataFrame, expected: list[float]) -> pd.DataFrame:
    """Por árbitro: partidos, promedio de faltas y factor = reales / esperadas,
    acercado a 1 con pocos partidos. `matches`: referee_id y t (faltas del partido)."""
    d = matches.assign(mu=expected).dropna(subset=["referee_id", "t"])
    r = d.groupby("referee_id").agg(partidos=("t", "size"), promedio=("t", "mean"), t=("t", "sum"),
                                    mu=("mu", "sum"), media=("mu", "mean"))
    fantasma = PRIOR_GAMES * r["media"]
    r["factor"] = (r["t"] + fantasma) / (r["mu"] + fantasma)
    r.index = r.index.astype(int)
    return r[["partidos", "promedio", "factor"]]


def foul_profiles(competition: str) -> pd.DataFrame:
    """foul_table de la liga con todo su historial guardado."""
    from . import events365, match_stats_log, odds_api
    from . import special_markets as sm
    from . import totals_model as tm

    version = tuple(p.stat().st_mtime if p.exists() else 0
                    for p in (match_stats_log.LOG_PATH, _path(), events365.GAMES_PATH))
    if _FOULS.get(competition, (None,))[0] == version:
        return _FOULS[competition][1]
    d = sm.stat_totals_frame()
    d = d[d["competition"] == competition].dropna(subset=["fal_home", "fal_away"]).copy() if not d.empty else d
    s = tm.fit(d, "fal") if not d.empty else None
    tabla = pd.DataFrame(columns=["partidos", "promedio", "factor"])
    if s is not None:
        g = events365.load_games()
        g = g[g["competition"] == competition].merge(load().dropna(subset=["referee_id"]), on="game_id")
        por_dia = {dia: x.rename(columns={"start_utc": "commence_time"}).to_dict("records")
                   for dia, x in g.groupby(g["start_utc"].str[:10])}
        enlaces = [odds_api.find_event(por_dia.get(u[:10], []), h, a, u)
                   for u, h, a in zip(d["utc_date"], d["home_team"], d["away_team"])]
        d["referee_id"] = [e["referee_id"] if e else None for e in enlaces]
        d["t"] = d["fal_home"] + d["fal_away"]
        d = d[d["t"] >= 8]  # menos de 8 faltas en un partido es un dato incompleto
        tabla = foul_table(d, [tm.expected_total(s, h, a) for h, a in zip(d["home_team"], d["away_team"])])
    _FOULS[competition] = (version, tabla)
    return tabla


def _find(partidos: list[dict], home: str, away: str) -> dict | None:
    """El partido por nombres, sin la fecha. Si el nombre de un equipo es muy
    distinto en 365 ('Athletic Club' / 'Athletic Bilbao', 'Deportivo Alavés' /
    'Alaves'), vale el del rival, pero solo si apunta a un único partido."""
    from . import odds_api

    ev = odds_api.find_event(partidos, home, away, "")
    if ev:
        return ev
    posibles = [p for p in partidos if odds_api._match_score(p, home, away, home, away) >= 0.9]
    return posibles[0] if len(posibles) == 1 else None


def foul_factor(competition: str, home: str, away: str) -> float:
    """Por cuánto multiplicar las faltas esperadas del partido por jugar según su
    árbitro. 1.0 si la liga no está en FOUL_LEAGUES, no hay designado, tiene
    menos de MIN_GAMES partidos o 365 no responde."""
    if competition not in FOUL_LEAGUES:
        return 1.0
    try:
        ev = _find(_designated(competition), home, away)
        if not ev or ev["referee_id"] is None:
            return 1.0
        perfiles = foul_profiles(competition)
        if ev["referee_id"] not in perfiles.index:
            return 1.0
        p = perfiles.loc[ev["referee_id"]]
        return float(p["factor"]) if p["partidos"] >= MIN_GAMES else 1.0
    except Exception:  # sin árbitro el modelo queda como antes; nunca debe tumbar Tips
        return 1.0


def describe_fouls(referee_id: int | None, perfiles: pd.DataFrame) -> str:
    """' · faltas: pita mucho, 26.9 en 41' para agregar a describe(); '' sin historial."""
    if referee_id is None or perfiles.empty or referee_id not in perfiles.index:
        return ""
    p = perfiles.loc[referee_id]
    n = int(p["partidos"])
    tipo = {"estricto": "pita mucho", "suave": "deja jugar"}.get(label(p["factor"], n), label(p["factor"], n))
    return f" · faltas: {tipo}, {p['promedio']:.1f} por partido en {n}"


def backfill(workers: int = 6) -> int:
    """Baja el árbitro de los partidos de games.csv que falten. Los que 365 no
    informa se guardan vacíos, para no volver a pedirlos."""
    from . import events365

    ya = set(load()["game_id"].astype(int))
    pendientes = [i for i in events365.load_games()["game_id"].astype(int) if i not in ya]
    print(f"{len(pendientes)} partidos por bajar", flush=True)

    def uno(gid):
        g = (scores365._get("/game/", {"gameId": gid}) or {}).get("game")
        return None if g is None else dict(zip(COLUMNS, (gid, *from_game(g))))

    total = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(pendientes), 300):  # por tandas: si se corta, no se pierde todo
            filas = [f for f in pool.map(uno, pendientes[i:i + 300]) if f]
            append(filas)
            total += len(filas)
            print(f"  {total} guardados", flush=True)
    return total


def append(rows: list[dict]) -> None:
    if not rows:
        return
    ruta = _path()
    nuevo = pd.DataFrame(rows, columns=COLUMNS)
    nuevo["referee_id"] = nuevo["referee_id"].astype("Int64")
    nuevo.to_csv(ruta, mode="a", header=not ruta.exists(), index=False)


if __name__ == "__main__":
    print(f"Listo: {backfill()} partidos.")
