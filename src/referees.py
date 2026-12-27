"""
Árbitro de cada partido (365scores) y qué tan estricto es con las tarjetas.
Pedido del usuario, dic-2026: SOLO información en la Jornada, no entra en el
modelo, en Tips ni en el plan del día.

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

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import scores365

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
    tarjetas = events[events["type"].isin(["Yellow Card", "Red Card"])].groupby("game_id").size()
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
