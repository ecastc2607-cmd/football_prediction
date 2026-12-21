"""
Copas nacionales (dic-2026, pedido del usuario): Copa del Rey, FA Cup, EFL
Cup, Coppa Italia, DFB-Pokal y Coupe de France.

Historial desde 365scores (temporada 2022/23 en adelante): los partidos de
copa y, para saber la categoría de cada equipo y su fuerza, los de primera y
segunda división de cada país. Se guarda en data/tracking/domestic_cups/
(un CSV por competición de 365) y se identifica a los equipos por su id de
365 (no por el nombre, que cambia entre fuentes).

En las eliminatorias, el marcador que cuenta para las apuestas es el de los
90 minutos: en los partidos con prórroga o penales se toma de la etapa
"End of 90 Minutes" del detalle del partido.

Estadísticas (dic-2026): corners, tiros, tarjetas, faltas, fueras de juego y
paradas de cada partido terminado, en stats_{id}.csv (una consulta por
partido; solo se bajan los que faltan).

Uso:
    python -m src.domestic_cups            # baja / completa el historial y las estadísticas
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from . import config, scores365

DATA_DIR = config.ROOT_DIR / "data" / "tracking" / "domestic_cups"
DESDE = date(2022, 7, 1)

# Copa -> (id 365, nombre, país, liga de primera de la que salen las fuerzas)
CUPS = {
    "CDR": (13, "Copa del Rey", "PD"),
    "FAC": (8, "FA Cup", "PL"),
    "EFL": (9, "EFL Cup", "PL"),
    "CIT": (20, "Coppa Italia", "SA"),
    "DFB": (28, "DFB-Pokal", "BL1"),
    "CDF": (37, "Coupe de France", "FL1"),
    # Supercopas (dic-2026, pedido del usuario): un partido o un minitorneo al año
    # entre equipos de primera. Mismo modelo que las copas.
    "SCE": (15, "Supercopa de España", "PD"),
    "CSH": (10, "Community Shield", "PL"),
    "SCI": (23, "Supercoppa Italiana", "SA"),
    "DFS": (32, "DFL-Supercup", "BL1"),
    "TDC": (40, "Trophée des Champions", "FL1"),
}
# Supercopa -> copa de su país: con tan pocos partidos no tienen ajuste propio de
# estadísticas (cup_stats), usan el de esa copa.
SUPERCUP_OF = {"SCE": "CDR", "CSH": "FAC", "SCI": "CIT", "DFS": "DFB", "TDC": "CDF"}
# Se juegan en sede fija o en el extranjero (Riad, Wembley...): sin ventaja de
# local. La DFL-Supercup se juega en la cancha del campeón: esa sí la tiene.
NEUTRAL = {"SCE", "CSH", "SCI", "TDC"}
# Liga del proyecto -> (id 365 de primera, id 365 de segunda)
LEAGUE_TIERS = {"PL": (7, 1), "PD": (11, 12), "SA": (17, 18), "BL1": (25, 26), "FL1": (35, 36)}

COLUMNS = ["game_id", "comp_id", "fecha", "temporada", "ronda", "home_id", "away_id", "home", "away",
           "hg", "ag", "hg90", "ag90", "estado"]


def season_of(d: date | str) -> int:
    """Año de inicio de la temporada europea (julio a junio)."""
    d = pd.Timestamp(d)
    return d.year if d.month >= 7 else d.year - 1


def _months(desde: date, hasta: date):
    m = date(desde.year, desde.month, 1)
    while m <= hasta:
        siguiente = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
        yield m, min(siguiente - timedelta(days=1), hasta)
        m = siguiente


def _score(c: dict):
    v = (c or {}).get("score")
    return None if v is None or v < 0 else float(v)


def _fetch_month(comp_id: int, ini: date, fin: date) -> list[dict]:
    data = None
    for intento in range(3):
        data = scores365._get("/games/", {"competitions": comp_id, "startDate": ini.strftime("%d/%m/%Y"),
                                          "endDate": fin.strftime("%d/%m/%Y")})
        if data is not None:
            break
        time.sleep(2 * (intento + 1))
    filas = []
    for g in (data or {}).get("games", []):
        if g.get("competitionId") != comp_id:
            continue
        h, a = g.get("homeCompetitor") or {}, g.get("awayCompetitor") or {}
        filas.append({
            "game_id": g.get("id"), "comp_id": comp_id, "fecha": scores365._utc(g.get("startTime")),
            "temporada": season_of(str(g.get("startTime"))[:10]), "ronda": g.get("roundName") or g.get("stageName"),
            "home_id": h.get("id"), "away_id": a.get("id"), "home": h.get("name"), "away": a.get("name"),
            "hg": _score(h), "ag": _score(a), "hg90": None, "ag90": None,
            "estado": g.get("shortStatusText") or g.get("statusText"),
        })
    return filas


def _score_90(game_id: int):
    g = (scores365._get("/game/", {"gameId": game_id}) or {}).get("game", {})
    st = next((s for s in g.get("stages") or [] if s.get("id") == 9), None)
    return (st.get("homeCompetitorScore"), st.get("awayCompetitorScore")) if st else (None, None)


def path_for(comp_id: int):
    return DATA_DIR / f"games_{comp_id}.csv"


def load(comp_id: int) -> pd.DataFrame:
    p = path_for(comp_id)
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=COLUMNS)


def update(comp_ids: list[int] | None = None, desde: date = DESDE, hasta: date | None = None,
           refetch_days: int = 45) -> dict[int, int]:
    """Baja los meses que faltan de cada competición (y vuelve a bajar los
    últimos `refetch_days` días, que pueden tener partidos recién jugados)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    hasta = hasta or datetime.now(timezone.utc).date()
    ids = comp_ids or ([c[0] for c in CUPS.values()] + [i for par in LEAGUE_TIERS.values() for i in par])
    salida = {}
    for comp_id in ids:
        viejo = load(comp_id)
        inicio = desde
        if not viejo.empty:
            ultimo = pd.to_datetime(viejo["fecha"], utc=True, errors="coerce").max()
            if pd.notna(ultimo):
                inicio = max(desde, (ultimo - timedelta(days=refetch_days)).date())
        meses = list(_months(inicio, hasta))
        with ThreadPoolExecutor(max_workers=3) as pool:
            filas = [f for mes in pool.map(lambda m: _fetch_month(comp_id, *m), meses) for f in mes]
        nuevo = pd.DataFrame(filas, columns=COLUMNS)
        todo = pd.concat([viejo, nuevo], ignore_index=True).drop_duplicates("game_id", keep="last")
        # Marcador de 90' (las eliminatorias con prórroga o penales).
        todo["hg90"] = todo["hg90"].astype(float)
        todo["ag90"] = todo["ag90"].astype(float)
        fin = todo["hg"].notna() & todo["ag"].notna()
        normal = fin & todo["estado"].astype(str).isin(["Ended", "FT"])
        todo.loc[normal & todo.hg90.isna(), "hg90"] = todo.loc[normal & todo.hg90.isna(), "hg"]
        todo.loc[normal & todo.ag90.isna(), "ag90"] = todo.loc[normal & todo.ag90.isna(), "ag"]
        prorroga = fin & ~normal & todo.hg90.isna() & todo["estado"].astype(str).str.contains("ET|Pen|AET", case=False)
        if prorroga.any():
            with ThreadPoolExecutor(max_workers=3) as pool:
                res = list(pool.map(lambda gid: _score_90(int(gid)), todo.loc[prorroga, "game_id"]))
            todo.loc[prorroga, ["hg90", "ag90"]] = res
        todo.sort_values("fecha").to_csv(path_for(comp_id), index=False)
        salida[comp_id] = len(todo)
        print(f"{comp_id}: {len(todo)} partidos ({len(nuevo)} bajados, {int(prorroga.sum())} con prórroga)", flush=True)
    return salida


# --- Estadísticas por partido ------------------------------------------------------

STAT_KEYS = ["corners", "remates_a_puerta", "remates_totales", "faltas", "tarjetas_amarillas",
             "tarjetas_rojas", "fueras_de_juego", "atajadas"]
STAT_COLUMNS = ["game_id"] + [f"{k}_{lado}" for lado in ("home", "away") for k in STAT_KEYS]


def stats_path(comp_id: int):
    return DATA_DIR / f"stats_{comp_id}.csv"


def load_stats(comp_id: int) -> pd.DataFrame:
    p = stats_path(comp_id)
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=STAT_COLUMNS)


def _stats_row(game_id: int) -> dict:
    from .stats365_backfill import _stats

    fila = {"game_id": game_id}
    s = None
    for intento in range(3):
        try:
            s = _stats(game_id)
            break
        except Exception:
            time.sleep(2 * (intento + 1))
    for lado in ("home", "away"):
        for k in STAT_KEYS:
            fila[f"{k}_{lado}"] = (s or {}).get(lado, {}).get(k)
    return fila


def update_stats(comp_ids: list[int] | None = None, desde: str = "2025-01-01") -> None:
    """Estadísticas de los partidos terminados que todavía no están (los que
    365 no tiene quedan vacíos y no se vuelven a pedir)."""
    ids = comp_ids or ([c[0] for c in CUPS.values()] + [i for par in LEAGUE_TIERS.values() for i in par])
    for comp_id in ids:
        juegos = load(comp_id)
        juegos = juegos[juegos.hg.notna() & (juegos.fecha >= desde)]
        viejo = load_stats(comp_id)
        faltan = sorted(set(juegos.game_id.astype(int)) - set(viejo.game_id.astype(int)))
        if not faltan:
            continue
        nuevas = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, fila in enumerate(pool.map(_stats_row, faltan)):
                nuevas.append(fila)
                if (i + 1) % 400 == 0:  # guarda por partes: si se corta, no se pierde lo bajado
                    pd.concat([viejo, pd.DataFrame(nuevas, columns=STAT_COLUMNS)]).to_csv(stats_path(comp_id), index=False)
        todo = pd.concat([viejo, pd.DataFrame(nuevas, columns=STAT_COLUMNS)], ignore_index=True)
        todo.drop_duplicates("game_id", keep="last").to_csv(stats_path(comp_id), index=False)
        con = pd.DataFrame(nuevas)["corners_home"].notna().sum()
        print(f"stats {comp_id}: +{len(nuevas)} partidos ({con} con estadísticas)", flush=True)


if __name__ == "__main__":
    update()
    update_stats()
