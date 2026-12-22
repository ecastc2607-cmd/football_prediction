"""
Valor contra el cierre de cada tip (dic-2026, pedido del usuario).

    valor = cuota del tip x probabilidad de cierre sin margen - 1

La cuota de cierre (la última antes del partido) es el mejor estimador público de
la probabilidad real: en 7.345 partidos de las 5 grandes ligas tuvo menos error que
las cuotas anteriores. Un tip que se toma a mejor precio que el justo de cierre
tiene valor aunque ese día falle, y al revés. Sirve porque necesita muchos menos
tips que la ganancia para saber si una regla es buena: en los primeros tips el error
de la ganancia era ±7 puntos y el de esta medida, menos de ±1.

Cuotas de cierre: events_365/special_odds.csv (la última de BWIN antes del inicio, de
partidos terminados; coincide con la última foto previa en ~99% de los casos). Si el
partido no está ahí, la última foto de odds_snapshots.csv (solo 1X2, doble
oportunidad, goles 2.5 y ambos anotan). Los tips en vivo no se miden.
"""
from __future__ import annotations

import math

import pandas as pd

from . import bet_analyzer as ba
from . import config
from .odds_api import find_event
from .tips_log import _line_pick

EVENTS_DIR = config.ROOT_DIR / "data" / "tracking" / "events_365"
SNAPSHOTS = config.ROOT_DIR / "data" / "tracking" / "odds_snapshots.csv"
# Si la cuota "final" se aparta tanto de una foto tomada en la última media hora, la
# final es de en vivo (~1% de los partidos): se usa la foto.
MAX_GAP = 0.10
FRESH_MINUTES = 30
MIN_TIPS = 30  # con menos, no se da veredicto

LINE_TOTALS = {"Goles": ba.LINE_GOALS, "Goles (otra línea)": ba.LINE_GOALS, "1er tiempo": 9, "Corners": 137,
               "Tiros al arco": 139, "Fueras de juego": 140, "Tarjetas": 141}
SNAP_KEYS = {"home": (ba.LINE_1X2, "1", None), "draw": (ba.LINE_1X2, "X", None), "away": (ba.LINE_1X2, "2", None),
             "dc_1x": (ba.LINE_DC, "1X", None), "dc_x2": (ba.LINE_DC, "X2", None),
             "over": (ba.LINE_GOALS, "Over", 2.5), "under": (ba.LINE_GOALS, "Under", 2.5),
             "btts_yes": (ba.LINE_BTTS, "Yes", None), "btts_no": (ba.LINE_BTTS, "No", None)}


def _fair(precios: dict, claves: list[tuple]) -> list[float] | None:
    """Probabilidades sin margen de un mercado completo; None si falta alguna cuota."""
    qs = [precios.get(k) for k in claves]
    if any(not q or not q > 1 for q in qs):
        return None
    try:
        return [float(p) for p in ba._power_devig([1 / q for q in qs])]
    except ValueError:
        return None


def closing(precios: dict, market: str, pick: str, home: str, away: str) -> tuple[float | None, float] | None:
    """(cuota de cierre del mismo pick, probabilidad de cierre sin margen) o None.
    En los que pueden devolverse (hándicap entero, empate no válido) la probabilidad
    es la de ganar cuando no se devuelve, igual que la que paga la cuota."""
    pick = str(pick or "").strip()
    x12 = [SNAP_KEYS[k] for k in ("home", "draw", "away")]
    if market in ("Resultado", "Doble oportunidad"):
        p = _fair(precios, x12)
        casos = ({"Local": ([0], x12[0]), "Empate": ([1], x12[1]), "Visitante": ([2], x12[2])} if market == "Resultado"
                 else {"1X": ([0, 1], SNAP_KEYS["dc_1x"]), "X2": ([1, 2], SNAP_KEYS["dc_x2"]),
                       "12": ([0, 2], (ba.LINE_DC, "12", None))})
        caso = casos.get(pick if market == "Resultado" else pick[:2])
        return (precios.get(caso[1]), sum(p[i] for i in caso[0])) if p and caso else None
    if market in LINE_TOTALS:
        lp = _line_pick(pick)
        if not lp:
            return None
        claves, i = [(LINE_TOTALS[market], o, lp[1]) for o in ("Over", "Under")], 0 if lp[0] == "Más" else 1
    elif market == "Ambos anotan":
        claves, i = [SNAP_KEYS["btts_yes"], SNAP_KEYS["btts_no"]], 0 if pick == "Sí" else 1
    elif market in ("Empate no válido", "Primer gol", "Hándicap asiático"):
        equipo, _, linea = pick.rpartition(" ") if market == "Hándicap asiático" else (pick, "", "")
        if equipo not in (home, away):
            return None
        local = equipo == home
        if market == "Primer gol":
            claves, i = [(7, o, None) for o in ("Home", "No Goal", "Away")], 0 if local else 2
        elif market == "Empate no válido":
            claves, i = [(ba.LINE_DNB, o, None) for o in ("Home", "Away")], 0 if local else 1
        else:
            try:
                linea = float(linea) * (1 if local else -1)  # la línea de 365 es la del local
            except ValueError:
                return None
            claves, i = [(ba.LINE_AH, o, linea) for o in ("Home", "Away")], 0 if local else 1
    else:
        return None
    p = _fair(precios, claves)
    return (precios[claves[i]], p[i]) if p else None


def _games() -> tuple[pd.DataFrame, dict[int, dict]]:
    """(partidos con competition/home_team/away_team/commence_time/game_id, {game_id: cuotas de cierre})."""
    juegos = pd.read_csv(EVENTS_DIR / "games.csv", usecols=["game_id", "competition", "start_utc", "home_team", "away_team"]) \
        .rename(columns={"start_utc": "commence_time"})
    cuotas = pd.read_csv(EVENTS_DIR / "special_odds.csv", usecols=["game_id", "line_type_id", "line", "option", "odds"],
                         low_memory=False)
    tipos = {ba.LINE_1X2, ba.LINE_DC, ba.LINE_BTTS, ba.LINE_DNB, ba.LINE_AH, 7, *LINE_TOTALS.values()}
    cuotas = cuotas[cuotas["line_type_id"].isin(tipos)]
    finales = {int(g): ba._price_table(d) for g, d in cuotas.groupby("game_id")}

    foto = pd.read_csv(SNAPSHOTS, low_memory=False)
    foto = foto[(foto["fetched_at"] < foto["commence_time"]) & foto["event_id"].astype(str).str.startswith("365:")]
    foto = foto.sort_values("fetched_at").drop_duplicates("event_id", keep="last")
    foto["game_id"] = foto["event_id"].str.split(":").str[-1].astype(int)
    minutos = (pd.to_datetime(foto["commence_time"]) - pd.to_datetime(foto["fetched_at"])).dt.total_seconds() / 60
    for r, mins in zip(foto.to_dict("records"), minutos):
        tabla = {}
        for k, clave in SNAP_KEYS.items():
            q = pd.to_numeric(r.get(f"co_{k}"), errors="coerce")
            if q > 1:
                tabla[clave] = float(q)
        final = finales.get(r["game_id"])
        if final is None:
            finales[r["game_id"]] = tabla
        elif mins <= FRESH_MINUTES:
            x12 = [SNAP_KEYS[k] for k in ("home", "draw", "away")]
            a, b = _fair(final, x12), _fair(tabla, x12)
            if a and b and max(abs(u - v) for u, v in zip(a, b)) > MAX_GAP:
                finales[r["game_id"]] = tabla
    columnas = ["game_id", "competition", "commence_time", "home_team", "away_team"]
    return pd.concat([juegos[columnas], foto[columnas]], ignore_index=True).drop_duplicates("game_id"), finales


def tips_value(tlog: pd.DataFrame) -> pd.DataFrame:
    """Un renglón por tip distinto de partidos ya terminados: cuota, cierre, prob_cierre y
    valor (NaN si no hay cuota de cierre de ese mercado). `tipos`: planes donde salió."""
    if tlog.empty:
        return pd.DataFrame()
    t = tlog[tlog["leg_result"].isin(["acierto", "fallo", "devuelto"]) & pd.to_numeric(tlog["cuota"], errors="coerce").gt(1)
             & tlog["en_vivo"].isna() & (tlog["plan"] != "En vivo")]
    if t.empty:
        return pd.DataFrame()
    clave = ["utc_date", "home_team", "away_team", "market", "pick"]
    planes = t.groupby(clave)["plan"].agg(lambda s: sorted(set(s))).rename("planes").reset_index()
    t = t.sort_values("generated_at").drop_duplicates(clave).merge(planes, on=clave)
    juegos, finales = _games()
    juegos["dia"] = juegos["commence_time"].astype(str).str[:10]
    por_dia = {k: d.to_dict("records") for k, d in juegos.groupby(["competition", "dia"])}
    filas = []
    for r in t.to_dict("records"):
        ev = find_event(por_dia.get((r["competition"], str(r["utc_date"])[:10]), []), r["home_team"], r["away_team"],
                        r["utc_date"])
        c = closing(finales.get(int(ev["game_id"]), {}), r["market"], r["pick"], r["home_team"], r["away_team"]) if ev else None
        filas.append({**{k: r[k] for k in ("fecha", "competition", "home_team", "away_team", "market", "planes", "cuota",
                                           "leg_result", "prob_ajustada")},
                      "pick": str(r["pick"]).split(" (")[0], "cierre": c[0] if c else None,
                      "prob_cierre": c[1] if c else None, "valor": r["cuota"] * c[1] - 1 if c else None,
                      "ganancia": {"acierto": r["cuota"] - 1, "fallo": -1.0}.get(r["leg_result"], 0.0)})
    d = pd.DataFrame(filas)
    for k in ("cierre", "prob_cierre", "valor"):
        d[k] = pd.to_numeric(d[k], errors="coerce")
    return d


def summary(d: pd.DataFrame) -> dict:
    """Promedio y error estándar del valor y de la ganancia plana (por cada $1), y veredicto."""
    v, g = d["valor"].dropna(), d.loc[d["valor"].notna(), "ganancia"]
    n = len(v)
    ee = lambda s: float(s.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")  # noqa: E731
    r = {"n": n, "sin_cierre": len(d) - n, "valor": float(v.mean()) if n else float("nan"), "valor_ee": ee(v),
         "ganan": float((v > 0).mean()) if n else float("nan"), "roi": float(g.mean()) if n else float("nan"), "roi_ee": ee(g)}
    if n < MIN_TIPS:
        r["veredicto"] = "muestra"
    elif r["valor"] - 2 * r["valor_ee"] > 0:
        r["veredicto"] = "bueno"
    elif r["valor"] + 2 * r["valor_ee"] < 0:
        r["veredicto"] = "malo"
    else:
        r["veredicto"] = "indefinido"
    return r


def by(d: pd.DataFrame, columna: str) -> pd.DataFrame:
    """Resumen por mercado, semana..."""
    m = d.dropna(subset=["valor"])
    if m.empty:
        return pd.DataFrame()
    return m.groupby(columna).agg(tips=("valor", "size"), valor=("valor", "mean"), ganan=("valor", lambda s: (s > 0).mean()),
                                  roi=("ganancia", "mean")).reset_index()
