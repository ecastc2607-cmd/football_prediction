"""
Cuotas con ventaja real: lo que pagan Rushbet y BWIN contra el precio justo de Pinnacle
(dic-2026, pedido del usuario: "generar ganancia a largo plazo").

Pinnacle es la casa de margen bajo y límites altos cuyas cuotas mejor aciertan la
probabilidad real; quitándole el margen queda el precio justo. Una apuesta tiene
ventaja solo si tu casa paga MÁS que ese precio:

    ventaja = cuota de tu casa x probabilidad justa - 1

No usa el modelo del proyecto: en 5 ligas el modelo no mejora a la cuota, así que la
ventaja sale de comparar casas (medición en docs/plan_de_banca.md).

Consumo de OddsPapi (250 consultas/mes): una consulta trae TODOS los partidos próximos
de hasta 5 ligas en UNA casa. refresh() pide solo las ligas vencidas y se detiene al
llegar a la reserva; la última respuesta de cada liga queda en data/tracking/value_feed.csv.gz.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import bet_analyzer as ba
from . import config
from .oddspapi_data import OddsPapiError, get

PATH = config.ROOT_DIR / "data" / "tracking" / "value_feed.csv.gz"
SHARP = "pinnacle"
# BWIN también sale de aquí (30-dic-2026) y no de 365scores: sus tarjetas y córners de 365scores solo coinciden
# con los de BWIN en 11% y 16% de los casos, y cuando parecían tener ventaja, BWIN casi nunca la pagaba.
BOOKS = {"rushbet.co": "Rushbet", "bwin": "BWIN"}
STATS = ("Corners", "Tarjetas")
# Código del proyecto -> torneo de OddsPapi.
TOURNAMENTS = {"PL": 17, "PD": 8, "SA": 23, "BL1": 35, "FL1": 34, "PPL": 238, "CL": 7, "EL": 679, "ECL": 34480,
               "COL": 241, "NT": 23755, "CDR": 329, "FAC": 19, "EFL": 21, "CIT": 328, "DFB": 217, "CDF": 335}
MAIN_LEAGUES = tuple(TOURNAMENTS)
# Ligas de config.PLAN_LEAGUES: solo los días con menos de FEW_MATCHES partidos en las principales.
# Solo entran las que pasaron la medición (30 apuestas o más y valor al cierre menos su error > 0).
TOURNAMENTS.update({"ELC": 18, "BEL": 38, "SCO": 36, "SB": 53, "TUR": 52,
                    "BRA": 325, "ECU": 240, "SUE": 40, "NOR": 20, "FIN": 41, "POL": 202, "CRO": 170, "RUM": 152, "KOR": 410, "SAU": 955})
FEW_MATCHES = 10
MAX_EXTRA = 5  # una consulta más por casa: las que tengan más partidos ese día
PER_CALL = 5  # torneos por consulta (límite del API)
MAX_AGE_HOURS = 3.0
# Con más horas, el precio justo ya no sirve para comparar. Cuotas de 3 horas antes del partido contra el precio
# justo de 0, 3, 9 y 21 horas atrás: valor al cierre +3.0%, +1.2%, -1.8% y -3.6% (docs/plan_de_banca.md).
MAX_FAIR_AGE_HOURS = 2.0
QUOTA_RESERVE = 10  # consultas del mes que no se tocan
HORIZON_DAYS = 8  # días hacia adelante que se guardan (el archivo crece con cada uno)
MAX_SHARP_MARGIN = 0.085  # con más margen, quitarlo deja un precio justo poco fiable
STATS_SHARP_MARGIN = 0.12  # córners y tarjetas: Pinnacle cobra más y aun así acierta (±1 punto en 1.300+ partidos)
MAX_EDGE = 0.15  # más que esto es un error de datos o una noticia, no una ganga

# marketName de OddsPapi -> (mercado del proyecto, ¿1er tiempo?)
MARKETS = {"Full Time Result": "Resultado", "Double Chance Full Time": "Doble oportunidad",
           "Over Under Full Time": "Goles", "Asian Handicap": "Hándicap asiático",
           "Draw No Bet": "Empate no válido", "Both Teams To Score": "Ambos anotan",
           "Corners - Over Under Full Time": "Corners", "Bookings - Over Under Full Time": "Tarjetas"}
TOTALS = ("Goles", "Corners", "Tarjetas")  # mercados de más/menos
COLUMNS = ["fetched_at", "competition", "fixture", "start_utc", "home_team", "away_team", "market", "line", "side",
           "prob", "odds", "edge", "link", "odds_seen_at", "house"]


def quota() -> tuple[int, int] | None:
    """(usadas, límite) del mes; None si no se pudo saber. No gasta consultas."""
    try:
        plan = (get("/account").get("subscriptions") or [])[0]
        return int(plan["request_count"]), int(plan["request_limit"])
    except (OddsPapiError, LookupError, TypeError, ValueError, AttributeError):
        return None


def fair(odds: list[float], max_margin: float = MAX_SHARP_MARGIN) -> list[float] | None:
    """Probabilidades sin margen de un mercado completo de la casa de referencia."""
    if len(odds) < 2 or any(not q or not q > 1 for q in odds):
        return None
    if not 1 <= sum(1 / q for q in odds) <= 1 + max_margin:
        return None
    try:
        return [float(p) for p in ba._power_devig([1 / q for q in odds])]
    except ValueError:
        return None


def _prices(fixture: dict, book: str) -> dict[int, dict[int, dict]]:
    """{mercado: {opción: jugador}} activos de un partido en una casa."""
    salida: dict = {}
    for mid, m in (((fixture.get("bookmakerOdds") or {}).get(book) or {}).get("markets") or {}).items():
        for oid, o in (m.get("outcomes") or {}).items():
            x = (o.get("players") or {}).get("0") or {}
            if x.get("active") and (x.get("price") or 0) > 1:
                salida.setdefault(int(mid), {})[int(oid)] = x
    return salida


def fair_table(sharp: dict[int, dict[int, dict]], catalog: dict[int, dict]) -> dict[tuple, float]:
    """{(mercado, línea, lado): probabilidad justa}. Lado: home/draw/away, 1x/12/x2,
    over/under, yes/no. La línea de hándicap es siempre la del local."""
    justas: dict[tuple, float] = {}
    for mid, precios in sharp.items():
        m = catalog.get(mid)
        nombre = MARKETS.get(m["marketName"]) if m else None
        if not nombre or nombre == "Doble oportunidad" or len(precios) != len(m["outcomes"]):
            continue
        ids = sorted(precios)
        p = fair([precios[i]["price"] for i in ids],
                 STATS_SHARP_MARGIN if nombre in ("Corners", "Tarjetas") else MAX_SHARP_MARGIN)
        if not p:
            continue
        for lado, prob in zip(_sides(nombre), p):
            justas[(nombre, _line(nombre, m), lado)] = prob
    if ("Resultado", None, "home") in justas:  # doble oportunidad: suma del 1X2
        h, d, a = (justas[("Resultado", None, x)] for x in ("home", "draw", "away"))
        justas.update({("Doble oportunidad", None, "1x"): h + d, ("Doble oportunidad", None, "12"): h + a,
                       ("Doble oportunidad", None, "x2"): d + a})
    for lado in ("home", "away"):  # empate no válido = hándicap 0
        p = justas.get(("Hándicap asiático", 0.0, lado))
        if p:
            justas.setdefault(("Empate no válido", None, lado), p)
    return justas


def _sides(market: str) -> tuple[str, ...]:
    """Lados en el orden de los outcomeId de OddsPapi."""
    return {"Resultado": ("home", "draw", "away"), "Doble oportunidad": ("1x", "12", "x2"), "Ambos anotan": ("yes", "no"),
            **dict.fromkeys(TOTALS, ("over", "under"))}.get(market, ("home", "away"))


def _line(market: str, m: dict) -> float | None:
    return float(m["handicap"]) if market in (*TOTALS, "Hándicap asiático") else None


def rows(sharp: list[dict], soft: list[dict], catalog: dict[int, dict], competition_of: dict[int, str],
         fetched_at: str, book: str = "rushbet.co") -> list[dict]:
    """Una fila por opción que ofrecen Pinnacle y `book`, con su ventaja (positiva o no)."""
    ref = {f["fixtureId"]: f for f in sharp}
    filas = []
    for f in soft:
        s = ref.get(f["fixtureId"])
        if not s:
            continue
        justas = fair_table(_prices(s, SHARP), catalog)
        for mid, precios in _prices(f, book).items():
            m = catalog.get(mid)
            nombre = MARKETS.get(m["marketName"]) if m else None
            if not nombre:
                continue
            lados = dict(zip(sorted(o["outcomeId"] for o in m["outcomes"]), _sides(nombre)))
            for oid, x in precios.items():
                clave = (nombre, _line(nombre, m), lados.get(oid))
                p = justas.get(clave)
                if not p:
                    continue
                filas.append({"fetched_at": fetched_at, "competition": competition_of.get(f["tournamentId"], ""),
                              "fixture": f["fixtureId"], "start_utc": f["startTime"][:19] + "Z",
                              "home_team": f.get("participant1Name"), "away_team": f.get("participant2Name"),
                              "market": nombre, "line": clave[1], "side": clave[2], "prob": round(p, 5),
                              "odds": float(x["price"]), "edge": round(x["price"] * p - 1, 5),
                              "link": _event_link(x.get("betslip")), "odds_seen_at": str(x.get("changedAt") or "")[:19],
                              "house": BOOKS[book]})
    return filas


def _event_link(betslip: str | None) -> str:
    """Página del partido en Rushbet, sin el monto ni la selección ya cargada."""
    url = str(betslip or "")
    return url.split("?coupon=")[0] if url.startswith("https://www.rushbet.co/") else ""


# --- Nombres de equipos (el API de cuotas solo trae el id) ------------------------------

def team_names() -> dict[int, str]:
    """{id: nombre} de todos los equipos. 1 consulta la primera vez; después, guardada."""
    from .oddspapi_data import cached

    datos = cached("participants", "/participants", sportId=10)
    return {int(k): str(v) for k, v in datos.items()} if isinstance(datos, dict) else \
        {int(x["participantId"]): x["participantName"] for x in datos}


def _catalog() -> dict[int, dict]:
    from .oddspapi_data import cached

    return {int(m["marketId"]): m for m in cached("markets", "/markets") if m["sportId"] == 10 and m["marketName"] in MARKETS}


# --- Actualización y lectura ------------------------------------------------------------

def load() -> pd.DataFrame:
    """Última respuesta guardada de cada liga (todas las opciones, con o sin ventaja)."""
    try:
        return pd.read_csv(PATH).reindex(columns=COLUMNS)
    except (OSError, ValueError):
        return pd.DataFrame(columns=COLUMNS)


def fresh(df: pd.DataFrame, ahora: datetime | None = None) -> pd.DataFrame:
    """Solo las filas cuyo precio justo todavía sirve (MAX_FAIR_AGE_HOURS)."""
    limite = (ahora or datetime.now(timezone.utc)) - timedelta(hours=MAX_FAIR_AGE_HOURS)
    return df[df["fetched_at"].astype(str) >= limite.strftime("%Y-%m-%dT%H:%M:%SZ")]


def _save(df: pd.DataFrame) -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_name(PATH.name + ".tmp")
    df.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 1})
    tmp.replace(PATH)


def _parse(texto: str) -> datetime:
    return datetime.strptime(str(texto)[:19] + "Z", "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def day_leagues(desde: str, hasta: str) -> dict[str, list[str]]:
    """{liga: horas de inicio UTC} de los partidos por jugar entre `desde` y `hasta` en las ligas del
    plan (1 consulta gratis a 365scores). Con pocos partidos en las principales, suma hasta
    MAX_EXTRA ligas de config.PLAN_LEAGUES."""
    from collections import Counter

    from . import scores365 as s

    ids = {v: k for k, v in {**s.COMPETITION_IDS, **s.CUP_COMPETITION_IDS, **s.PLAN_COMPETITION_IDS}.items()
           if k in TOURNAMENTS}
    dia = lambda t: f"{t[8:10]}/{t[5:7]}/{t[:4]}"  # noqa: E731
    datos = s._get("/games/", {"competitions": ",".join(map(str, ids)), "startDate": dia(desde), "endDate": dia(hasta)}) or {}
    inicios: dict[str, list[str]] = {}
    for g in datos.get("games", []):
        code, inicio = ids.get(g.get("competitionId")), s._utc(g.get("startTime"))
        if code and inicio and g.get("statusGroup") == s.STATUS_SCHEDULED and desde <= inicio < hasta:
            inicios.setdefault(code, []).append(inicio)
    salida = {c: v for c, v in inicios.items() if c in MAIN_LEAGUES}
    if sum(map(len, salida.values())) < FEW_MATCHES:
        extra = Counter({c: len(v) for c, v in inicios.items() if c not in MAIN_LEAGUES})
        salida.update({c: inicios[c] for c, _ in extra.most_common(MAX_EXTRA)})
    return salida


def stale(codes: list[str], df: pd.DataFrame, ahora: datetime, max_age_h: float = MAX_AGE_HOURS) -> list[str]:
    """Ligas pedidas cuya última respuesta falta o tiene más de `max_age_h` horas."""
    visto = df.groupby("competition")["fetched_at"].max().to_dict() if not df.empty else {}
    return [c for c in codes if c in TOURNAMENTS
            and (c not in visto or ahora - _parse(visto[c]) >= timedelta(hours=max_age_h))]


def refresh(codes: list[str], max_age_h: float = MAX_AGE_HOURS, ahora: datetime | None = None,
            reserve: int = QUOTA_RESERVE) -> tuple[pd.DataFrame, str]:
    """(cuotas guardadas, aviso). Gasta 3 consultas por cada 5 ligas vencidas, nunca por debajo
    de la reserva. Si el servicio falla, devuelve lo que había: Tips no debe caerse por esto."""
    ahora = ahora or datetime.now(timezone.utc)
    df = load()
    faltan = stale(codes, df, ahora, max_age_h)
    if not faltan:
        return df, ""
    q = quota()
    if q is None:
        return df, "No se pudo consultar OddsPapi: se usan las últimas cuotas guardadas."
    grupos = [faltan[i:i + PER_CALL] for i in range(0, len(faltan), PER_CALL)]
    if q[0] + (1 + len(BOOKS)) * len(grupos) > q[1] - reserve:
        return df, f"Se acabaron las consultas de OddsPapi de este mes ({q[0]} de {q[1]})."
    sello, nuevas, codigo = ahora.strftime("%Y-%m-%dT%H:%M:%SZ"), [], {t: c for c, t in TOURNAMENTS.items()}
    try:
        catalogo, nombres = _catalog(), team_names()
        for g in grupos:
            ids = ",".join(str(TOURNAMENTS[c]) for c in g)
            resp = []
            for casa in (SHARP, *BOOKS):
                try:
                    resp.append(get("/odds-by-tournaments", bookmaker=casa, tournamentIds=ids))
                except OddsPapiError as e:
                    if "404" not in str(e):  # 404 = esas ligas no tienen cuotas publicadas
                        raise
                    resp.append([])
                time.sleep(1.1)
            for f in (x for r in resp for x in r):
                f["participant1Name"] = nombres.get(int(f["participant1Id"]))
                f["participant2Name"] = nombres.get(int(f["participant2Id"]))
            # Además, una fila vacía por liga: marca que ya se consultó aunque no traiga cuotas.
            for casa, r in zip(BOOKS, resp[1:]):
                nuevas += rows(resp[0], r, catalogo, codigo, sello, casa)
            nuevas += [{"fetched_at": sello, "competition": c} for c in g]
    except OddsPapiError as e:
        if not nuevas:
            return df, f"OddsPapi falló ({str(e)[:80]}): se usan las últimas cuotas guardadas."
    n = pd.DataFrame(nuevas, columns=COLUMNS)
    limite = (ahora + timedelta(days=HORIZON_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = n[n["start_utc"].isna() | (n["start_utc"].astype(str) <= limite)]
    viejas = df[~df["competition"].isin(set(n["competition"]))]
    df = pd.concat([viejas, n], ignore_index=True) if len(viejas) else n.reset_index(drop=True)
    _save(df)
    return df, ""


# --- De cuotas a selecciones apostables -------------------------------------------------

# (mercado, lado) -> clave de odds_api.PRICE_KEYS, para comparar también con las casas de afuera
_PRICE_KEY = {("Resultado", "home"): "home", ("Resultado", "draw"): "draw", ("Resultado", "away"): "away",
              ("Doble oportunidad", "1x"): "dc_1x", ("Doble oportunidad", "x2"): "dc_x2",
              ("Ambos anotan", "yes"): "btts_yes", ("Ambos anotan", "no"): "btts_no"}


def price_key(market: str, side: str, line) -> str | None:
    if market == "Goles":
        return side if line == 2.5 else None
    if market in ("Corners", "Tarjetas"):
        return f"{'corners' if market == 'Corners' else 'cards'}_{side}"
    return _PRICE_KEY.get((market, side))


def table_price(tables: dict, r, key: str) -> tuple[float, str] | None:
    """(cuota, casa) de la misma selección en odds_api.get_odds_table ({liga: filas}), para las casas que no
    operan en Colombia. Sin BWIN ni córners ni tarjetas: ver BOOKS."""
    from .odds_api import find_event, row_price

    if r.market in STATS:
        return None
    ev = find_event(tables.get(r.competition) or [], r.home_team, r.away_team, r.start_utc)
    precio = row_price(ev, key, only_colombia=False) if ev else None
    return None if not precio or "bwin" in precio[1].lower() else precio


def log_pick(market: str, side: str, line, home: str, away: str) -> tuple[str, str]:
    """(mercado, pick) con los nombres de tips_log, para que Reportes los resuelva."""
    if market == "Resultado":
        return market, {"home": "Local", "draw": "Empate", "away": "Visitante"}[side]
    if market == "Doble oportunidad":
        return market, {"1x": "1X (local o empate)", "x2": "X2 (empate o visitante)", "12": "12 (local o visitante)"}[side]
    if market == "Goles":
        return ("Goles" if line == 2.5 else "Goles (otra línea)"), f"{'Más' if side == 'over' else 'Menos'} de {line:g}"
    if market in ("Corners", "Tarjetas"):
        return market, f"{'Más' if side == 'over' else 'Menos'} de {line:g}"
    if market == "Ambos anotan":
        return market, "Sí" if side == "yes" else "No"
    equipo = home if side == "home" else away
    if market == "Empate no válido":
        return market, equipo
    return market, f"{equipo} {line if side == 'home' else -line:+g}"  # la línea guardada es la del local


def pick_label(market: str, pick: str, home: str, away: str) -> str:
    """El pick en palabras, como se lee en el cupón."""
    if market == "Resultado":
        return {"Local": f"Gana {home}", "Empate": "Empate", "Visitante": f"Gana {away}"}.get(pick, pick)
    if market == "Doble oportunidad":
        return {"1X": f"{home} o empate", "X2": f"{away} o empate", "12": "Gana cualquiera (sin empate)"}.get(pick[:2], pick)
    if market.startswith("Goles"):
        return f"{pick} goles"
    if market in ("Corners", "Tarjetas"):
        return f"{pick} {'córners' if market == 'Corners' else 'tarjetas'}"
    if market == "Ambos anotan":
        return f"Ambos marcan: {pick.lower()}"
    return f"{pick} (si empatan, te devuelven)" if market == "Empate no válido" else f"{pick} (hándicap asiático)"


def options(df: pd.DataFrame, desde: str, hasta: str, other_price=None, strength_of=None,
            ahora: datetime | None = None) -> list:
    """Selecciones (bank_plan.Option) de los partidos que empiezan entre `desde` y `hasta` (UTC),
    con la mejor cuota entre BOOKS y `other_price(fila, clave) -> (cuota, casa) | None`. Descarta las que
    tienen el precio justo vencido: compararlas con la cuota de ahora inventa ventajas.
    Solo líneas enteras o de medio gol: las de cuarto (2.25) se pagan a medias y confunden."""
    from .bank_plan import Option

    if df.empty:
        return []
    df = fresh(df, ahora)
    d = df[df["start_utc"].notna() & (df["start_utc"] >= desde) & (df["start_utc"] < hasta) & df["home_team"].notna()
           & df["away_team"].notna() & df["competition"].isin(TOURNAMENTS)]  # una liga retirada puede seguir en el archivo
    d = d.sort_values("odds", ascending=False).drop_duplicates(["fixture", "market", "line", "side"])  # la casa que más paga
    salida = []
    for r in d.itertuples():
        linea = None if pd.isna(r.line) else float(r.line)
        if linea is not None and (linea * 2 != int(linea * 2) or (r.market in TOTALS and linea == int(linea))):
            continue
        cuota, casa, link = float(r.odds), r.house, r.link if isinstance(r.link, str) else ""
        clave = price_key(r.market, r.side, linea)
        if other_price and clave:
            otra = other_price(r, clave)
            if otra and otra[0] > cuota:
                cuota, casa, link = float(otra[0]), str(otra[1]), ""
        if r.prob * cuota - 1 > MAX_EDGE:
            continue
        mercado, pick = log_pick(r.market, r.side, linea, r.home_team, r.away_team)
        fuerza = strength_of(r.competition, mercado, clave or "", pick) if strength_of else None
        salida.append(Option(r.competition, r.start_utc, r.home_team, r.away_team, mercado, pick, float(r.prob), cuota,
                             casa, link, None if fuerza is None or pd.isna(fuerza) else float(fuerza)))
    return salida


def fair_lookup(df: pd.DataFrame):
    """f(competición, local, visitante, inicio_utc, mercado, pick) -> probabilidad justa o None, para
    mostrar cuánto vale de verdad cualquier pick de Tips o Jornada (solo lee lo ya guardado)."""
    from .odds_api import find_event

    eventos: dict = {}
    d = df[df["home_team"].notna() & df["away_team"].notna()] if not df.empty else df
    for (comp, _), g in d.groupby(["competition", "fixture"]) if not d.empty else []:
        r = g.iloc[0]
        justas = {log_pick(x.market, x.side, None if pd.isna(x.line) else float(x.line), x.home_team, x.away_team): float(x.prob)
                  for x in g.itertuples()}
        eventos.setdefault(comp, []).append({"commence_time": r["start_utc"], "home_team": r["home_team"],
                                             "away_team": r["away_team"], "justas": justas})

    def f(comp, home, away, inicio, mercado, pick):
        ev = find_event(eventos.get(comp, []), home, away, str(inicio)) if comp in eventos else None
        if not ev:
            return None
        p = str(pick).split(" (esp")[0].strip()
        if mercado.startswith("Goles") and p[:1] in "+-":  # "+2.5 goles" (combinadas) = "Más de 2.5"
            p = f"{'Más' if p[0] == '+' else 'Menos'} de {p[1:].split()[0]}"
        if mercado in ("Hándicap asiático", "Empate no válido"):
            for nuestro, suyo in ((home, ev["home_team"]), (away, ev["away_team"])):
                if p == nuestro or p.startswith(f"{nuestro} "):
                    p = suyo + p[len(nuestro):]
                    break
        return ev["justas"].get((mercado, p))
    return f
