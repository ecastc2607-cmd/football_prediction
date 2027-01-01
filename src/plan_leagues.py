"""
Ligas poco conocidas (config.PLAN_LEAGUES): pronóstico por mercado y fortalezas
o debilidades, para la tabla de Tips parecida a la de la Jornada (pedido del
usuario, dic-2026).

Datos: resultados y estadísticas de 365scores, con la misma descarga de las
copas (src/domestic_cups.py: games_{id}.csv y stats_{id}.csv).

Modelo: el de totales de la app (totals_model) para todo, también los goles:
lo que produce cada equipo de local o visitante por lo que concede el rival.

Fuerza de un mercado = acierto real − esperado, en puntos, con cada partido
predicho solo con los anteriores. Lo esperado es lo mismo que en la Jornada:
en 1X2, goles y ambos anotan, la probabilidad que daba el modelo; en córners,
tarjetas y demás, la frecuencia con que ese lado de la línea ya salía en la liga.

Uso (los lunes en la captura de GitHub):
    python -m src.plan_leagues    # completa los datos y recalcula las fuerzas
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
from scipy.stats import poisson

from . import config
from . import domestic_cups as dc
from . import poisson_model as pm
from . import scores365
from . import totals_model as tm

DESDE = date(2024, 12, 1)       # 365scores no guarda partidos más viejos
STATS_DESDE = "2025-07-01"
STRENGTH_PATH = dc.DATA_DIR / "plan_leagues_strength.csv"
MIN_TEAM_GAMES = 8              # con menos, el partido lleva aviso
BASE_PRIOR = 10                 # partidos "fantasma" al 50% en la frecuencia de la liga
FORM_GAMES = 10

# clave -> (columna de la tabla, columnas de 365 que se suman)
STATS = {
    "cor": ("Corners", ["corners"]),
    "fal": ("Faltas", ["faltas"]),
    "tar": ("Tarjetas", ["tarjetas_amarillas", "tarjetas_rojas"]),
    "sot": ("Tiros al arco", ["remates_a_puerta"]),
    "sho": ("Disparos totales", ["remates_totales"]),
    "off": ("Fueras de juego", ["fueras_de_juego"]),
}
GOAL_MARKETS = ["1X2", "Over 2.5 %", "BTTS %"]
MARKETS = GOAL_MARKETS + [n for n, _ in STATS.values()]

# El modelo exagera en goles (decía 67% y acertaba 62%). Corrección logística medida en
# 13.394 partidos: ajustada con la primera mitad, en la segunda baja el log-loss de 0.690 a
# 0.686 (más de 2.5) y de 0.693 a 0.689 (ambos anotan), y dice 57% cuando acierta 56%.
GOAL_RECAL = {"over": (0.069, 0.585), "btts": (0.105, 0.468)}  # p' = sigmoide(a + b·logit p)

HELP = """Partidos del día de {n} ligas poco conocidas, con lo que el modelo espera en cada mercado.

🎨 **Color y columna Fuerza** (en puntos): cuánto acierta el modelo en ese mercado por encima (azul, ▲) o por debajo (rojo, ▼) \
de lo esperado, mezclando la liga y los dos equipos. En córners, tarjetas, faltas, tiros y fueras de juego, lo esperado es lo \
que ya salía en la liga sin modelo; en 1X2, goles y ambos anotan, la probabilidad que dio el modelo.

**¿Se mantiene?** Sí en las estadísticas (unas 50.000 predicciones, cada una solo con datos anteriores): con fuerza de +5 a +10 \
el modelo acertó después 57%, contra 51% sin modelo; con más de +10, 59%. Los más confiables son **faltas, disparos totales y \
fueras de juego**; en **córners y tarjetas** la ayuda es chica. En **goles, ambos anotan y 1X2** el color casi no anticipa nada.

**Línea:** es la más pareja de cada liga, no la de tu casa. Si tu casa abre otra, el porcentaje no sirve igual.

⚠️ Una fortaleza dice que el modelo acierta más que el azar, **no que la cuota pague de más**: estos mercados no se compararon \
con cuotas. Las apuestas con ventaja medida son las del plan de arriba.

Los resultados se actualizan cada lunes. "Sin datos" = 365scores no publica esa estadística en la liga (p. ej. faltas en \
Irlanda y Uruguay).""".replace("{n}", str(len(scores365.PLAN_COMPETITION_IDS)))


def league_frame(code: str) -> pd.DataFrame:
    """Un renglón por partido terminado: gol_/cor_/fal_/tar_... _home y _away."""
    cid = scores365.PLAN_COMPETITION_IDS[code]
    g = dc.load(cid)
    if g.empty:
        return pd.DataFrame()
    g = g.dropna(subset=["hg90", "ag90"]).merge(dc.load_stats(cid), on="game_id", how="left")
    d = pd.DataFrame({"game_id": g["game_id"], "utc_date": g["fecha"], "home_team": g["home"], "away_team": g["away"],
                      "gol_home": g["hg90"], "gol_away": g["ag90"]})
    for col, (_, fuentes) in STATS.items():
        for lado in ("home", "away"):
            partes = [pd.to_numeric(g[f"{f}_{lado}"], errors="coerce") * config.STAT_WEIGHT.get(f, 1) for f in fuentes]
            d[f"{col}_{lado}"] = partes[0] + sum(p.fillna(0) for p in partes[1:])
    # 0 faltas o 0 disparos entre los dos equipos es falta de datos, no un partido así.
    for col in ("fal", "sho"):
        vacio = (d[f"{col}_home"] + d[f"{col}_away"]) == 0
        d.loc[vacio, [f"{c}_{l}" for c in STATS for l in ("home", "away")]] = np.nan
    d["inicio"] = pd.to_datetime(d["utc_date"], utc=True, errors="coerce")
    return d.dropna(subset=["inicio"]).sort_values("inicio").reset_index(drop=True)


def _line(total) -> float:
    """Línea de medio punto más pareja de la liga (la que deja cerca de 50% a cada lado)."""
    total = np.asarray(total, dtype=float)
    base = np.floor(np.median(total))
    return float(min((base - 0.5, base + 0.5), key=lambda l: abs((total > l).mean() - 0.5)))


def fit_all(previos: pd.DataFrame) -> dict:
    """{clave: (ajuste, línea, frecuencia de 'más')}; sin la clave si no hay historial."""
    salida = {}
    s = tm.fit(previos, "gol")
    if s is not None:
        salida["gol"] = (s, 2.5, None)
    for col in STATS:
        s = tm.fit(previos, col)
        if s is None:
            continue
        total = (previos[f"{col}_home"] + previos[f"{col}_away"]).dropna()
        linea = _line(total)
        salida[col] = (s, linea, ((total > linea).sum() + BASE_PRIOR / 2) / (len(total) + BASE_PRIOR))
    return salida


def _goals(mh: float, ma: float) -> dict:
    k = np.arange(pm.MAX_GOALS + 1)
    m = pm._dixon_coles_tau(np.outer(poisson.pmf(k, mh), poisson.pmf(k, ma)), mh, ma, pm.DC_RHO)
    m = m / m.sum()
    i, j = np.unravel_index(m.argmax(), m.shape)
    return {"home": float(np.tril(m, -1).sum()), "draw": float(np.trace(m)), "away": float(np.triu(m, 1).sum()),
            "over": float(m[np.add.outer(k, k) > 2.5].sum()), "btts": float(m[1:, 1:].sum()), "marcador": f"{i}-{j}"}


def _recal(p: float, mercado: str) -> float:
    a, b = GOAL_RECAL[mercado]
    p = min(max(p, 0.02), 0.98)
    return float(1 / (1 + np.exp(-(a + b * np.log(p / (1 - p))))))


def predict(ajustes: dict, home: str, away: str) -> dict:
    """{mercado: {pick, prob, base, ...}} de un partido; solo los mercados con historial."""
    return _markets({c: (*tm.expected_sides(s, home, away), s.dispersion, linea, frec)
                     for c, (s, linea, frec) in ajustes.items()})


def _markets(valores: dict) -> dict:
    """`valores`: {clave: (esperado local, esperado visita, dispersión del total, línea, frecuencia de 'más')}."""
    r = {}
    if "gol" in valores:
        mh, ma = valores["gol"][:2]
        g = _goals(mh, ma)
        lado = max(("home", "draw", "away"), key=g.get)
        r["1X2"] = {"pick": lado, "prob": g[lado], "base": g[lado], "xg": (mh, ma), **g}
        for nombre, p in (("Over 2.5 %", _recal(g["over"], "over")), ("BTTS %", _recal(g["btts"], "btts"))):
            r[nombre] = {"pick": "más" if p >= 0.5 else "menos", "prob": max(p, 1 - p), "base": max(p, 1 - p), "p": p}
    for col, (nombre, _) in STATS.items():
        if col not in valores:
            continue
        mh, ma, disp, linea, frec = valores[col]
        mu = mh + ma
        p = 0.5 + tm.CALIBRATION_SLOPE * (tm._prob_over(mu, linea, disp) - 0.5)
        r[nombre] = {"pick": "más" if p >= 0.5 else "menos", "prob": max(p, 1 - p),
                     "base": frec if p >= 0.5 else 1 - frec, "esperado": mu, "linea": linea}
    return r


def _hit(m, nombre: str, pr: dict) -> bool | None:
    gh, ga = m["gol_home"], m["gol_away"]
    if nombre == "1X2":
        return pr["pick"] == ("home" if gh > ga else "away" if ga > gh else "draw")
    if nombre == "Over 2.5 %":
        return (gh + ga > 2.5) == (pr["pick"] == "más")
    if nombre == "BTTS %":
        return (gh > 0 and ga > 0) == (pr["pick"] == "más")
    col = next(c for c, (n, _) in STATS.items() if n == nombre)
    total = m[f"{col}_home"] + m[f"{col}_away"]
    return None if pd.isna(total) else (total > pr["linea"]) == (pr["pick"] == "más")


class _Running:
    """Lo mismo que tm.fit + expected_sides, sumando partido a partido (para el
    backtest: recalcular tm.fit cada día tardaba ~3 min por liga)."""

    def __init__(self):
        self.h, self.a, self.eq = [], [], {}  # eq: equipo -> [n, produce, concede] de local y de visita

    def add(self, home, away, h, a):
        if pd.isna(h) or pd.isna(a):
            return
        self.h.append(h)
        self.a.append(a)
        for e, i, prod, conc in ((home, 0, h, a), (away, 3, a, h)):
            t = self.eq.setdefault(e, [0.0] * 6)
            t[i] += 1
            t[i + 1] += prod
            t[i + 2] += conc

    def league(self, col):
        """(promedio local, promedio visita, dispersión, línea, frecuencia de 'más') o None."""
        if len(self.h) < tm.MIN_LEAGUE_MATCHES:
            return None
        h, a = np.array(self.h), np.array(self.a)
        total, media = h + a, (h + a).mean()
        var = total.var(ddof=1)
        disp = media ** 2 / (var - media) if var > media else float("inf")
        if col == "gol":
            return h.mean(), a.mean(), disp, 2.5, None
        linea = _line(total)
        return h.mean(), a.mean(), disp, linea, ((total > linea).sum() + BASE_PRIOR / 2) / (len(total) + BASE_PRIOR)

    def sides(self, liga, home, away):
        mh, ma = liga[:2]
        f = lambda suma, n, prom: (suma + tm.PRIOR_GAMES * prom) / (n + tm.PRIOR_GAMES) / prom  # noqa: E731
        H, A = self.eq.get(home, [0.0] * 6), self.eq.get(away, [0.0] * 6)
        return mh * f(H[1], H[0], mh) * f(A[5], A[3], mh), ma * f(A[4], A[3], ma) * f(H[2], H[0], ma)


def backtest(code: str) -> pd.DataFrame:
    """Cada partido con los ajustes de los días anteriores (formato de reports.strength_tables)."""
    d = league_frame(code)
    filas = []
    if d.empty:
        return pd.DataFrame()
    acum = {c: _Running() for c in ("gol", *STATS)}
    for _, hoy in d.groupby(d["inicio"].dt.date):
        partidos = hoy.to_dict("records")
        ligas = {c: l for c, x in acum.items() if (l := x.league(c)) is not None}
        for m in partidos:
            home, away = m["home_team"], m["away_team"]
            valores = {c: (*acum[c].sides(l, home, away), *l[2:]) for c, l in ligas.items()}
            for nombre, pr in _markets(valores).items():
                acierto = _hit(m, nombre, pr)
                if acierto is not None:
                    filas.append({"competition": code, "inicio": m["inicio"], "home_team": m["home_team"],
                                  "away_team": m["away_team"], "mercado": nombre, "pick": pr["pick"],
                                  "prob": pr["prob"], "esperado": pr["base"], "acierto": bool(acierto)})
        for m in partidos:
            for c, x in acum.items():
                x.add(m["home_team"], m["away_team"], m[f"{c}_home"], m[f"{c}_away"])
    return pd.DataFrame(filas)


def save_strength(codes: list[str] | None = None, workers: int = 2) -> pd.DataFrame:
    """Recalcula y guarda la fuerza por liga y por equipo de todas las ligas."""
    codes = codes or list(scores365.PLAN_COMPETITION_IDS)
    with ProcessPoolExecutor(workers) as pool:
        partes = [p for p in pool.map(backtest, codes) if not p.empty]
    if not partes:
        return pd.DataFrame()
    largo = pd.concat(partes, ignore_index=True)
    equipos = pd.concat([largo.assign(equipo=largo["home_team"]), largo.assign(equipo=largo["away_team"])])
    tablas = []
    for d in (largo.assign(equipo=""), equipos):  # equipo vacío = toda la liga
        t = d.groupby(["competition", "equipo", "mercado"]).agg(
            predicciones=("acierto", "size"), acierto=("acierto", "mean"), esperado=("esperado", "mean")).reset_index()
        t["diferencia"] = 100 * (t["acierto"] - t["esperado"])
        tablas.append(t)
    t = pd.concat(tablas, ignore_index=True).round({"acierto": 4, "esperado": 4, "diferencia": 2})
    t.to_csv(STRENGTH_PATH, index=False)
    return largo


def load_strength() -> pd.DataFrame:
    return pd.read_csv(STRENGTH_PATH, keep_default_na=False) if STRENGTH_PATH.exists() else pd.DataFrame()


def match_strength(fuerzas: pd.DataFrame, code: str, home: str, away: str) -> dict[str, tuple[float | None, int]]:
    """{mercado: (fuerza en puntos, predicciones)} con la misma mezcla de la Jornada (liga + los dos equipos)."""
    from .reports import match_strength as mezcla

    if fuerzas.empty:
        return {m: (None, 0) for m in MARKETS}
    f = fuerzas[fuerzas["competition"] == code]  # por liga: hay equipos con el mismo nombre en dos países
    liga = f[f["equipo"] == ""].set_index(["competition", "mercado"])[["diferencia", "predicciones"]]
    equipo = f[f["equipo"] != ""].set_index(["equipo", "mercado"])[["diferencia", "predicciones"]]
    return {m: mezcla(liga, equipo, code, home, away, m) for m in MARKETS}


def _form(d: pd.DataFrame, team: str) -> dict[str, str]:
    """{cifra: valor} de los últimos partidos del equipo en su liga; vacío sin historial."""
    if d.empty:
        return {}
    x = d[(d["home_team"] == team) | (d["away_team"] == team)].tail(FORM_GAMES)
    if x.empty:
        return {}
    local = x["home_team"] == team
    gf, gc = x["gol_home"].where(local, x["gol_away"]), x["gol_away"].where(local, x["gol_home"])
    salida = {"Gan": f"{(gf > gc).mean():.0%}", "Amb": f"{((gf > 0) & (gc > 0)).mean():.0%}",
              "+2.5": f"{(gf + gc > 2.5).mean():.0%}", "Inv": f"{(gc == 0).mean():.0%}"}
    for col, corto in (("sot", "Puerta"), ("cor", "Cor"), ("tar", "Tar")):
        v = x[f"{col}_home"].where(local, x[f"{col}_away"]).dropna()
        if len(v):
            salida[corto] = f"{v.mean():.1f}"
    return salida


def _form_pair(d: pd.DataFrame, home: str, away: str) -> str:
    """'Gan 60/48 · Amb 47/24 ...' (local/visitante). Abreviado y sin '%' para que se lea entero en la celda."""
    a, b = _form(d, home), _form(d, away)
    a, b = ({k: v.rstrip("%") for k, v in x.items()} for x in (a, b))
    partes = [f"{k} {a.get(k, '-')}/{b.get(k, '-')}" for k in ("Gan", "Amb", "+2.5", "Inv", "Puerta", "Cor", "Tar")
              if k in a or k in b]
    return " · ".join(partes) or "Sin datos"


def day_games(fecha_iso: str) -> list[dict]:
    """Partidos por jugar de estas ligas en el día de Colombia (una consulta gratis)."""
    ini = datetime.strptime(fecha_iso, "%Y-%m-%d").replace(tzinfo=timezone(timedelta(hours=-5)))
    desde, hasta = ini.astimezone(timezone.utc), (ini + timedelta(days=1)).astimezone(timezone.utc)
    codigo = {v: k for k, v in scores365.PLAN_COMPETITION_IDS.items()}
    datos = scores365._get("/games/", {"competitions": ",".join(map(str, codigo)), "startDate": desde.strftime("%d/%m/%Y"),
                                       "endDate": hasta.strftime("%d/%m/%Y")})
    if datos is None:
        raise RuntimeError("365scores no respondió")
    d, h = (x.strftime("%Y-%m-%dT%H:%M:%SZ") for x in (desde, hasta))
    return [{"competition": codigo[g["competitionId"]], "utc_date": scores365._utc(g.get("startTime")),
             "home_team": (g.get("homeCompetitor") or {}).get("name"), "away_team": (g.get("awayCompetitor") or {}).get("name")}
            for g in datos.get("games", []) if g.get("competitionId") in codigo
            and g.get("statusGroup") == scores365.STATUS_SCHEDULED and d <= scores365._utc(g.get("startTime")) < h]


def day_table(fecha_iso: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(tabla para mostrar, fuerza por mercado con el mismo índice) de los partidos del día."""
    fuerzas, ligas, filas, colores = load_strength(), {}, [], []
    for g in sorted(day_games(fecha_iso), key=lambda x: (x["utc_date"], x["competition"])):
        code, home, away = g["competition"], g["home_team"], g["away_team"]
        if code not in ligas:
            d = league_frame(code)
            ligas[code] = (d, fit_all(d) if not d.empty else {})
        d, ajustes = ligas[code]
        pr = predict(ajustes, home, away)
        fila = {"Partido": f"{home} vs {away}", "Liga": config.competition_name(code), "utc_date": g["utc_date"],
                "xG": "-", "1X2": "Sin datos", "Over 2.5 %": None, "BTTS %": None}
        if "1X2" in pr:
            p = pr["1X2"]
            fila.update({"xG": f"{p['xg'][0]:.2f} - {p['xg'][1]:.2f}", "1X2": f"{p['home']:.0%} / {p['draw']:.0%} / {p['away']:.0%}",
                         "Over 2.5 %": 100 * pr["Over 2.5 %"]["p"], "BTTS %": 100 * pr["BTTS %"]["p"]})
        for nombre, _ in STATS.values():
            x = pr.get(nombre)
            fila[nombre] = (f"{x['pick'].capitalize()} de {x['linea']:g} · {x['esperado']:.1f} esp. ({x['prob']:.0%})"
                            if x else "Sin datos")
        f = {m: (v if m in pr else None) for m, (v, _) in match_strength(fuerzas, code, home, away).items()}
        orden = sorted(((m, v) for m, v in f.items() if v is not None), key=lambda t: -t[1])
        corto = {"Over 2.5 %": "Goles", "BTTS %": "Ambos anotan"}
        fila["Últimos 10 partidos"] = _form_pair(d, home, away)
        fila["Fuerza (mayor → menor)"] = " · ".join(
            f"{corto.get(m, m)} {'▲' if v >= 3 else '▼' if v <= -3 else '='}{abs(v):.0f}" for m, v in orden) or "Sin datos"
        fila["Marcador top"] = pr["1X2"]["marcador"] if "1X2" in pr else "-"
        n = [int(((d["home_team"] == t) | (d["away_team"] == t)).sum()) if not d.empty else 0 for t in (home, away)]
        fila["⚠"] = f"Pocos partidos ({min(n)})" if min(n) < MIN_TEAM_GAMES else ""
        filas.append(fila)
        colores.append(f)
    return pd.DataFrame(filas), pd.DataFrame(colores, columns=MARKETS)


def update() -> None:
    ids = list(scores365.PLAN_COMPETITION_IDS.values())
    dc.update(ids, desde=DESDE)
    dc.update_stats(ids, desde=STATS_DESDE)


if __name__ == "__main__":
    update()
    largo = save_strength()
    print(f"Fuerza de {largo['competition'].nunique() if not largo.empty else 0} ligas, {len(largo)} predicciones")
