"""
Calculadora de cobertura: oferta (una o varias apuestas del mismo partido) y
contraoferta en vivo (pedido del usuario, dic-2026).

Tres piezas:
1. Propuestas: para cada opción del partido (1X2, doble oportunidad, goles 2.5,
   ambos marcan), qué pasó en los partidos capturados en vivo cuya cuota al
   inicio se parecía a la de ahora, con la regla "cubrir apenas la contraoferta
   asegure al menos META de lo apostado; si nunca pasa, dejarla correr".
2. La selección del usuario (una o varias opciones) simulada igual, en los
   partidos más parecidos, con la contraoferta óptima en cada foto.
3. La contraoferta de ahora: cuánto poner en cada mercado de BWIN (o de otra
   casa, si se escribe su cuota) para que la peor salida deje la mayor ganancia
   posible. Es un problema lineal: maximizar t con, para cada marcador final
   todavía posible, ganancia(marcador) >= t.

Lo que dijo el backtest antes de construirla (641 partidos, BWIN, fotos cada
5 min): ninguna regla gana plata en total; la más estable (1X al inicio con
cuota <= 1.25, cubriendo desde +2%) termina en ganancia ~90% de las veces y
pierde 3-5% de lo apostado, porque el 10% que falla se pierde completo. La
calculadora muestra esas cifras tal cual: sirve para cubrir bien, no promete
ganancia segura. Con la cuota de otra casa en la contraoferta el costo baja.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from . import bet_analyzer as ba
from . import config

LIVE_PATH = config.ROOT_DIR / "data" / "tracking" / "live_odds_snapshots.csv"
META = 0.02          # cubrir cuando la contraoferta asegura >= 2% de lo apostado en la oferta
VECINOS = 150        # partidos históricos más parecidos por cuota para las propuestas
VECINOS_SELECCION = 100
# La contraoferta no pasa de lo que puede pagar la oferta: con más plata, la
# optimización se pone a explotar cuotas cruzadas entre mercados de una misma foto
# (4.3% de las fotos de BWIN, casi siempre partidos decididos con cuotas 1.01 contra
# 201) y la ganancia sale inflada.

H, A = ba.H, ba.A
# Opciones de la oferta: clave de las fotos (co_<clave>) y etiqueta de bet_analyzer.markets
OPCIONES = [
    ("home", "Gana {home}"), ("draw", "Empate"), ("away", "Gana {away}"),
    ("dc_1x", "{home} o empate (1X)"), ("dc_x2", "{away} o empate (X2)"),
    ("dnb_home", "Empate no válido: {home}"), ("dnb_away", "Empate no válido: {away}"),
    ("over", "Más de 2.5 goles"), ("under", "Menos de 2.5 goles"),
    ("btts_yes", "Ambos marcan: sí"), ("btts_no", "Ambos marcan: no"),
]
MASCARA = {
    "home": H > A, "draw": H == A, "away": H < A, "dc_1x": H >= A, "dc_x2": H <= A,
    "dnb_home": ba.result_grid(H > A, H == A), "dnb_away": ba.result_grid(H < A, H == A),
    "over": H + A > 2.5, "under": H + A < 2.5, "btts_yes": (H > 0) & (A > 0), "btts_no": (H == 0) | (A == 0),
}


def label(clave: str, home: str, away: str) -> str:
    return dict(OPCIONES)[clave].format(home=home, away=away)


# Las fotos en vivo no guardan el empate no válido: se reconstruye con 1X2, porque
# apostar al equipo y al empate lo justo para recuperar equivale a cuota·(1 - 1/empate).
# Contra la cuota real de BWIN antes del partido (839 y 871 partidos): mediana de
# real/reconstruida 1.008 local y 1.003 visitante.
DNB = {"dnb_home": "home", "dnb_away": "away"}


def _q(fila: dict, clave: str) -> float | None:
    if clave in DNB:
        q, x = _q(fila, DNB[clave]), _q(fila, "draw")
        v = q * (1 - 1 / x) if q and x else 0
        return v if v > 1 else None
    try:
        v = float(fila.get(f"co_{clave}"))
    except (TypeError, ValueError):
        return None
    return v if v == v and v > 1 else None


# --- Contraoferta óptima (programa lineal) -------------------------------------------

def best_cover(entradas: list[tuple[np.ndarray, float, float]], opciones: list[tuple[str, np.ndarray, float]],
               h0: int = 0, a0: int = 0, tope: float | None = None) -> dict:
    """Máscara = booleana o reja de bet_analyzer (con ba.VOID donde devuelven).
    entradas: [(máscara, cuota, monto)]; opciones: [(nombre, máscara, cuota)] para cubrir.
    Devuelve {"garantia": peor ganancia con la contraoferta, "sin_cubrir": peor sin ella,
    "montos": {nombre: monto}} sobre los marcadores finales todavía posibles (>= h0-a0)."""
    posible = (H >= h0) & (A >= a0)
    if not posible.any():
        posible = (H == min(h0, ba.N - 1)) & (A == min(a0, ba.N - 1))
    total = sum(m for _, _, m in entradas)
    pago = sum((ba.payout(mk, q) * m for mk, q, m in entradas), np.zeros(H.shape))[posible] - total
    if not opciones:
        return {"garantia": float(pago.min()), "sin_cubrir": float(pago.min()), "montos": {}}
    coef = np.array([ba.payout(mk[posible], q) - 1 for _, mk, q in opciones]).T  # celdas x opciones
    filas, idx = np.unique(np.column_stack([pago, coef]).round(9), axis=0, return_index=True)
    e, c = filas[:, 0], filas[:, 1:]
    n = c.shape[1]
    # variables: montos (n) y t; max t  <=>  min -t ;  t - c·s <= e
    a_ub = np.column_stack([-c, np.ones(len(e))])
    b_ub = e
    tope = max(q * m for _, q, m in entradas) if tope is None else tope
    a_ub = np.vstack([a_ub, np.r_[np.ones(n), 0.0]])
    b_ub = np.r_[b_ub, tope]
    r = linprog(np.r_[np.zeros(n), -1.0], A_ub=a_ub, b_ub=b_ub,
                bounds=[(0, None)] * n + [(None, None)], method="highs")
    sin = float(pago.min())
    if not r.success or -r.fun <= sin + 1e-9:
        return {"garantia": sin, "sin_cubrir": sin, "montos": {}}
    montos = {opciones[j][0]: float(r.x[j]) for j in range(n) if r.x[j] > 1e-6}
    return {"garantia": float(-r.fun), "sin_cubrir": sin, "montos": montos}


def sure_bet(opciones: list[tuple[str, np.ndarray, float]], h0: int = 0, a0: int = 0) -> dict | None:
    """Ganancia segura SOLO con las opciones (sin oferta): cuotas que se cruzan entre
    mercados o entre casas. {"ganancia": por cada 1 apostado, "montos": {nombre: parte}} o None."""
    if not opciones:
        return None
    nada = [(np.zeros(H.shape, dtype=bool), 1.01, 1e-12)]
    r = best_cover(nada, opciones, h0, a0, tope=1.0)
    if r["garantia"] <= 1e-6 or not r["montos"]:
        return None
    apostado = sum(r["montos"].values())
    return {"ganancia": r["garantia"] / apostado, "montos": {k: v / apostado for k, v in r["montos"].items()}}


def outcome_net(entradas, cobertura: list[tuple[np.ndarray, float, float]], h: int, a: int) -> float:
    """Neto final con el marcador h-a (apuestas de la oferta + de la contraoferta)."""
    h, a = min(h, ba.N - 1), min(a, ba.N - 1)
    todo = list(entradas) + list(cobertura)
    return float(sum(m * float(ba.payout(mk[h, a], q)) for mk, q, m in todo) - sum(m for _, _, m in todo))


# --- Historial: partidos con fotos en vivo -------------------------------------------

def _p_local(f: dict) -> float | None:
    v = [_q(f, k) for k in ("home", "draw", "away")]
    if None in v:
        return None
    i = [1 / x for x in v]
    return 100 * i[0] / sum(i)


def _sin_suspensiones(fotos: list[dict]) -> list[dict]:
    """Quita fotos con un 1X2 que salta >10 pts y vuelve en la siguiente sin cambio de
    marcador (mercado suspendido o revisión del VAR: a esa cuota no se podía apostar)."""
    p = [_p_local(f) for f in fotos]
    sc = [(f.get("home_score"), f.get("away_score")) for f in fotos]
    malas = set()
    for i in range(1, len(fotos) - 1):
        if None in (p[i - 1], p[i], p[i + 1]) or not (sc[i - 1] == sc[i] == sc[i + 1]):
            continue
        d1, d2 = p[i] - p[i - 1], p[i + 1] - p[i]
        if abs(d1) > 10 and abs(d2) > 10 and d1 * d2 < 0:
            malas.add(i)
    return [f for i, f in enumerate(fotos) if i not in malas]


@lru_cache(maxsize=2)
def _history(mtime: float) -> tuple:
    if not LIVE_PATH.exists():
        return ()
    lv = pd.read_csv(LIVE_PATH, low_memory=False).sort_values("fetched_at")
    partidos = []
    for _, g in lv.groupby("event_id"):
        fotos = _sin_suspensiones(g.to_dict("records"))
        if not fotos or max(f["game_minute"] for f in fotos if f["game_minute"] == f["game_minute"]) < 88:
            continue
        ini = next((i for i, f in enumerate(fotos) if f["game_minute"] <= 5
                    and f["home_score"] == 0 and f["away_score"] == 0), None)
        if ini is None:
            continue
        fin = fotos[-1]
        partidos.append({"entrada": fotos[ini], "resto": fotos[ini + 1:],
                         "h": int(fin["home_score"]), "a": int(fin["away_score"])})
    return tuple(partidos)


def history() -> tuple:
    return _history(LIVE_PATH.stat().st_mtime if LIVE_PATH.exists() else 0.0)


_COMPLEMENTO = {  # contraoferta "natural" de cada opción: [(claves que cubren el resto)]
    "home": [("draw", "away"), ("dc_x2",)], "draw": [("home", "away")], "away": [("home", "draw"), ("dc_1x",)],
    "dc_1x": [("away",)], "dc_x2": [("home",)], "over": [("under",)], "under": [("over",)],
    "btts_yes": [("btts_no",)], "btts_no": [("btts_yes",)],
    "dnb_home": [("draw", "away"), ("dc_x2",)], "dnb_away": [("draw", "home"), ("dc_1x",)],
}


def _suma_complemento(f: dict, clave: str, q1: float) -> float | None:
    """Σ 1/cuota de la contraoferta más barata, por cada 1 que paga la oferta."""
    sumas = []
    for grupo in _COMPLEMENTO[clave]:
        qs = [_q(f, k) for k in grupo]
        if None not in qs:
            peso = [1 - 1 / q1 if clave in DNB and k == "draw" else 1 for k in grupo]  # al empate ya vuelve 1
            sumas.append(sum(w / x for w, x in zip(peso, qs)))
    return min(sumas) if sumas else None


def _neto(clave: str, q: float, h: int, a: int) -> float:
    """Ganancia por cada 1 apostado sin cubrir: cuota - 1, 0 si la devuelven, o -1."""
    return outcome_net([(MASCARA[clave], q, 1.0)], [], h, a)


def min_cover_odds(clave: str, q1: float, meta: float = META) -> float | None:
    """Cuota (o 1/Σ de las cuotas, si son dos) que debe alcanzar la contraoferta natural
    para asegurar `meta` de lo apostado: q1·(1 - 1/q1 - Σ1/qc) >= meta."""
    resto = (q1 - 1 - meta) / q1
    return 1 / resto if resto > 0 else None


def proposals(cuotas_ahora: dict[str, float], meta: float = META, vecinos: int = VECINOS) -> pd.DataFrame:
    """Una fila por opción con cuota: qué pasó en los `vecinos` partidos con la cuota de
    entrada más parecida (cubriendo con la contraoferta natural desde `meta`)."""
    hist = history()
    filas = []
    for clave, _ in OPCIONES:
        q1 = cuotas_ahora.get(clave)
        if not q1 or not hist:
            continue
        casos = [(abs(math.log(_q(p["entrada"], clave)) - math.log(q1)), p) for p in hist if _q(p["entrada"], clave)]
        casos = [p for _, p in sorted(casos, key=lambda t: t[0])[:vecinos]]
        res = []
        for p in casos:
            qe = _q(p["entrada"], clave)
            hecho = None
            for f in p["resto"]:
                s = _suma_complemento(f, clave, qe)
                if s is not None and qe * (1 - 1 / qe - s) >= meta:
                    hecho = (qe * (1 - 1 / qe - s), qe * (1 / qe + s), f["game_minute"])
                    break
            if hecho:
                res.append({"neto": hecho[0], "apostado": hecho[1], "cubierta": True, "minuto": hecho[2]})
            else:
                res.append({"neto": _neto(clave, qe, p["h"], p["a"]), "apostado": 1.0, "cubierta": False, "minuto": None})
        d = pd.DataFrame(res)
        if d.empty:
            continue
        cub = d[d.cubierta]
        filas.append({
            "clave": clave, "cuota": q1, "n": len(d),
            "pct_ganancia": 100 * (d.neto > 1e-9).mean(),
            "pct_devuelta": 100 * (d.neto.abs() <= 1e-9).mean(),
            "roi": 100 * d.neto.sum() / d.apostado.sum(),
            "pct_cubierta": 100 * d.cubierta.mean(),
            "minuto": float(cub.minuto.median()) if not cub.empty else None,
            "asegurado": 100 * float(cub.neto.median()) if not cub.empty else None,
            "cuota_min": min_cover_odds(clave, q1, meta),
        })
    return pd.DataFrame(filas).sort_values(["pct_ganancia", "roi"], ascending=False).reset_index(drop=True) \
        if filas else pd.DataFrame()


def selection_stats(claves: list[str], cuotas: list[float], montos: list[float], meta: float = META,
                    vecinos: int = VECINOS_SELECCION) -> dict | None:
    """La selección (una o varias opciones) simulada en los partidos con cuotas de entrada
    más parecidas: en cada foto, la contraoferta óptima con los 9 mercados de las fotos;
    se cubre cuando asegura >= meta de lo apostado en la oferta."""
    hist = history()
    if not hist or not claves:
        return None
    casos = []
    for p in hist:
        qs = [_q(p["entrada"], k) for k in claves]
        if None in qs:
            continue
        casos.append((sum((math.log(x) - math.log(y)) ** 2 for x, y in zip(qs, cuotas)), qs, p))
    casos = sorted(casos, key=lambda t: t[0])[:vecinos]
    if not casos:
        return None
    total = sum(montos)
    res = []
    for _, qs, p in casos:
        entradas = [(MASCARA[k], q, m) for k, q, m in zip(claves, qs, montos)]
        cubierta, minuto, neto, apostado = None, None, None, total
        for f in p["resto"]:
            ops = [(k, MASCARA[k], _q(f, k)) for k, _ in OPCIONES if k not in DNB and _q(f, k)]
            if not ops:
                continue
            r = best_cover(entradas, ops, int(f["home_score"]), int(f["away_score"]))
            if r["montos"] and r["garantia"] >= meta * total:
                if sure_bet(ops, int(f["home_score"]), int(f["away_score"])):
                    continue  # cuotas cruzadas dentro de la foto: no se podían apostar así
                cubierta = [(MASCARA[k], dict((o[0], o[2]) for o in ops)[k], m) for k, m in r["montos"].items()]
                minuto = f["game_minute"]
                apostado = total + sum(m for _, _, m in cubierta)
                break
        neto = outcome_net(entradas, cubierta or [], p["h"], p["a"])
        res.append({"neto": neto, "apostado": apostado, "cubierta": cubierta is not None, "minuto": minuto})
    d = pd.DataFrame(res)
    cub = d[d.cubierta]
    return {"n": len(d), "pct_ganancia": 100 * (d.neto > 1e-9).mean(),
            "pct_devuelta": 100 * (d.neto.abs() <= 1e-9).mean(), "roi": 100 * d.neto.sum() / d.apostado.sum(),
            "pct_cubierta": 100 * d.cubierta.mean(),
            "minuto": float(cub.minuto.median()) if not cub.empty else None,
            "peor": float(d.neto.min()), "promedio": float(d.neto.mean())}


# --- Probabilidad de cada marcador en vivo -------------------------------------------

def live_matrix(lineas: pd.DataFrame, h0: int, a0: int) -> np.ndarray | None:
    """Matriz de marcadores FINALES con el partido en h0-a0: goles que faltan de cada
    equipo que mejor explican las cuotas en vivo (1X2, goles, ambos marcan)."""
    objetivos = ba.odds_targets(lineas)
    if objetivos is None:
        return None
    (p1, px, p2), goles, btts = objetivos
    rho = ba.params()["rho"]

    def final(v):
        rest = ba.score_matrix(*np.exp(v), rho if (h0, a0) == (0, 0) else 0.0)
        m = np.zeros_like(rest)
        n = rest.shape[0]
        m[min(h0, n - 1):, min(a0, n - 1):] = rest[:n - min(h0, n - 1), :n - min(a0, n - 1)]
        return m / m.sum()

    def error(v):
        m = final(v)
        e = [np.tril(m, -1).sum() - p1, np.trace(m) - px, np.triu(m, 1).sum() - p2]
        e += [m[H + A > l].sum() - q for l, q in goles]
        if btts is not None:
            e.append(m[1:, 1:].sum() - btts)
        return float(np.square(e).sum())

    r = minimize(error, np.log([0.8, 0.7]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-10})
    return final(r.x)


# --- Partidos del día (por jugar y en vivo) ------------------------------------------

def matches_now(fecha_iso: str) -> list[dict]:
    """Partidos del día (hora de Colombia) por jugar o EN VIVO en las ligas y copas del
    proyecto, con marcador y minuto: la contraoferta se arma sobre todo en vivo."""
    from datetime import datetime, timedelta, timezone

    from . import scores365

    ids = {v: k for k, v in {**scores365.COMPETITION_IDS, **scores365.CUP_COMPETITION_IDS}.items()}
    ini = datetime.strptime(fecha_iso, "%Y-%m-%d").replace(tzinfo=timezone(timedelta(hours=-5)))
    desde, hasta = ini.astimezone(timezone.utc), (ini + timedelta(days=1)).astimezone(timezone.utc)
    data = scores365._get("/games/", {"competitions": ",".join(map(str, ids)),
                                      "startDate": desde.strftime("%d/%m/%Y"),
                                      "endDate": hasta.strftime("%d/%m/%Y")}) or {}
    a, b = desde.strftime("%Y-%m-%dT%H:%M:%SZ"), hasta.strftime("%Y-%m-%dT%H:%M:%SZ")
    salida = []
    for g in data.get("games", []):
        inicio = scores365._utc(g.get("startTime"))
        estado = g.get("statusGroup")
        if estado not in (scores365.STATUS_SCHEDULED, scores365.STATUS_LIVE) or not (inicio and a <= inicio < b):
            continue
        if g.get("competitionId") not in ids:
            continue
        hc_, ac_ = g.get("homeCompetitor") or {}, g.get("awayCompetitor") or {}
        salida.append({"game_id": int(g["id"]), "competition": ids[g["competitionId"]], "utc_date": inicio,
                       "home": hc_.get("name") or "Local", "away": ac_.get("name") or "Visitante",
                       "live": estado == scores365.STATUS_LIVE, "minute": g.get("gameTime"),
                       "home_score": scores365._score(hc_) or 0, "away_score": scores365._score(ac_) or 0})
    return sorted(salida, key=lambda p: (not p["live"], p["utc_date"], p["home"]))
