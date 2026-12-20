"""
Calibración semanal del Analizador de cuotas (dic-2026, pedido del usuario).

Cada lunes, después de actualizar resultados y cuotas, recalcula con TODOS los
partidos terminados los parámetros que usa bet_analyzer:

    rho      corrección de marcadores bajos (0-0, 1-0, 0-1, 1-1)
    goles    factor sobre los goles esperados que dan las cuotas
    ventaja  factor sobre la diferencia entre favorito y no favorito
             (>1: el favorito rinde más de lo que dice la cuota)
    red_tol  probabilidad que se cede por dejar menos marcadores en rojo

y repite la simulación de la jugada recomendada (cifras que muestra la app).

Datos: cuotas históricas de football-data.co.uk (odds_patterns, la vista
Cuotas) + cuotas de BWIN guardadas (events365).

Freno contra el azar: rho/goles/ventaja se ajustan con el 70% más viejo y se
prueban en el 30% más nuevo. Solo reemplazan a los valores base si ahí bajan el
error del marcador exacto en más de 2 errores estándar y no empeoran en los
partidos de BWIN. Si no, quedan los valores base.

Uso:
    python -m src.odds_calibration            # solo muestra
    python -m src.odds_calibration --guardar  # escribe data/tracking/odds_calibration.json
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from . import bet_analyzer as ba

TRAIN_SHARE = 0.70
MIN_SE = 2.0             # mejora mínima en la prueba, en errores estándar
MIN_MATCHES = 1000
BOUNDS = {"rho": (-0.25, 0.10), "goles": (0.90, 1.10), "ventaja": (0.85, 1.20)}
RED_TOLS = (0.005, 0.01, 0.02, 0.03, 0.05)
RED_COST = 0.012         # se elige el margen más amplio que cueste en promedio hasta 1.2 puntos
MIN_PLAYS = 300          # con menos jugadas simuladas no se toca red_tol
SIM_GAINS = (0.1, 0.3, 0.5, 1.0)
BASE_GAIN = 0.3          # la ganancia mínima que la app trae por defecto
MAX_SIM = 1500           # partidos más recientes que se simulan (tiempo del servidor)

# Objetivos que se sacan de las cuotas: 1X2, más de 0.5 ... 7.5 goles, ambos marcan.
GOAL_LINES = [x + 0.5 for x in range(8)]
MASKS = np.array([ba.H > ba.A, ba.H == ba.A, ba.H < ba.A] + [ba.H + ba.A > l for l in GOAL_LINES]
                 + [(ba.H > 0) & (ba.A > 0)]).reshape(12, -1).astype(float)
BTTS = 11


# --- Datos ---------------------------------------------------------------------------

def _history() -> pd.DataFrame:
    """Partidos de football-data.co.uk: objetivos según las cuotas y marcador."""
    from . import odds_patterns
    d = odds_patterns.load().dropna(subset=["Avg>2.5", "Avg<2.5"])
    filas = []
    for f, h, a, q1, qx, q2, o, u in zip(pd.to_datetime(d["Date"], format="mixed", dayfirst=True), d.FTHG, d.FTAG,
                                         d.AvgH, d.AvgD, d.AvgA, d["Avg>2.5"], d["Avg<2.5"]):
        if min(q1, qx, q2, o, u) <= 1:
            continue
        t = np.full(12, np.nan)
        t[:3] = ba._power_devig([1 / q1, 1 / qx, 1 / q2])
        t[3 + GOAL_LINES.index(2.5)] = u / (o + u)
        filas.append((f, "historico", -1, int(h), int(a), t))
    return pd.DataFrame(filas, columns=["fecha", "fuente", "game_id", "h", "a", "t"])


def _bwin() -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Partidos terminados con cuotas de BWIN, y sus cuotas por partido."""
    from . import events365
    g = events365.load_games().drop_duplicates("game_id").dropna(subset=["home_goals", "away_goals"])
    g = g.set_index("game_id")
    o = pd.read_csv(events365.ODDS_PATH)
    o = o[(pd.to_numeric(o["odds"], errors="coerce") > 1) & o["game_id"].isin(g.index)]
    filas, lineas = [], {}
    for gid, x in o.groupby("game_id"):
        x = x.reset_index(drop=True)
        obj = ba.odds_targets(x)
        if obj is None:
            continue
        p1x2, goles, btts = obj
        t = np.full(12, np.nan)
        t[:3] = p1x2
        for l, p in goles:
            if l in GOAL_LINES:
                t[3 + GOAL_LINES.index(l)] = p
        if btts is not None:
            t[BTTS] = btts
        filas.append((pd.Timestamp(g.start_utc[gid]).tz_localize(None), "bwin", int(gid),
                      int(g.home_goals[gid]), int(g.away_goals[gid]), t))
        lineas[int(gid)] = x
    return pd.DataFrame(filas, columns=["fecha", "fuente", "game_id", "h", "a", "t"]), lineas


def _without_repeats(hist: pd.DataFrame, bwin: pd.DataFrame) -> pd.DataFrame:
    """Quita del histórico los partidos que ya están en BWIN (contarían doble y
    la mejora parecería más segura de lo que es). Los nombres no coinciden entre
    fuentes: es el mismo si cae el mismo día (±1), con igual marcador y 1X2 parecido."""
    por_marcador = {k: (g.fecha.to_numpy(), np.stack(g.t.to_list())[:, :3]) for k, g in bwin.groupby(["h", "a"])}

    def repetido(r) -> bool:
        if (r.h, r.a) not in por_marcador:
            return False
        fechas, p = por_marcador[(r.h, r.a)]
        cerca = np.abs((fechas - np.datetime64(r.fecha)) / np.timedelta64(1, "h") - 12) <= 36
        return bool((cerca & (np.abs(p - r.t[:3]).max(axis=1) < 0.06)).any())

    return hist[[not repetido(r) for r in hist.itertuples(index=False)]]


# --- Ajuste de todos los partidos a la vez ---------------------------------------------

_K = np.arange(ba.N)


def _matrices(v: np.ndarray, rho: float) -> np.ndarray:
    """score_matrix para muchos partidos: v = log(goles) (n, 2) -> (n, N*N)."""
    hx, ax = np.exp(v[:, 0]), np.exp(v[:, 1])
    ph = np.exp(_K * v[:, :1] - hx[:, None] - gammaln(_K + 1))
    pa = np.exp(_K * v[:, 1:] - ax[:, None] - gammaln(_K + 1))
    m = ph[:, :, None] * pa[:, None, :]
    m[:, 0, 0] *= np.maximum(1 - hx * ax * rho, 0)
    m[:, 0, 1] *= np.maximum(1 + hx * rho, 0)
    m[:, 1, 0] *= np.maximum(1 + ax * rho, 0)
    m[:, 1, 1] *= max(1 - rho, 0)
    m = m.reshape(len(v), -1)
    return m / m.sum(axis=1, keepdims=True)


def _fit_goals(t: np.ndarray, rho: float, v: np.ndarray | None = None, pasos: int = 12) -> np.ndarray:
    """Log de los goles esperados que mejor explican las cuotas (Gauss-Newton)."""
    w, obj = ~np.isnan(t), np.nan_to_num(t)
    v = np.tile(np.log([1.4, 1.1]), (len(t), 1)) if v is None else v.copy()
    eps = 1e-5
    for _ in range(pasos):
        r = (_matrices(v, rho) @ MASKS.T - obj) * w
        j = np.stack([((_matrices(v + eps * np.eye(2)[k], rho) @ MASKS.T - obj) * w - r) / eps for k in (0, 1)], 2)
        jtj = np.einsum("nki,nkj->nij", j, j) + 1e-9 * np.eye(2)
        paso = np.linalg.solve(jtj, np.einsum("nki,nk->ni", j, r)[:, :, None])[:, :, 0]
        v = np.clip(v - np.clip(paso, -0.5, 0.5), np.log(0.05), np.log(7.0))
        if np.abs(paso).max() < 1e-6:
            break
    return v


def _errors(d: pd.DataFrame, t: np.ndarray, p: dict, v0: np.ndarray | None = None) -> np.ndarray:
    """Error logarítmico del marcador exacto de cada partido con los parámetros `p`."""
    v = _fit_goals(t, p["rho"], v0)
    hx, ax = ba.adjust_goals(np.exp(v[:, 0]), np.exp(v[:, 1]), p)
    m = _matrices(np.log(np.column_stack([hx, ax])), p["rho"])
    i = np.minimum(d.h.to_numpy(), ba.N - 1) * ba.N + np.minimum(d.a.to_numpy(), ba.N - 1)
    return -np.log(np.maximum(m[np.arange(len(d)), i], 1e-9))


def _fit_params(d: pd.DataFrame) -> dict:
    t = np.stack(d.t.to_list())
    v0 = _fit_goals(t, ba.DEFAULTS["rho"])
    claves = list(BOUNDS)

    def f(x):
        p = dict(zip(claves, (float(np.clip(a, *BOUNDS[k])) for k, a in zip(claves, x))))
        return float(_errors(d, t, p, v0).mean())

    ini = np.array([ba.DEFAULTS[k] for k in claves])
    simplex = np.vstack([ini, ini + np.diag([0.04, 0.03, 0.05])])
    r = minimize(f, ini, method="Nelder-Mead",
                 options={"initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-7, "maxiter": 150})
    return {k: round(float(np.clip(a, *BOUNDS[k])), 4) for k, a in zip(claves, r.x)}


def fit_probability(d: pd.DataFrame) -> dict:
    """Parámetros candidatos, su prueba en los partidos más nuevos y si se adoptan."""
    base = {k: ba.DEFAULTS[k] for k in BOUNDS}
    d = d.sort_values("fecha", kind="stable").reset_index(drop=True)
    if len(d) < MIN_MATCHES:
        return {"params": base, "adoptado": False, "motivo": f"solo {len(d)} partidos", "partidos": len(d)}
    corte = d.fecha.iloc[int(len(d) * TRAIN_SHARE)]
    viejo, nuevo = d[d.fecha < corte], d[d.fecha >= corte].reset_index(drop=True)
    cand = _fit_params(viejo)
    t = np.stack(nuevo.t.to_list())
    mejora = _errors(nuevo, t, base) - _errors(nuevo, t, cand)
    ee = float(mejora.std(ddof=1) / np.sqrt(len(mejora)))
    bwin = mejora[(nuevo.fuente == "bwin").to_numpy()]
    m_bwin = float(bwin.mean()) if len(bwin) else 0.0
    ok = bool(mejora.mean() > MIN_SE * ee and m_bwin >= 0)
    motivo = ("mejora comprobada en partidos nuevos" if ok else "mejora, pero no en los partidos de BWIN"
              if mejora.mean() > MIN_SE * ee else "la mejora no se distingue del azar")
    return {"params": _fit_params(d) if ok else base, "adoptado": ok, "motivo": motivo, "candidato": cand,
            "partidos": len(d), "prueba": {"desde": f"{corte:%Y-%m-%d}", "partidos": len(nuevo),
                                           "mejora": round(float(mejora.mean()), 5), "error_estandar": round(ee, 5),
                                           "partidos_bwin": int(len(bwin)), "mejora_bwin": round(m_bwin, 5)}}


# --- Simulación de la jugada recomendada ------------------------------------------------

def simulate(d: pd.DataFrame, lineas: dict[int, pd.DataFrame], params: dict) -> dict:
    """Elige red_tol y mide la jugada recomendada (principal + 1 contraoferta)."""
    con_exacto = [g for g, x in lineas.items() if (x.line_type_id == ba.LINE_SCORE).any()]
    d = d[d.game_id.isin(con_exacto)].sort_values("fecha").tail(MAX_SIM)
    cat, filas, uno, margen = ba.markets("L", "V"), [], [], []
    for r in d.itertuples(index=False):
        x, h, a = lineas[r.game_id], min(r.h, ba.N - 1), min(r.a, ba.N - 1)
        m = ba.implied_matrix(x, params)[0]
        precios = ba._price_table(x)
        exactas = [q for k, q in precios.items() if k[0] == ba.LINE_SCORE]
        if len(exactas) >= 15:
            margen.append(sum(1 / q for q in exactas) - 1)
        q11 = precios.get((ba.LINE_SCORE, "Yes", "1-1"))
        if q11:
            uno.append(q11 - 1 if (r.h, r.a) == (1, 1) else -1.0)
        for g, tol in [(BASE_GAIN, t) for t in RED_TOLS] + [(g, None) for g in SIM_GAINS if g != BASE_GAIN]:
            j = ba.recommend(m, cat, x, 6000, g, 2, red_tol=tol if tol is not None else params["red_tol"])
            if j is None:
                continue
            neto = sum(s * q * cat[e].mask[h, a] for e, q, s in zip(j.labels, j.odds, j.stakes)) - j.total
            filas.append((g, tol, j.win_prob, neto > 0, neto / j.total, j.red_scores))
    s = pd.DataFrame(filas, columns=["g", "tol", "p", "gana", "neto", "rojos"])
    por_tol = s[s.g == BASE_GAIN].groupby("tol").agg(n=("p", "size"), p=("p", "mean"), rojos=("rojos", "mean"))
    red_tol = params["red_tol"]
    if len(por_tol) and por_tol.n.min() >= MIN_PLAYS:
        red_tol = float(por_tol.index[por_tol.p >= por_tol.p.iloc[0] - RED_COST].max())
    tabla = {}
    for g in SIM_GAINS:
        z = s[(s.g == g) & ((s.tol == red_tol) if g == BASE_GAIN else s.tol.isna())]
        if len(z):
            tabla[f"{g:.0%}"] = {"partidos": len(z), "promete": round(float(z.p.mean()), 4),
                                 "acerto": round(float(z.gana.mean()), 4), "rojos": round(float(z.rojos.mean()), 1),
                                 "retorno": round(float(z.neto.mean()), 4),
                                 "error_estandar": round(float(np.sqrt((z.p * (1 - z.p)).sum()) / len(z)), 4)}
    return {"red_tol": red_tol, "jugada": tabla, "partidos": len(d),
            "margenes_probados": {str(k): {"promete": round(float(v.p), 4), "rojos": round(float(v.rojos), 1)}
                                  for k, v in por_tol.iterrows()},
            "exacto_1_1": {"partidos": len(uno), "retorno": round(float(np.mean(uno)), 4)} if uno else None,
            "margen_exacto": round(float(np.mean(margen)), 4) if margen else None}


def calibrate() -> dict:
    bwin, lineas = _bwin()
    prob = fit_probability(pd.concat([_without_repeats(_history(), bwin), bwin], ignore_index=True))
    params = {**ba.DEFAULTS, **prob["params"]}
    sim = simulate(bwin, lineas, params)
    if sim["red_tol"] != params["red_tol"]:  # las otras ganancias se miden con el margen definitivo
        params["red_tol"] = sim["red_tol"]
        sim = simulate(bwin, lineas, params)
    return {"generado": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ultimo_partido": f"{bwin.fecha.max():%Y-%m-%d}", "params": params,
            "probabilidad": {k: v for k, v in prob.items() if k != "params"}, "simulacion": sim}


def main() -> None:
    r = calibrate()
    texto = json.dumps(r, ensure_ascii=False, indent=2)
    print(texto)
    if "--guardar" in sys.argv:
        tmp = ba.PARAMS_PATH.with_suffix(".tmp")
        tmp.write_text(texto + "\n", encoding="utf-8")
        os.replace(tmp, ba.PARAMS_PATH)  # nunca queda un archivo a medias
        print("Guardado:", ba.PARAMS_PATH)


if __name__ == "__main__":
    main()
