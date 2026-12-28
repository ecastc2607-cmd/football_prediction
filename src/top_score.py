"""
Marcador más probable de la tabla de la Jornada (dic-2026, pedido del usuario).

Antes salía de los goles esperados del modelo y acertaba lo mismo que decir siempre 1-1.
Ahora sale de las cuotas de BWIN de antes del partido (1X2, goles 2.5 y ambos anotan), con los
parámetros de la calibración semanal (odds_calibration.json). Si todavía no hay cuota, usa el
modelo con sus goles acercados al promedio (exageraba: marcaba 0-0 con 18% y salía 6%).

Medición (27-dic-2026), acierto del marcador exacto:
  786 partidos de la app con cuota    modelo 10.2%   cuotas 13.1%   siempre 1-1 10.2%
  2.429 de 5 ligas, 2025/26-2026/27   modelo 11.5%   cuotas 12.8%   siempre 1-1 11.2%
  1.539 de la app, sin cuotas         modelo 11.1%   encogido 12.3%
Sumarle a la cuota tiros al arco o un modelo ajustado por rival no la mejora.

    python -m src.top_score    # repite la medición con los partidos ya jugados de la app
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bet_analyzer as ba
from . import odds_api, scores365
from . import odds_calibration as oc

# Modelo sin cuota: total = g·1.32·(total/1.32)^k y diferencia^v, ajustado con 3.478 partidos de
# 2023/24-2024/25 y probado en los siguientes (error logarítmico -0.020 ±0.004) y en la app (-0.032 ±0.006).
MODEL_SHRINK = {"g": 1.042, "v": 0.862, "k": 0.492, "rho": -0.057}
MEAN_GOALS = 1.32

# Color: probabilidad del marcador frente a la de un partido corriente. En 9.612 partidos, con 13.5%
# o más acertó 15.3%; con menos de 11.5%, 9.6%. Ni la liga ni los equipos anticipan nada más.
TYPICAL, STRONG, WEAK = 0.12, 0.135, 0.115
COLOR_RANGE = 2.5  # puntos sobre TYPICAL con el color completo

HELP = """🎯 **Marcador top**: el marcador exacto más probable y su probabilidad. Sale de las **cuotas de BWIN** antes del \
partido (1X2, goles y ambos anotan), no de la columna xG; por eso a veces no coinciden. **"(modelo)"** = BWIN todavía no \
tiene cuota y se usa el modelo del proyecto, menos preciso; cambia solo cuando sale la cuota.

🎨 **Color**: 🔵 ▲ marcador fuerte (13,5% o más), gris normal, 🔴 ▼ débil (menos de 11,5%: partido muy abierto). Es la misma \
gama de las demás columnas, pero con otra escala: aquí 2,5 puntos ya dan el color completo.

**Cuánto acierta** (9.612 partidos de 5 ligas): los fuertes, **15 de cada 100**; los normales, 14; los débiles, 10. Un marcador \
exacto falla casi siempre, **aun en azul**, y las casas cobran cerca de 45% de margen en ese mercado: sirve para leer el \
partido, no como apuesta."""


def _price(e: dict, clave: str) -> float | None:
    try:
        q = float(e.get(f"all_{clave}"))
    except (TypeError, ValueError):
        return None
    return q if q > 1 else None


def _targets(e: dict | None) -> np.ndarray | None:
    """Probabilidades sin margen, en el orden de odds_calibration.MASKS; None si no alcanzan.
    Con un favorito enorme BWIN no abre goles 2.5: bastan 1X2 y ambos anotan (igual de preciso en
    787 partidos). Solo con 1X2 no: el total de goles queda suelto."""
    if not e:
        return None
    q = {k: _price(e, k) for k in ("home", "draw", "away", "over", "under", "btts_yes", "btts_no")}
    goles, ambos = bool(q["over"] and q["under"]), bool(q["btts_yes"] and q["btts_no"])
    if not (q["home"] and q["draw"] and q["away"] and (goles or ambos)):
        return None
    t = np.full(len(oc.MASKS), np.nan)
    try:
        t[:3] = ba._power_devig([1 / q["home"], 1 / q["draw"], 1 / q["away"]])
    except ValueError:
        return None
    if goles:
        t[3 + oc.GOAL_LINES.index(2.5)] = q["under"] / (q["over"] + q["under"])
    if ambos:
        t[oc.BTTS] = q["btts_no"] / (q["btts_yes"] + q["btts_no"])
    return t


def _best(m: np.ndarray) -> list[tuple[str, float]]:
    i = m.argmax(axis=1)
    return [(f"{j // ba.N}-{j % ba.N}", float(m[n, j])) for n, j in enumerate(i)]


def odds_matrices(t: np.ndarray, p: dict | None = None) -> np.ndarray:
    p = p or ba.params()
    v = np.exp(oc._fit_goals(t, p["rho"]))
    return oc._matrices(np.log(np.column_stack(ba.adjust_goals(v[:, 0], v[:, 1], p))), p["rho"])


def model_matrices(hx, ax) -> np.ndarray:
    hx, ax = (np.maximum(np.asarray(x, dtype=float), 0.05) for x in (hx, ax))
    s = MODEL_SHRINK
    total = s["g"] * MEAN_GOALS * (np.sqrt(hx * ax) / MEAN_GOALS) ** s["k"]
    dif = (hx / ax) ** (s["v"] / 2)
    return oc._matrices(np.log(np.column_stack([total * dif, total / dif])), s["rho"])


def top_scores(home_xg, away_xg, events: list[dict | None]) -> list[tuple[str, float, bool]]:
    """[(marcador, probabilidad, ¿sale de la cuota?)] de cada partido."""
    if not len(events):
        return []
    salida = [(*x, False) for x in _best(model_matrices(home_xg, away_xg))]
    objetivos = {i: t for i, t in enumerate(map(_targets, events)) if t is not None}
    if objetivos:
        for i, x in zip(objetivos, _best(odds_matrices(np.stack(list(objetivos.values()))))):
            salida[i] = (*x, True)
    return salida


def strength(prob: float) -> float:
    """Puntos por encima (+) o por debajo (-) de un partido corriente: el número que da el color."""
    return 100 * (prob - TYPICAL)


def label(score: str, prob: float, from_odds: bool) -> str:
    marca = " ▲" if prob >= STRONG else " ▼" if prob < WEAK else ""
    return f"{score} · {100 * prob:.1f}%{marca}" + ("" if from_odds else " (modelo)")


def last_photos(competition: str | None = None) -> list[dict]:
    """Última cuota guardada ANTES del inicio de cada partido (las de en vivo ya saben cómo va)."""
    try:
        o = pd.read_csv(odds_api.SNAPSHOT_PATH, low_memory=False)
    except (OSError, ValueError):
        return []
    o = o[(o["source"] == scores365.SOURCE) & (o["fetched_at"] < o["commence_time"])]
    if competition:
        o = o[o["competition"] == competition]
    return o.sort_values("fetched_at").drop_duplicates("event_id", keep="last").to_dict("records")


def measure() -> pd.DataFrame:
    """Un renglón por partido resuelto de la app: acierto del modelo original, del encogido y de la cuota."""
    p = pd.read_csv(ba.config.ROOT_DIR / "data" / "tracking" / "predictions_log.csv", low_memory=False)
    p = p[(p["status"] == "resolved") & p["source"].str.startswith("model_")]
    for c in ("home_xg", "away_xg", "actual_home_goals", "actual_away_goals"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["home_xg", "away_xg", "actual_home_goals", "actual_away_goals"])
    p = p.drop_duplicates(["home_team", "away_team", "utc_date"], keep="last")
    por_dia: dict = {}
    for e in last_photos():
        por_dia.setdefault((e["competition"], str(e["commence_time"])[:10]), []).append(e)
    ev = [odds_api.find_event(por_dia.get((r.competition, str(r.utc_date)[:10]), []), r.home_team, r.away_team, r.utc_date)
          for r in p.itertuples()]
    real = [f"{int(h)}-{int(a)}" for h, a in zip(p["actual_home_goals"], p["actual_away_goals"])]
    crudo = _best(oc._matrices(np.log(np.maximum(p[["home_xg", "away_xg"]].to_numpy(float), 0.05)), -0.10))
    modelo, nuevo = _best(model_matrices(p["home_xg"], p["away_xg"])), top_scores(p["home_xg"], p["away_xg"], ev)
    return pd.DataFrame({
        "competition": p["competition"].to_numpy(), "real": real, "top": [x[0] for x in nuevo], "prob": [x[1] for x in nuevo],
        "con_cuota": [x[2] for x in nuevo], "antes": [x[0] == r for x, r in zip(crudo, real)],
        "modelo": [x[0] == r for x, r in zip(modelo, real)], "ahora": [x[0] == r for x, r in zip(nuevo, real)],
        "siempre_1_1": [r == "1-1" for r in real]})


if __name__ == "__main__":
    d = measure()
    d["fuerza"] = np.select([d["prob"] >= STRONG, d["prob"] < WEAK], ["fuerte", "débil"], "normal")
    d["total"] = "todos"
    for por in ("total", "con_cuota", "competition", "fuerza"):
        x = d.groupby(por)[["antes", "modelo", "ahora", "siempre_1_1", "prob"]].mean() * 100
        print(x.round(1).assign(partidos=d.groupby(por).size()).to_string(), "\n")
