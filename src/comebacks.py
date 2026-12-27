"""
Alerta En vivo: un favorito va perdiendo, ¿con qué probabilidad remonta?
(pedido del usuario, dic-2026: quería ver en números si vale la pena doblar la
apuesta cuando PSG, Barcelona, etc. empiezan perdiendo).

Dos probabilidades, para comparar:
- Histórica: curva según qué tan favorito era antes del partido, el minuto y
  por cuántos goles pierde. Ajustada con 907 favoritos (50% o más) que iban
  perdiendo: descansos de 2021-25 (football-data.co.uk) y goles por minuto de
  2025-26 (events_365), 5 grandes ligas. Probada en 124 partidos que NO usó
  (oct-dic 2026): al 30' daba 34% y ganó el 35%; al 45', 26% y 32%; al 60', 16% y
  24%. Hacia el final se queda algo corta (75': 7% contra 17%, 64 partidos).
- BWIN: la cuota en vivo sin margen. Es mejor que la del modelo de la app, que
  a estos favoritos les da de menos (15% contra 24% de la casa): por eso la alerta
  no usa el modelo.

No hay evidencia de ventaja: apostarle al favorito la primera vez que pierde dio
+11% ±21 a ganar y -5% ±8 a no perder (128 partidos). Es información.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_FAVORITE = 0.50  # prob. previa sin margen desde la que se considera favorito
MAX_MINUTE = 85
# Logística: 1, logit(prob previa), minuto/90, (minuto/90)^2, goles de más, goles de más × minuto/90
WIN = (-0.565, 1.063, -0.895, -2.061, -0.136, -1.372)
NOT_LOSE = (0.412, 1.187, -0.598, -1.292, -0.477, -1.087)

# Nombre en 365scores -> football-data.co.uk (equipos que suelen ser favoritos)
TEAMS = {
    "PSG": "Paris SG", "FC Barcelona": "Barcelona", "Barcelona": "Barcelona", "Real Madrid": "Real Madrid",
    "Atlético Madrid": "Ath Madrid", "Atlético de Madrid": "Ath Madrid", "Atletico Madrid": "Ath Madrid",
    "Bayern Munich": "Bayern Munich", "Bayern München": "Bayern Munich", "FC Bayern München": "Bayern Munich",
    "Borussia Dortmund": "Dortmund", "Bayer Leverkusen": "Leverkusen", "RB Leipzig": "RB Leipzig",
    "Manchester City": "Man City", "Manchester United": "Man United", "Liverpool": "Liverpool",
    "Arsenal": "Arsenal", "Chelsea": "Chelsea", "Tottenham": "Tottenham",
    "Inter": "Inter", "Inter Milan": "Inter", "AC Milan": "Milan", "Milan": "Milan", "Juventus": "Juventus",
    "Napoli": "Napoli", "SSC Napoli": "Napoli", "Atalanta": "Atalanta", "AS Roma": "Roma", "Roma": "Roma",
    "Monaco": "Monaco", "AS Monaco": "Monaco",
}


def probability(p_previa: float, minuto: float, goles_abajo: int) -> tuple[float, float]:
    """(gana, no pierde) según el historial, para un favorito que va perdiendo."""
    p = min(max(float(p_previa), 0.02), 0.98)
    u, k = min(max(float(minuto), 0), 90) / 90, min(int(goles_abajo), 3) - 1
    x = np.array([1, np.log(p / (1 - p)), u, u * u, k, k * u])
    gana, no_pierde = (float(1 / (1 + np.exp(-x @ np.array(b)))) for b in (WIN, NOT_LOSE))
    return gana, max(gana, no_pierde)


def _num(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def _sin_margen(row: dict, prefijo: str) -> tuple[float, float, float] | None:
    c = [_num(row.get(f"{prefijo}_{k}")) for k in ("home", "draw", "away")]
    if any(v is None or v <= 1 for v in c):
        return None
    inv = np.array([1 / v for v in c])
    return tuple(inv / inv.sum())


def alerts(live: list[dict], previas: dict) -> list[dict]:
    """Un renglón por favorito que va perdiendo. `live`: filas de
    scores365.live_rows; `previas`: {event_id: última fila de cuotas guardada antes
    del inicio}. Sin foto previa se usa la cuota de apertura."""
    salida = []
    for ev in live or []:
        gl, gv, minuto = (_num(ev.get(k)) for k in ("home_score", "away_score", "game_minute"))
        if None in (gl, gv, minuto) or gl == gv or not 0 <= minuto <= MAX_MINUTE:
            continue
        antes = _sin_margen(previas.get(ev.get("event_id")) or {}, "co") or _sin_margen(ev, "open")
        if antes is None:
            continue
        lado = 0 if gl < gv else 2  # el que va perdiendo
        if antes[lado] < MIN_FAVORITE:
            continue
        ahora = _sin_margen(ev, "co")
        gana, no_pierde = probability(antes[lado], minuto, int(abs(gl - gv)))
        salida.append({
            "equipo": ev.get("home_team") if lado == 0 else ev.get("away_team"),
            "rival": ev.get("away_team") if lado == 0 else ev.get("home_team"),
            "marcador": f"{int(gl)}-{int(gv)}", "partido": f"{ev.get('home_team')} vs {ev.get('away_team')}",
            "minuto": int(minuto), "goles_abajo": int(abs(gl - gv)), "p_previa": antes[lado],
            "gana": gana, "no_pierde": no_pierde,
            "gana_casa": ahora[lado] if ahora else None, "no_pierde_casa": ahora[lado] + ahora[1] if ahora else None,
            "cuota_gana": _num(ev.get("co_home" if lado == 0 else "co_away")),
            "cuota_no_pierde": _num(ev.get("co_dc_1x" if lado == 0 else "co_dc_x2")),
        })
    return sorted(salida, key=lambda a: -a["gana"])


def table(a: dict) -> pd.DataFrame:
    pct = lambda v: "-" if v is None else f"{v:.0%}"  # noqa: E731
    filas = []
    for nombre, clave in ((f"Gana {a['equipo']}", "gana"), ("No pierde (gana o empata)", "no_pierde")):
        cuota, minima = a[f"cuota_{clave}"], 1 / a[clave]
        if not cuota:
            lectura = "Sin cuota ahora"
        else:
            lectura = "Paga más que el historial" if cuota >= minima else "Paga menos de lo justo"
        filas.append({"Opción": nombre, "Historial": pct(a[clave]), "BWIN": pct(a[f"{clave}_casa"]),
                      "Cuota ahora": f"{cuota:.2f}" if cuota else "-", "Cuota mínima": f"{minima:.2f}",
                      "Lectura": lectura})
    return pd.DataFrame(filas)


def team_records(df: pd.DataFrame) -> pd.DataFrame:
    """Por equipo de TEAMS: partidos de liga en que era favorito (50% o más antes del
    inicio) y perdía al descanso, cuántos ganó y empató, y lo esperado según la curva.
    `df`: odds_patterns.load()."""
    d = df.dropna(subset=["HTHG", "HTAG"])
    inv = 1 / d[["AvgH", "AvgD", "AvgA"]].astype(float)
    inv = inv.div(inv.sum(axis=1), axis=0)
    partes = []
    for eq, p, a_favor, contra, hf, hc in (("HomeTeam", "AvgH", "FTHG", "FTAG", "HTHG", "HTAG"),
                                           ("AwayTeam", "AvgA", "FTAG", "FTHG", "HTAG", "HTHG")):
        partes.append(pd.DataFrame({"equipo": d[eq], "p": inv[p], "gf": d[a_favor], "gc": d[contra],
                                    "abajo": pd.to_numeric(d[hc]) - pd.to_numeric(d[hf])}))
    x = pd.concat(partes)
    x = x[(x["abajo"] > 0) & (x["p"] >= MIN_FAVORITE) & x["equipo"].isin(set(TEAMS.values()))]
    x = x.assign(gano=x["gf"] > x["gc"], empato=x["gf"] == x["gc"],
                 esperado=[probability(p, 45, k)[0] for p, k in zip(x["p"], x["abajo"])])
    return x.groupby("equipo").agg(n=("gano", "size"), gano=("gano", "sum"), empato=("empato", "sum"),
                                   esperado=("esperado", "mean"))


def record_text(equipo: str, historial: pd.DataFrame) -> str:
    clave = TEAMS.get(str(equipo))
    if clave is None or historial.empty or clave not in historial.index:
        return ""
    r = historial.loc[clave]
    n = int(r["n"])
    return (f"{equipo} como favorito, perdiendo al descanso en liga desde 2021: ganó {int(r['gano'])} de {n} "
            f"({r['gano'] / n:.0%}) y empató {int(r['empato'])}; lo normal para favoritos iguales es ganar "
            f"{r['esperado']:.0%}." + (" Son pocos partidos." if n < 30 else ""))
