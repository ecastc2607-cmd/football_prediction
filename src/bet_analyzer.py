"""
Analizador de cuotas (dic-2026, pedido del usuario): una apuesta principal y
una o varias "contraofertas" sobre el MISMO partido, y qué tan probable es cada
escenario: gana la principal, gana la contraoferta, o se pierden todas.

Todo sale de una matriz de marcadores (probabilidad de cada 0-0, 1-0, 1-1...):
cada mercado es el conjunto de marcadores donde gana, así que combinar mercados
("ambos marcan: no" + "más de 2.5") es la intersección, sin multiplicar cuotas
(son del mismo partido: no son independientes).

De dónde sale la matriz: se buscan los goles esperados de cada equipo que mejor
explican las cuotas de BWIN (1X2, goles y ambos marcan, sin el margen). Probado
con 690 partidos terminados con cuota de marcador exacto (dic-2026), error
logarítmico del marcador exacto (menor es mejor):
    goles deducidos de las cuotas            3.031
    cuotas de marcador exacto sin margen     3.053 (potencia) / 3.074 (proporcional)
y en los 565 que también tenían el modelo propio: 3.021 contra 3.120 del modelo.

Ojo con el marcador exacto: en esos 690 partidos las cuotas sumaban 145% (45
puntos de margen) y apostar siempre al 1-1 devolvió -26%.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from . import scores365
from .special_markets import score_matrix

LINE_1X2, LINE_GOALS, LINE_BTTS, LINE_DC, LINE_SCORE = 1, 3, 12, 14, 126
N = score_matrix(1.0, 1.0).shape[0]  # goles 0..N-1 por equipo
H, A = np.indices((N, N))
# Margen supuesto de la casa al estimar la cuota de una combinación del mismo
# partido (BWIN/365 no la publica): solo es el valor inicial de la casilla.
COMBO_MARGIN = 0.12
MAX_SCORE_CHOICE = 5  # marcadores exactos que se ofrecen: hasta 5-5


# --- Partidos del día ------------------------------------------------------------

def matches_of_day(fecha_iso: str) -> list[dict]:
    """Partidos por jugar ese día (hora de Colombia) en las ligas y copas del
    proyecto: una sola consulta a 365scores."""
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
        if g.get("statusGroup") != scores365.STATUS_SCHEDULED or not (inicio and a <= inicio < b):
            continue
        if g.get("competitionId") not in ids:
            continue
        salida.append({"game_id": int(g["id"]), "competition": ids[g["competitionId"]], "utc_date": inicio,
                       "home": (g.get("homeCompetitor") or {}).get("name") or "Local",
                       "away": (g.get("awayCompetitor") or {}).get("name") or "Visitante"})
    return sorted(salida, key=lambda p: (p["utc_date"], p["home"]))


def lines(game_id: int) -> pd.DataFrame:
    """Cuotas actuales de BWIN del partido (vacío si todavía no hay)."""
    from .events365 import line_rows

    d = pd.DataFrame(line_rows(game_id, scores365.game_lines(game_id)))
    return d if d.empty else d[pd.to_numeric(d["odds"], errors="coerce") > 1].reset_index(drop=True)


# --- Probabilidad de cada marcador --------------------------------------------------

def _options(lineas: pd.DataFrame, tipo: int) -> pd.DataFrame:
    return lineas[lineas["line_type_id"] == tipo] if not lineas.empty else lineas


def _power_devig(inv: list[float]) -> np.ndarray:
    """Quita el margen elevando a una potencia (corrige más a las cuotas altas)."""
    p = np.asarray(inv, dtype=float)
    return p ** brentq(lambda k: (p ** k).sum() - 1, 0.3, 5)


def implied_matrix(lineas: pd.DataFrame) -> tuple[np.ndarray, float, float] | None:
    """(matriz de marcadores, goles esperados local, visitante) que mejor explica
    las cuotas 1X2 + goles + ambos marcan; None si falta el 1X2 o los goles."""
    if lineas.empty:
        return None
    x12 = _options(lineas, LINE_1X2).drop_duplicates("option").set_index("option")["odds"]
    if not {"1", "X", "2"} <= set(x12.index):
        return None
    p1, px, p2 = _power_devig([1 / x12["1"], 1 / x12["X"], 1 / x12["2"]])
    goles = []
    for linea, d in _options(lineas, LINE_GOALS).groupby("line"):
        q = d.drop_duplicates("option").set_index("option")["odds"]
        l = float(linea)
        if {"Over", "Under"} <= set(q.index) and l % 1 == 0.5:
            goles.append((l, q["Under"] / (q["Over"] + q["Under"])))  # = (1/over) / (1/over + 1/under)
    if not goles:
        return None
    b = _options(lineas, LINE_BTTS).drop_duplicates("option").set_index("option")["odds"]
    btts = b["No"] / (b["Yes"] + b["No"]) if {"Yes", "No"} <= set(b.index) else None

    def error(v):
        m = score_matrix(*np.exp(v))
        e = [np.tril(m, -1).sum() - p1, np.trace(m) - px, np.triu(m, 1).sum() - p2]
        e += [m[H + A > l].sum() - p for l, p in goles]
        if btts is not None:
            e.append(m[1:, 1:].sum() - btts)
        return float(np.square(e).sum())

    r = minimize(error, np.log([1.4, 1.1]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9})
    hx, ax = (float(v) for v in np.exp(r.x))
    return score_matrix(hx, ax), hx, ax


# --- Mercados: cada uno es el conjunto de marcadores donde gana --------------------

@dataclass(frozen=True)
class Market:
    label: str
    mask: np.ndarray
    bwin: tuple | None = None  # (tipo de línea de 365, opción, línea)


def markets(home: str, away: str) -> dict[str, Market]:
    """Todos los mercados por marcador del partido, en el orden del selector."""
    out: list[Market] = [
        Market(f"Gana {home}", H > A, (LINE_1X2, "1", None)),
        Market("Empate", H == A, (LINE_1X2, "X", None)),
        Market(f"Gana {away}", H < A, (LINE_1X2, "2", None)),
        Market(f"{home} o empate (1X)", H >= A, (LINE_DC, "1X", None)),
        Market(f"{away} o empate (X2)", H <= A, (LINE_DC, "X2", None)),
        Market("Cualquiera gana (12)", H != A, (LINE_DC, "12", None)),
        Market("Ambos marcan: sí", (H > 0) & (A > 0), (LINE_BTTS, "Yes", None)),
        Market("Ambos marcan: no", (H == 0) | (A == 0), (LINE_BTTS, "No", None)),
    ]
    for l in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5):
        out.append(Market(f"Más de {l:g} goles", H + A > l, (LINE_GOALS, "Over", l)))
        out.append(Market(f"Menos de {l:g} goles", H + A < l, (LINE_GOALS, "Under", l)))
    for equipo, goles, rival in ((home, H, A), (away, A, H)):
        for l in (0.5, 1.5, 2.5):
            out.append(Market(f"{equipo}: más de {l:g} goles", goles > l))
            out.append(Market(f"{equipo}: menos de {l:g} goles", goles < l))
        out.append(Market(f"{equipo} gana por 2 o más", goles - rival >= 2))
        out.append(Market(f"{equipo} no pierde por 2 o más", goles - rival >= -1))
    for total in range(2 * MAX_SCORE_CHOICE + 1):
        for i in range(MAX_SCORE_CHOICE, -1, -1):
            j = total - i
            if 0 <= j <= MAX_SCORE_CHOICE:
                out.append(Market(score_label(i, j), (H == i) & (A == j), (LINE_SCORE, "Yes", f"{i}-{j}")))
    return {m.label: m for m in out}


def score_label(i: int, j: int) -> str:
    return f"Exacto {i}-{j}"  # corto: en la casilla se tiene que leer el marcador


def combined_mask(cat: dict[str, Market], etiquetas: list[str]) -> np.ndarray:
    """Marcadores donde se cumplen TODOS los mercados elegidos."""
    m = np.ones((N, N), dtype=bool)
    for e in etiquetas:
        m &= cat[e].mask
    return m


def bwin_price(market: Market, lineas: pd.DataFrame) -> float | None:
    if market.bwin is None or lineas.empty:
        return None
    tipo, opcion, linea = market.bwin
    d = _options(lineas, tipo)
    d = d[d["option"] == opcion]
    if isinstance(linea, float):
        d = d[pd.to_numeric(d["line"], errors="coerce") == linea]
    elif linea is not None:
        d = d[d["line"].astype(str) == linea]
    return float(d["odds"].iloc[0]) if not d.empty else None


def suggested_odds(cat: dict[str, Market], etiquetas: list[str], matriz: np.ndarray,
                   lineas: pd.DataFrame) -> tuple[float, str]:
    """(cuota inicial, 'BWIN' | 'estimada') para lo elegido."""
    if len(etiquetas) == 1:
        q = bwin_price(cat[etiquetas[0]], lineas)
        if q:
            return q, "BWIN"
    p = float(matriz[combined_mask(cat, etiquetas)].sum())
    return (max(round((1 - COMBO_MARGIN) / p, 2), 1.01) if p > 0 else 1.01), "estimada"


# --- Escenarios ----------------------------------------------------------------------

@dataclass
class Bet:
    name: str
    mask: np.ndarray
    odds: float
    stake: float


def scenarios(matriz: np.ndarray, bets: list[Bet]) -> pd.DataFrame:
    """Un renglón por marcador: probabilidad, qué apuestas ganan y el neto en plata."""
    total = sum(b.stake for b in bets)
    pago = sum((b.mask * b.stake * b.odds for b in bets), np.zeros((N, N)))
    cuantas = sum((b.mask.astype(int) for b in bets), np.zeros((N, N), dtype=int))
    df = pd.DataFrame({"local": H.ravel(), "visita": A.ravel(), "prob": matriz.ravel(),
                       "neto": (pago - total).ravel(), "ganadas": cuantas.ravel()})
    df["ganan"] = [" + ".join(b.name for b in bets if b.mask[i, j]) or "Ninguna"
                   for i, j in zip(df["local"], df["visita"])]
    df["marcador"] = df["local"].astype(str) + "-" + df["visita"].astype(str)
    return df.sort_values("prob", ascending=False).reset_index(drop=True)


def summary(esc: pd.DataFrame) -> dict[str, float]:
    """Probabilidades (0-1) y resultado promedio en plata."""
    return {"pierde_todo": float(esc.loc[esc.ganadas == 0, "prob"].sum()),
            "gana_plata": float(esc.loc[esc.neto > 0, "prob"].sum()),
            "gana_alguna_pero_pierde": float(esc.loc[(esc.ganadas > 0) & (esc.neto < 0), "prob"].sum()),
            "promedio": float((esc.prob * esc.neto).sum())}


def by_outcome(esc: pd.DataFrame) -> pd.DataFrame:
    """Los escenarios agrupados por qué apuestas ganan."""
    t = esc.groupby("ganan", sort=False).agg(prob=("prob", "sum"), neto=("neto", "first")).reset_index()
    return t.sort_values("neto", ascending=False).reset_index(drop=True)


def cover_options(matriz: np.ndarray, bets: list[Bet], cat: dict[str, Market], lineas: pd.DataFrame,
                  top: int = 8) -> pd.DataFrame:
    """Para cada marcador donde hoy se pierde todo y BWIN tiene cuota: cuánto
    habría que apostarle para quedar en cero si sale, qué tanto baja la
    probabilidad de perderlo todo y cuánto cuesta en promedio."""
    esc = scenarios(matriz, bets)
    pierde, total = summary(esc)["pierde_todo"], sum(b.stake for b in bets)
    filas = []
    for r in esc[esc.ganadas == 0].itertuples(index=False):
        m = cat.get(score_label(r.local, r.visita))
        q = bwin_price(m, lineas) if m else None
        if not q:
            continue
        monto = total / (q - 1)
        filas.append({"marcador": r.marcador, "prob": r.prob, "cuota": q, "cuota_justa": 1 / r.prob,
                      "monto": monto, "pierde_todo": pierde - r.prob, "costo": monto * (r.prob * q - 1)})
        if len(filas) >= top:
            break
    return pd.DataFrame(filas)
