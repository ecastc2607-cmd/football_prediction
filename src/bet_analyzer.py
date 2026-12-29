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

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from . import config, scores365
from .special_markets import RHO, score_matrix

LINE_1X2, LINE_GOALS, LINE_BTTS, LINE_DC, LINE_SCORE = 1, 3, 12, 14, 126
LINE_DNB = 15  # empate no válido (Draw No Bet)
LINE_AH, LINE_HOME_CS, LINE_AWAY_CS = 11, 144, 145  # hándicap (línea del local) y valla invicta
N = score_matrix(1.0, 1.0).shape[0]  # goles 0..N-1 por equipo
H, A = np.indices((N, N))
# Margen supuesto de la casa al estimar la cuota de una combinación del mismo
# partido (BWIN/365 no la publica): solo es el valor inicial de la casilla.
COMBO_MARGIN = 0.12
MAX_SCORE_CHOICE = 5  # marcadores exactos que se ofrecen: hasta 5-5

# Parámetros que recalcula cada lunes src/odds_calibration.py (ahí está qué es
# cada uno). Estos son los valores base: se usan si el archivo falta o está mal.
PARAMS_PATH = config.ROOT_DIR / "data" / "tracking" / "odds_calibration.json"
DEFAULTS = {"rho": RHO, "goles": 1.0, "ventaja": 1.0, "red_tol": 0.03}


def calibration() -> dict:
    """Última calibración semanal completa ({} si no hay)."""
    try:
        r = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
        return r if isinstance(r, dict) else {}
    except (OSError, ValueError):
        return {}


def params() -> dict[str, float]:
    guardados = calibration().get("params") or {}
    return {k: float(guardados.get(k, v)) for k, v in DEFAULTS.items()}


def adjust_goals(hx, ax, p: dict):
    """Goles que dan las cuotas, corregidos por la calibración (número o arreglo)."""
    medio, razon = p["goles"] * np.sqrt(hx * ax), (hx / ax) ** (p["ventaja"] / 2)
    return medio * razon, medio / razon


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


def lines_many(game_ids: list[int]) -> dict[int, pd.DataFrame]:
    """Cuotas de varios partidos a la vez; un partido que falle queda vacío."""
    def una(g):
        try:
            return lines(g)
        except Exception:
            return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=5) as ex:
        return dict(zip(game_ids, ex.map(una, game_ids)))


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


def odds_targets(lineas: pd.DataFrame) -> tuple | None:
    """Lo que dicen las cuotas sin margen: ((p1, px, p2), [(línea, p de más)],
    p de ambos marcan | None); None si falta el 1X2 o los goles."""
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
    return (p1, px, p2), goles, btts


def implied_matrix(lineas: pd.DataFrame, p: dict | None = None) -> tuple[np.ndarray, float, float] | None:
    """(matriz de marcadores, goles esperados local, visitante) que mejor explica
    las cuotas 1X2 + goles + ambos marcan, con los parámetros de la calibración
    semanal; None si falta el 1X2 o los goles."""
    objetivos = odds_targets(lineas)
    if objetivos is None:
        return None
    (p1, px, p2), goles, btts = objetivos
    cal = p or params()

    def error(v):
        m = score_matrix(*np.exp(v), cal["rho"])
        e = [np.tril(m, -1).sum() - p1, np.trace(m) - px, np.triu(m, 1).sum() - p2]
        e += [m[H + A > l].sum() - q for l, q in goles]
        if btts is not None:
            e.append(m[1:, 1:].sum() - btts)
        return float(np.square(e).sum())

    r = minimize(error, np.log([1.4, 1.1]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9})
    hx, ax = (float(v) for v in adjust_goals(*np.exp(r.x), cal))
    return score_matrix(hx, ax, cal["rho"]), hx, ax


# --- Mercados: cada uno es el conjunto de marcadores donde gana --------------------

@dataclass(frozen=True)
class Market:
    label: str
    mask: np.ndarray
    bwin: tuple | None = None  # (tipo de línea de 365, opción, línea)
    push: np.ndarray | None = None  # marcadores donde devuelven lo apostado (empate no válido)

    @property
    def grid(self) -> np.ndarray:
        """0 pierde, 1 gana, VOID devuelven lo apostado."""
        return result_grid(self.mask, self.push)


VOID = 2


def result_grid(mask: np.ndarray, push: np.ndarray | None = None) -> np.ndarray:
    g = np.asarray(mask).astype(np.int8)
    if push is not None:
        g[push] = VOID
    return g


def payout(grid: np.ndarray, odds: float) -> np.ndarray:
    """Lo que paga cada $1 en cada marcador: la cuota, $1 si la devuelven, o 0."""
    return np.where(grid == VOID, 1.0, np.where(grid == 1, odds, 0.0))


def markets(home: str, away: str) -> dict[str, Market]:
    """Todos los mercados por marcador del partido, en el orden del selector."""
    out: list[Market] = [
        Market(f"Gana {home}", H > A, (LINE_1X2, "1", None)),
        Market("Empate", H == A, (LINE_1X2, "X", None)),
        Market(f"Gana {away}", H < A, (LINE_1X2, "2", None)),
        Market(f"{home} o empate (1X)", H >= A, (LINE_DC, "1X", None)),
        Market(f"{away} o empate (X2)", H <= A, (LINE_DC, "X2", None)),
        Market("Cualquiera gana (12)", H != A, (LINE_DC, "12", None)),
        Market(dnb_label(home), H > A, (LINE_DNB, "Home", None), H == A),
        Market(dnb_label(away), H < A, (LINE_DNB, "Away", None), H == A),
        Market("Ambos marcan: sí", (H > 0) & (A > 0), (LINE_BTTS, "Yes", None)),
        Market("Ambos marcan: no", (H == 0) | (A == 0), (LINE_BTTS, "No", None)),
    ]
    for l in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5):
        out.append(Market(f"Más de {l:g} goles", H + A > l, (LINE_GOALS, "Over", l)))
        out.append(Market(f"Menos de {l:g} goles", H + A < l, (LINE_GOALS, "Under", l)))
    # "Menos de 0.5 goles" de un equipo = valla invicta del otro en BWIN. En el
    # hándicap, la línea de 365 siempre es la del LOCAL (comprobado contra los
    # resultados de 858 partidos).
    for equipo, goles, rival, valla, lado, signo in ((home, H, A, LINE_AWAY_CS, "Home", 1),
                                                     (away, A, H, LINE_HOME_CS, "Away", -1)):
        for l in (0.5, 1.5, 2.5):
            out.append(Market(f"{equipo}: más de {l:g} goles", goles > l, (valla, "No", None) if l == 0.5 else None))
            out.append(Market(f"{equipo}: menos de {l:g} goles", goles < l, (valla, "Yes", None) if l == 0.5 else None))
        out.append(Market(f"{equipo} gana por 2 o más", goles - rival >= 2, (LINE_AH, lado, -1.5 * signo)))
        out.append(Market(f"{equipo} no pierde por 2 o más", goles - rival >= -1, (LINE_AH, lado, 1.5 * signo)))
    for total in range(2 * MAX_SCORE_CHOICE + 1):
        for i in range(MAX_SCORE_CHOICE, -1, -1):
            j = total - i
            if 0 <= j <= MAX_SCORE_CHOICE:
                out.append(Market(score_label(i, j), (H == i) & (A == j), (LINE_SCORE, "Yes", f"{i}-{j}")))
    return {m.label: m for m in out}


def score_label(i: int, j: int) -> str:
    return f"Exacto {i}-{j}"  # corto: en la casilla se tiene que leer el marcador


def dnb_label(equipo: str) -> str:
    return f"Empate no válido: {equipo}"


def combined_push(cat: dict[str, Market], etiquetas: list[str]) -> np.ndarray | None:
    """Marcadores donde devuelven lo apostado: ninguna pierde y al menos una se anula.
    En una combinada real la casa puede seguir con las demás a menor cuota: contar
    solo la devolución es lo prudente."""
    if all(cat[e].push is None for e in etiquetas):
        return None
    vivas = np.ones((N, N), dtype=bool)
    for e in etiquetas:
        vivas &= cat[e].grid > 0
    return vivas & ~combined_mask(cat, etiquetas)


def combined_mask(cat: dict[str, Market], etiquetas: list[str]) -> np.ndarray:
    """Marcadores donde se cumplen TODOS los mercados elegidos."""
    m = np.ones((N, N), dtype=bool)
    for e in etiquetas:
        m &= cat[e].mask
    return m


def _price_table(lineas: pd.DataFrame) -> dict[tuple, float]:
    """{(tipo de línea, opción, línea): cuota}; la línea es número, '1-1' o None."""
    tabla: dict[tuple, float] = {}
    if lineas.empty:
        return tabla
    for tipo, opcion, linea, cuota in zip(lineas["line_type_id"], lineas["option"], lineas["line"], lineas["odds"]):
        if linea is None or linea != linea:
            linea = None
        elif "-" not in str(linea)[1:]:  # '-1.5' es un hándicap; '1-1', un marcador
            linea = float(linea)
        tabla.setdefault((int(tipo), opcion, linea), float(cuota))
    return tabla


def bwin_price(market: Market, lineas: pd.DataFrame) -> float | None:
    return _price_table(lineas).get(market.bwin) if market.bwin else None


def suggested_odds(cat: dict[str, Market], etiquetas: list[str], matriz: np.ndarray,
                   lineas: pd.DataFrame) -> tuple[float, str]:
    """(cuota inicial, 'BWIN' | 'estimada') para lo elegido."""
    if len(etiquetas) == 1:
        q = bwin_price(cat[etiquetas[0]], lineas)
        if q:
            return q, "BWIN"
    p, push = float(matriz[combined_mask(cat, etiquetas)].sum()), combined_push(cat, etiquetas)
    en_juego = 1 - (float(matriz[push].sum()) if push is not None else 0.0)
    return (max(round((1 - COMBO_MARGIN) * en_juego / p, 2), 1.01) if p > 0 else 1.01), "estimada"


# --- Escenarios ----------------------------------------------------------------------

@dataclass
class Bet:
    name: str
    mask: np.ndarray
    odds: float
    stake: float
    push: np.ndarray | None = None  # marcadores donde devuelven lo apostado

    @property
    def grid(self) -> np.ndarray:
        return result_grid(self.mask, self.push)


def scenarios(matriz: np.ndarray, bets: list[Bet]) -> pd.DataFrame:
    """Un renglón por marcador: probabilidad, qué apuestas ganan y el neto en plata."""
    total = sum(b.stake for b in bets)
    rejas = [b.grid for b in bets]
    pago = sum((b.stake * payout(g, b.odds) for b, g in zip(bets, rejas)), np.zeros((N, N)))
    cuantas = sum(((g == 1).astype(int) for g in rejas), np.zeros((N, N), dtype=int))
    nulas = sum(((g == VOID).astype(int) for g in rejas), np.zeros((N, N), dtype=int))
    df = pd.DataFrame({"local": H.ravel(), "visita": A.ravel(), "prob": matriz.ravel(),
                       "neto": (pago - total).ravel(), "ganadas": cuantas.ravel(), "devueltas": nulas.ravel()})
    df["ganan"] = [" + ".join(b.name + (" (devuelta)" if g[i, j] == VOID else "")
                              for b, g in zip(bets, rejas) if g[i, j]) or "Ninguna"
                   for i, j in zip(df["local"], df["visita"])]
    df["marcador"] = df["local"].astype(str) + "-" + df["visita"].astype(str)
    return df.sort_values("prob", ascending=False).reset_index(drop=True)


def loses_all(esc: pd.DataFrame) -> pd.Series:
    """Marcadores donde no gana ni se devuelve ninguna apuesta."""
    return (esc.ganadas == 0) & (esc.devueltas == 0)


def summary(esc: pd.DataFrame) -> dict[str, float]:
    """Probabilidades (0-1) y resultado promedio en plata."""
    return {"pierde_todo": float(esc.loc[loses_all(esc), "prob"].sum()),
            "devuelven": float(esc.loc[(esc.ganadas == 0) & (esc.devueltas > 0), "prob"].sum()),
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
    filas, precios = [], _price_table(lineas)
    for r in esc[loses_all(esc)].itertuples(index=False):
        m = cat.get(score_label(r.local, r.visita))
        q = precios.get(m.bwin) if m else None
        if not q:
            continue
        monto = total / (q - 1)
        filas.append({"marcador": r.marcador, "prob": r.prob, "cuota": q, "cuota_justa": 1 / r.prob,
                      "monto": monto, "pierde_todo": pierde - r.prob, "costo": monto * (r.prob * q - 1)})
        if len(filas) >= top:
            break
    return pd.DataFrame(filas)


# --- Prueba de contraoferta -------------------------------------------------------------
# Pedido del usuario (29-dic-2026): más de 1.5 goles + el 1-0 del favorito. Medida en 2.000 partidos
# de 2026 con más de 1.5 entre 1.15 y 1.30 y las cuotas reales de Rushbet y BWIN (la mejor de las
# dos, 3 horas antes): acierta 87.2%, deja +6.7% y necesita 93.8%: retorno -7.0% ±0.8. Cubrir además
# el 0-0 o el otro 1-0 pierde más (-8.1%), y los tres, -9.0% fijo. Por eso la app no la recomienda:
# solo deja probar cuotas y muestra lo que tendría que acertar.

@dataclass
class CoverTest:
    stakes: list[float]
    win_prob: float      # probabilidad de terminar ganando plata
    need_prob: float     # la que haría falta para quedar en cero a la larga (1 = ni acertando)
    net: float           # ganancia si acierta (la menor)
    average: float       # resultado promedio
    uncovered: pd.DataFrame  # marcadores donde se pierde plata, del más probable al menos


def favorite_score(matriz: np.ndarray) -> str:
    """El 1-0 del favorito según las cuotas; del local si están parejos."""
    return score_label(1, 0) if np.tril(matriz, -1).sum() >= np.triu(matriz, 1).sum() else score_label(0, 1)


def cover_test(matriz: np.ndarray, cat: dict[str, Market], etiquetas: list[str], cuotas: list[float],
               total: float) -> CoverTest:
    """Reparte `total` entre las apuestas para ganar lo mismo con cualquiera y dice qué queda por fuera."""
    montos = _split(total, cuotas, 0.0)
    esc = scenarios(matriz, [Bet(e, cat[e].mask, q, s, cat[e].push) for e, q, s in zip(etiquetas, cuotas, montos)])
    gana, pierde = esc[esc.neto > 0], esc[esc.neto < 0]
    p = float(gana.prob.sum())
    if gana.empty:
        falta = 1.0
    elif pierde.empty:
        falta = 0.0
    else:
        g = float((gana.prob * gana.neto).sum()) / p
        c = -float((pierde.prob * pierde.neto).sum() / pierde.prob.sum())
        falta = c / (g + c)
    return CoverTest(montos, p, falta, float(gana.neto.min()) if len(gana) else float(esc.neto.max()),
                     float((esc.prob * esc.neto).sum()), pierde)


# --- Jugada recomendada ---------------------------------------------------------------
# Pedido del usuario (dic-2026): la oferta y contraoferta con menos riesgo. Se
# reparte la plata para que gane lo mismo salga la que salga y, entre los grupos de
# apuestas a menos de RED_TOL del más probable, se elige el que deja MENOS
# marcadores en rojo (y a igual número, los menos probables). Sin una ganancia mínima la respuesta sería siempre cubrirlo
# todo a cuotas que pierden plata aunque se acierte; por eso es un dato de entrada.
# Solo entran mercados con cuota de BWIN: nada de cuotas estimadas.
# El margen RED_TOL y las cifras de la simulación los actualiza cada lunes
# odds_calibration. Punto de partida (dic-2026), 690 partidos, 1 contraoferta:
#   ganancia mínima   promete   acertó   rojos de 49   retorno
#        10%           85.0%     84.5%       6.0         -5.5%
#        30%           71.3%     72.0%       9.1         -4.4%
#        50%           60.9%     60.0%      10.2         -8.1%
#       100%           45.0%     45.1%      18.3         -8.4%
# La probabilidad está bien calibrada, pero no hay ventaja contra la casa. RED_TOL
# sale de ahí: a 30%, ceder hasta 3 puntos baja los rojos de 17.5 a 9.1 y cuesta
# 1 punto de probabilidad en promedio (72.3% -> 71.3%).

VISIBLE = 6           # el mapa de la app muestra 0-6 goles por equipo
MIN_ADD = 0.005       # una contraoferta que suma menos de medio punto solo le deja margen a la casa
BEAM = 1500


@dataclass
class Play:
    labels: list[str]
    odds: list[float]
    stakes: list[float]
    win_prob: float     # probabilidad de terminar ganando plata
    net: float          # ganancia si acierta una (la menor)
    red_scores: int     # marcadores en rojo del mapa (de 49)
    average: float      # resultado promedio

    @property
    def total(self) -> float:
        return sum(self.stakes)


def _split(total: float, odds: list[float], min_net: float) -> list[float]:
    """Reparte `total` para cobrar lo más parecido posible salga la que salga.
    En múltiplos de $100; si así alguna queda por debajo de `min_net` de
    ganancia (pasa con montos chicos a cuota alta), de $50 o de $10."""
    q = np.array(odds)
    for paso in (100, 50, 10):
        fichas = int(total // paso)
        base = np.maximum(np.floor(total / q / (1 / q).sum() / paso), 1)
        while base.sum() > fichas and base.max() > 1:
            base[np.argmax(base)] -= 1
        while base.sum() < fichas:  # cada ficha que sobra, a la que menos paga
            base[np.argmin(base * q)] += 1
        if (base * q * paso).min() - total >= 0.98 * min_net:
            break
    montos = base * paso
    montos[np.argmax(montos)] += total - montos.sum()  # lo que no es múltiplo del paso
    return [float(m) for m in montos]


def _candidates(matriz: np.ndarray, cat: dict[str, Market], lineas: pd.DataFrame) -> list[tuple[str, float, np.ndarray]]:
    """(mercado, cuota de BWIN, marcadores) sin repetir el mismo conjunto de marcadores."""
    mejores: dict[bytes, tuple[str, float, np.ndarray]] = {}
    precios = _price_table(lineas)
    for m in cat.values():
        # Sin el empate no válido: el reparto supone que cada apuesta gana o pierde.
        q = precios.get(m.bwin) if m.bwin and m.push is None else None
        if q and matriz[m.mask].sum() > 0:
            clave = m.mask.tobytes()
            if clave not in mejores or q > mejores[clave][1]:
                mejores[clave] = (m.label, q, m.mask)
    return list(mejores.values())


def recommend(matriz: np.ndarray, cat: dict[str, Market], lineas: pd.DataFrame, total: float,
              min_gain: float, n_bets: int = 2, red_tol: float | None = None) -> Play | None:
    """La jugada de hasta `n_bets` apuestas con menos probabilidad en rojo que
    deja al menos `min_gain` (0.3 = 30% de lo apostado) si acierta; None si con
    las cuotas actuales no existe."""
    cand = _candidates(matriz, cat, lineas)
    if not cand:
        return None
    if red_tol is None:
        red_tol = params()["red_tol"]
    M = np.array([c[2].ravel() for c in cand])
    inv = np.array([1 / c[1] for c in cand])
    prob = matriz.ravel()
    cabe = 1 / (1 + min_gain) + 1e-9  # repartiendo parejo: ganancia = 1 / suma(1/cuota) - 1
    visibles = ((H <= VISIBLE) & (A <= VISIBLE)).ravel()

    grupos = np.flatnonzero(inv <= cabe)[:, None]  # un renglón por grupo: índices de sus apuestas
    mejor = []  # (probabilidad, marcadores en rojo, 1/cuota sumado, índices)
    for tam in range(1, n_bets + 1):
        if not len(grupos):
            break
        cub = M[grupos].any(axis=1)
        gasto, p = inv[grupos].sum(axis=1), cub @ prob
        cerca = np.flatnonzero(p >= p.max() - red_tol)
        if tam > 1:  # fuera los grupos con alguna apuesta que casi no aporta
            de_cada = M[grupos[cerca]]
            solo_ella = de_cada & (de_cada.sum(axis=1, keepdims=True) == 1)
            cerca = cerca[((solo_ella @ prob) >= MIN_ADD).all(axis=1)]
        rojos = (~cub[cerca] & visibles).sum(axis=1)
        mejor += [(float(p[k]), int(r), float(gasto[k]), tuple(grupos[k])) for k, r in zip(cerca, rojos)]
        if tam == n_bets:
            break
        if len(grupos) > BEAM:  # se amplían los que más cubren, y los que más cubren por lo que gastan
            partes = [np.argpartition(-(p - w * gasto), BEAM // 4)[:BEAM // 4] for w in (0.0, 0.5, 0.8, 1.0)]
            k = np.unique(np.concatenate(partes))
            grupos, cub, gasto = grupos[k], cub[k], gasto[k]
        nuevo = (~cub * prob) @ M.T  # lo que agrega cada apuesta a cada grupo
        g, j = np.nonzero((gasto[:, None] + inv[None, :] <= cabe) & (nuevo > 1e-12))
        grupos = np.unique(np.sort(np.column_stack([grupos[g], j]), axis=1), axis=0) if len(g) else grupos[:0]
    if not mejor:
        return None
    tope = max(m[0] for m in mejor)
    # Entre las casi igual de probables: menos marcadores en rojo, luego los rojos
    # menos probables, luego más ganancia.
    _, _, _, ids = min((m for m in mejor if m[0] >= tope - red_tol),
                       key=lambda m: (m[1], -round(m[0], 3), round(m[2], 4), len(m[3])))
    ids = sorted(ids, key=lambda i: -float(M[i] @ prob))  # la principal: la más probable
    odds = [cand[i][1] for i in ids]
    montos = _split(total, odds, min_gain * total)
    esc = scenarios(matriz, [Bet(cand[i][0], cand[i][2], q, s) for i, q, s in zip(ids, odds, montos)])
    r, gana = summary(esc), esc[esc.neto > 0]
    if gana.empty:
        return None
    rojos = esc[(esc.neto <= 0) & (esc["local"] <= VISIBLE) & (esc["visita"] <= VISIBLE)]
    return Play([cand[i][0] for i in ids], odds, montos, r["gana_plata"], float(gana.neto.min()), len(rojos),
                r["promedio"])
