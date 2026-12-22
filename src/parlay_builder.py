"""
Combinadas (parlays) sugeridas a partir de las predicciones de una jornada o de
un día — v2, rediseñada con la calibración real del proyecto (ver
calibration.py y parlay_backtest.py).

Qué cambió respecto de la v1 y por qué (medido sobre el histórico resuelto):
  - v1 exigía cuota combinada de 6x a 30x: eso fuerza probabilidades de 5-17%,
    y aun así etiquetaba "Riesgo bajo" a combinadas que fallaban 3 de cada 4.
    Ahora los niveles se definen por probabilidad ABSOLUTA (TIERS), no por
    terciles relativos.
  - v1 usaba la probabilidad del modelo tal cual. Ahora cada pick usa la
    probabilidad CALIBRADA con resultados reales: "Goles 2.5" (mal calibrado)
    queda fuera solo, y entra "Doble oportunidad" (el mercado más fiable).
  - v1 sugería 4 combinadas casi idénticas por nivel. Ahora un partido sale en
    una sola combinada (dic-2026).
  - Dentro de cada nivel se elige la de MAYOR cuota que respeta su piso de
    probabilidad: la mejor paga posible para ese riesgo, no la "menos mala".

Supuestos que siguen: partidos independientes entre sí (por eso nunca dos
picks del mismo partido) y cuota justa = 1/probabilidad; la de una casa real
paga menos — se muestra aparte una estimación con BOOKMAKER_MARGIN por pick.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import pandas as pd

from .calibration import HALF_MARKETS, Calibrator, candidate_legs

# Elegidos con parlay_backtest.py (15 jornadas, oct-2026) entre 0.60/0.65/0.70
# y 1/2 picks por partido: 0.60 + 2 fue donde lo PROMETIDO coincidió mejor con
# lo REAL en los tres niveles. Muestra chica: re-evaluar con
# `python -m src.parlay_backtest` cuando haya más jornadas.
MIN_LEG_PROB = 0.60  # probabilidad CALIBRADA mínima de cada pick
MIN_LEGS = 2
# Dic-2026 (análisis de las apuestas del usuario): con piernas de 65-70%, una
# cuádruple o quíntuple gana 1 de cada 5-8 veces y 11 de 14 combinadas perdidas
# cayeron por UNA pierna. Máximo 3 piernas.
MAX_LEGS = 3
LEGS_PER_MATCH = 2  # mejores picks por partido que se consideran (se usa 1 por combinada)
MAX_MATCHES_CONSIDERED = 12
BOOKMAKER_MARGIN = 0.05  # margen típico por selección de una casa
# Mercados de un solo tiempo: las casas cobran más margen ahí, y no tenemos su
# cuota real (The Odds API los cobra por partido) — se estiman con este margen.
HALF_MARKET_MARGIN = 0.07
# Si entran picks de un solo tiempo, y con cuántos picks resueltos de ese
# mercado como mínimo (backtest + registro). Decidido con half_backtest.py
# (oct-2026, 352 partidos, 34 jornadas, calibración sin la jornada evaluada):
#   - Gol 1T (67% real vs 69% prometido) y Gol 2T (80% vs 77%): bien calibrados.
#   - +/-1.5 en 1T (61% vs 68%) y en 2T (50% vs 61%): sobreestimados.
#   - Combinadas, retorno por $1 sin -> con picks por tiempo: Alta 0.99 -> 0.99,
#     Equilibrada 1.01 -> 0.92, Cuota alta 0.90 -> 0.58. Aun dejando solo los
#     bien calibrados: 0.99 / 1.00 / 0.66. El margen extra de la casa en esos
#     mercados se come la cuota más alta. Apagado hasta que la evidencia cambie:
#     re-evaluar con `python -m src.half_backtest` (la tarea semanal lo corre).
HALF_MARKETS_ENABLED = False
HALF_MIN_SAMPLE = 150

# (nombre, probabilidad combinada mínima, máxima) — niveles absolutos.
TIERS = [
    ("Alta probabilidad", 0.40, 1.01),
    ("Equilibrada", 0.25, 0.40),
    ("Cuota alta", 0.12, 0.25),
]
# Dic-2026 (pedido del usuario): un partido sale en UNA sola combinada, de cualquier
# nivel. Antes podían compartir la mitad y las sugerencias se veían repetidas; además,
# si ese partido fallaba, se caían varias a la vez.
MAX_SUGGESTIONS_PER_TIER = 1
# Mercados donde el modelo rinde peor que la frecuencia de la liga ("🔴 Débil"): fuera.
# En los tips resueltos fueron los peores contra la cuota de cierre (-8,0%, contra
# -4,0% en los de fuerza 0 a 5; 108 tips, dic-2026).
WEAK_STRENGTH = -5.0
# Pisos de cuota al ordenar por porcentaje + fortaleza (la app): sin ellos salían combinadas
# de cuota 1.20 (dos picks de 1.06 y 1.13). No mejoran el retorno (131 jornadas: 0,97 -> 0,94
# por peso, dentro del ruido); son para que la sugerencia pague algo.
MIN_SUGGESTED_LEG, MIN_SUGGESTED_COMBO = 1.20, 1.80

# Monto plano por combinada: una fracción FIJA y chica de la banca, solo para las
# que tienen valor confirmado a cuota real. Kelly no sirve acá: en combinadas da
# montos minúsculos y es muy sensible a errores de probabilidad, que se
# multiplican pick a pick.
COMBO_STAKE_FRACTION = 0.01
# Con cuota real, la probabilidad del pick es un promedio entre la calibrada del
# modelo y la que implica la cuota: un Poisson simple se equivoca más que el
# mercado. Medido: sin esto, Nations League J4 (oct-2026) daba combinadas con
# +100% de valor esperado — imposible; era el modelo (34% de acierto en esa
# competición) contradiciendo al mercado. Mismo criterio que value_tips.py.
MODEL_WEIGHT_WITH_ODDS = 0.5
# Si la casa paga más de esto veces la cuota justa del modelo, el mercado
# discrepa demasiado (lesión, rotación, error de emparejamiento): el pick se
# DESCARTA en vez de tratarlo como una ganga.
MAX_ODDS_VS_FAIR = 1.3
MIN_LEG_ODDS = 1.05  # un pick que paga menos que esto no aporta y solo suma riesgo


def odds_key(market: str, pick: str) -> str | None:
    """Clave de odds_api.PRICE_KEYS para un pick, o None si ese mercado no
    tiene cuota real disponible. Ambos anotan solo la trae 365scores (The
    Odds API no la da en el plan gratis): sin ella queda como cuota estimada."""
    if market == "Resultado":
        return {"Local": "home", "Empate": "draw", "Visitante": "away"}.get(pick)
    if market == "Doble oportunidad":
        return "dc_1x" if pick.startswith("1X") else "dc_x2"
    if market == "Goles":
        return "over" if pick.startswith("+") else "under"
    if market == "Ambos anotan":
        return "btts_yes" if pick == "Sí" else "btts_no"
    return None


@dataclass
class Leg:
    match: str  # "Sunderland vs Leeds Utd" (local y visitante juntos)
    market: str  # "Resultado" / "Doble oportunidad" / "Goles" / "Ambos anotan"
    pick: str  # "Local" / "1X (local o empate)" / "+2.5 goles" / "Sí"
    probability: float  # calibrada, 0-1
    model_probability: float  # la del modelo antes de calibrar
    fair_odds: float
    home_team: str = ""
    away_team: str = ""
    book_odds: float | None = None  # mejor cuota real encontrada (None = no hay)
    bookmaker: str = ""
    strength: float | None = None  # "Fuerza en la liga" del mercado, en puntos
    sharp_prob: float | None = None  # probabilidad justa de Pinnacle, si se conoce (value_feed)
    start_utc: str = ""

    @property
    def score(self) -> float:
        """Lo que se mira al armarlas a mano: el porcentaje más la fortaleza (en puntos)."""
        return 100 * self.probability + max(-10.0, min(10.0, self.strength or 0.0))

    @property
    def payout_odds(self) -> float:
        """La real si existe; si no, la justa menos el margen típico de una casa
        (mayor en los mercados de un solo tiempo)."""
        if self.book_odds:
            return self.book_odds
        margen = HALF_MARKET_MARGIN if self.market in HALF_MARKETS else BOOKMAKER_MARGIN
        return self.fair_odds * (1 - margen)


@dataclass
class Parlay:
    legs: list[Leg]
    combined_probability: float
    combined_odds: float  # justa
    estimated_odds: float  # lo que pagaría una casa: real donde la hay, estimada donde no
    risk: str  # nombre del nivel (TIERS)

    @property
    def all_real_odds(self) -> bool:
        return all(l.book_odds for l in self.legs)

    @property
    def expected_value(self) -> float:
        """Ganancia esperada por peso apostado (0.05 = +5%). Solo es una
        medida de VALOR real si all_real_odds; si no, es una estimación."""
        return self.combined_probability * self.estimated_odds - 1

    @property
    def real_value(self) -> float | None:
        """Ganancia a la larga por peso contra el precio justo de Pinnacle; None si falta alguno."""
        if not self.all_real_odds or any(l.sharp_prob is None for l in self.legs):
            return None
        v = 1.0
        for l in self.legs:
            v *= l.sharp_prob * l.book_odds
        return v - 1

    def stake(self, bankroll: float) -> int:
        """Monto sugerido (múltiplo de $100) — 0 si no hay valor confirmado."""
        if not self.all_real_odds or self.expected_value <= 0:
            return 0
        return int(bankroll * COMBO_STAKE_FRACTION // 100 * 100)

    def describe(self) -> str:
        return " + ".join(f"{l.match} ({l.market}: {l.pick})" for l in self.legs)


def legs_by_match(predictions: pd.DataFrame, calibrator: Calibrator | None,
                  odds_lookup=None, include_half: bool | None = None) -> dict[str, list[Leg]]:
    """`odds_lookup(fila_de_predicción, clave) -> (cuota, casa) | None` — de
    dónde sacar la cuota real de cada pick (ver app.py); None = sin cuotas.
    `include_half`: forzar con/sin mercados de un solo tiempo (backtest); por
    defecto, HALF_MARKETS_ENABLED."""
    calibrator = calibrator or Calibrator()
    con_mitades = HALF_MARKETS_ENABLED if include_half is None else include_half
    por_partido: dict[str, list[Leg]] = {}
    for _, row in predictions.iterrows():
        home = row.get("home_team_short") or row["home_team"]
        away = row.get("away_team_short") or row["away_team"]
        partido = f"{home} vs {away}"
        legs = []
        mitades = (tuple(row.get(c) for c in ("h1_home_xg", "h1_away_xg", "h2_home_xg", "h2_away_xg"))
                   if con_mitades else None)
        for mercado, pick, p_modelo in candidate_legs(row["home_win"], row["draw"], row["away_win"],
                                                     row.get("over_2_5"), row.get("btts"), mitades):
            if mercado in HALF_MARKETS and calibrator.market_sample(mercado) < HALF_MIN_SAMPLE:
                continue  # sin evidencia suficiente de ese mercado todavía
            p = calibrator.calibrate(mercado, p_modelo, row.get("competition"))
            if p < MIN_LEG_PROB or p >= 1:
                continue
            clave = odds_key(mercado, pick)
            real = odds_lookup(row, clave) if (odds_lookup and clave) else None
            if real:
                if real[0] > MAX_ODDS_VS_FAIR / p:
                    continue  # el mercado contradice fuerte al modelo: fuera
                if real[0] < MIN_LEG_ODDS:
                    continue  # paga casi nada y suma riesgo a la combinada
                p = MODEL_WEIGHT_WITH_ODDS * p + (1 - MODEL_WEIGHT_WITH_ODDS) / real[0]
                if p < MIN_LEG_PROB:
                    continue
            leg = Leg(partido, mercado, pick, p, p_modelo, round(1 / p, 2), row["home_team"], row["away_team"])
            if real:
                leg.book_odds, leg.bookmaker = round(real[0], 2), real[1]
            legs.append(leg)
        if legs:
            legs.sort(key=lambda l: l.probability, reverse=True)
            por_partido[partido] = legs[:LEGS_PER_MATCH]
    return por_partido


def _tier(prob: float) -> str | None:
    for nombre, piso, techo in TIERS:
        if piso <= prob < techo:
            return nombre
    return None


def legs_from_candidates(candidatos: pd.DataFrame) -> dict[str, list[Leg]]:
    """Picks de estadísticas y mercados especiales de Tips (corners, tarjetas,
    faltas, remates, tiros al arco, fueras de juego, paradas, "Más …") como
    picks de combinada. Pedido del usuario (dic-2026). Solo los que Tips ya
    aprobó (backtest de la liga); los de goles/resultado (sin peso_modelo) y
    los del 1er tiempo se quedan fuera: esos ya los arma legs_by_match.
    Probabilidad: la de Tips, mezclada con la cuota real si la hay."""
    extra: dict[str, list[Leg]] = {}
    if candidatos is None or candidatos.empty or "peso_modelo" not in candidatos:
        return extra
    d = candidatos[candidatos["peso_modelo"].notna()]
    if "odds_key" in d:
        d = d[~d["odds_key"].astype(str).str.startswith("1t:")]
    for _, r in d.iterrows():
        p = float(r["prob_modelo"])
        cuota = pd.to_numeric(r.get("cuota_auto"), errors="coerce")
        real = cuota if pd.notna(cuota) and cuota > 1 else None
        if real:
            if real > MAX_ODDS_VS_FAIR / p or real < MIN_LEG_ODDS:
                continue
            peso = float(r["peso_modelo"])
            p = peso * p + (1 - peso) / real
        if p < MIN_LEG_PROB or p >= 1:
            continue
        leg = Leg(r["partido"], r["mercado"], r["pick"], p, float(r["prob_modelo"]), round(1 / p, 2),
                  r["home_team"], r["away_team"])
        if real:
            leg.book_odds, leg.bookmaker = round(float(real), 2), str(r.get("casa") or "")
        extra.setdefault(r["partido"], []).append(leg)
    return extra


def build_parlays(predictions: pd.DataFrame, calibrator: Calibrator | None = None,
                  odds_lookup=None, include_half: bool | None = None,
                  extra_legs: dict[str, list[Leg]] | None = None, strength_of=None) -> list[Parlay]:
    """Hasta una combinada por nivel, sin repetir partidos. `strength_of(competición, mercado,
    clave, pick)` -> puntos o None: descarta los mercados débiles y ordena por porcentaje +
    fortaleza (los backtests no lo pasan: esa fuerza ya vio los resultados)."""
    por_partido = legs_by_match(predictions, calibrator, odds_lookup, include_half)
    # Estadísticas / especiales de Tips: compiten con los de goles por el cupo
    # de cada partido (se queda lo más probable); nunca dos del mismo partido.
    for partido, legs in (extra_legs or {}).items():
        todos = por_partido.get(partido, []) + legs
        todos.sort(key=lambda l: l.probability, reverse=True)
        por_partido[partido] = todos if strength_of else todos[:LEGS_PER_MATCH]
    if strength_of:
        liga = {(r["home_team"], r["away_team"]): r.get("competition") for _, r in predictions.iterrows()}
        for partido, legs in list(por_partido.items()):
            for l in legs:
                if l.strength is None:
                    l.strength = strength_of(liga.get((l.home_team, l.away_team)), l.market,
                                             odds_key(l.market, l.pick) or "", l.pick)
            fuertes = sorted((l for l in legs if (l.strength or 0.0) > WEAK_STRENGTH
                              and l.payout_odds >= MIN_SUGGESTED_LEG), key=lambda l: -l.score)
            if fuertes:
                por_partido[partido] = fuertes[:LEGS_PER_MATCH]
            else:
                del por_partido[partido]
    if len(por_partido) < MIN_LEGS:
        return []
    partidos = sorted(por_partido, key=lambda m: por_partido[m][0].score,
                      reverse=True)[:MAX_MATCHES_CONSIDERED]

    candidatas: dict[str, list[Parlay]] = {nombre: [] for nombre, _, _ in TIERS}
    for tam in range(MIN_LEGS, min(MAX_LEGS, len(partidos)) + 1):
        for combo_partidos in combinations(partidos, tam):
            for legs in product(*(por_partido[m] for m in combo_partidos)):
                prob = 1.0
                for l in legs:
                    prob *= l.probability
                nivel = _tier(prob)
                if nivel is None:
                    continue
                paga = 1.0
                for l in legs:
                    paga *= l.payout_odds
                if strength_of and paga < MIN_SUGGESTED_COMBO:
                    continue
                candidatas[nivel].append(Parlay(
                    legs=list(legs), combined_probability=prob, combined_odds=round(1 / prob, 2),
                    estimated_odds=round(paga, 2), risk=nivel,
                ))

    elegidas: list[Parlay] = []
    usados: set[str] = set()  # partidos ya puestos en otra combinada
    for nombre, _, _ in TIERS:
        # Primero el mayor VALOR ESPERADO (prob. calibrada x lo que paga la
        # casa): con cuotas reales premia los picks que la casa paga de más; sin
        # ellas, castiga cada pick extra con su margen. A igual valor, la que
        # más paga; a igual paga, la de menos picks.
        # Con todas las cuotas reales, solo las de valor esperado positivo
        # (dic-2026): si la casa paga menos de lo que vale, no se sugiere.
        candidatas[nombre] = [p for p in candidatas[nombre] if not p.all_real_odds or p.expected_value > 0]
        if strength_of:  # como se arma a mano: mercados distintos y, entre ellos, los mejores
            orden = sorted(candidatas[nombre], key=lambda p: (
                -len({l.market for l in p.legs}) / len(p.legs), -round(sum(l.score for l in p.legs) / len(p.legs), 1),
                -p.estimated_odds))
        else:
            orden = sorted(candidatas[nombre],
                           key=lambda p: (-round(p.expected_value, 4), -p.estimated_odds, len(p.legs)))
        n = 0
        for p in orden:
            partidos_p = {l.match for l in p.legs}
            if partidos_p & usados:
                continue
            usados |= partidos_p
            elegidas.append(p)
            n += 1
            if n == MAX_SUGGESTIONS_PER_TIER:
                break
    return elegidas
