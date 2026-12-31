"""
Plan de banca (dic-2026): con UN solo dato, la banca, decide cuánto apostar hoy y en qué.

Qué se apuesta: opciones donde tu casa paga más que el precio justo de Pinnacle
(value_feed.py). Sin ventaja no se apuesta: ninguna forma de repartir la banca vuelve
ganadora una apuesta que paga de menos (simulación en docs/plan_de_banca.md).

Cuánto: una fracción de Kelly de la ventaja PRUDENTE (la medida se recorta con EDGE_KEEP,
porque una parte se pierde antes de que alcances a apostar), con tope por apuesta y por día.
El monto es un porcentaje de la banca: baja solo en una mala racha y sube solo en una buena.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

# Valores medidos en docs/plan_de_banca.md. Con ellos el plan salió positivo, y también con las
# 17 variantes probadas: no se eligió la mejor, para no ajustar al azar de esta muestra.
MIN_EDGE = 0.01  # ventaja mínima de cada selección sobre el precio justo
EDGE_KEEP = 0.6  # parte de la ventaja que se cuenta al calcular el monto (al cierre queda ~0.8)
KELLY = 0.5
MAX_PER_BET = 0.02  # de la banca
MAX_PER_DAY = 0.05
MAX_BETS = 3
SHORTLIST = 12  # selecciones que se muestran como reemplazo
NEAR_EDGE = -0.03  # las que casi alcanzan también se muestran: otra casa puede pagar lo que falta
MIN_STAKE = 500  # COP; el usuario ha hecho cupones desde ~$900
ROUND_TO = 100
TARGET_ODDS = (1.9, 4.0)  # cuota total buscada al juntar selecciones en un doble
LEG_ODDS = (1.20, 4.0)
PLAN_NAME = "Plan de banca"  # como queda en tips_log y Reportes
# Otra forma de armarlo (pedido del usuario, 29-dic-2026): sin dobles y solo con cuota baja, para
# acertar más seguido con la misma ventaja. Se guarda aparte: así Reportes compara las dos.
SINGLES_NAME = "Plan de banca · sencillas"
SINGLES_MAX_ODDS = 2.0  # la cuota debe ser MENOR
REFERENCE_BANK = 100_000  # el historial es público: se guarda con esta banca, no con la del usuario


@dataclass
class Option:
    """Una selección apostable. `prob` es la justa (sin margen) y `odds` la de tu casa."""
    competition: str
    start_utc: str
    home: str
    away: str
    market: str
    pick: str
    prob: float
    odds: float
    house: str = ""
    link: str = ""
    strength: float | None = None  # puntos de "Fuerza en la liga"
    model_prob: float | None = None

    @property
    def edge(self) -> float:
        return self.prob * self.odds - 1

    @property
    def min_odds(self) -> float:
        """Cuota mínima para que siga valiendo la pena; más baja, no se apuesta."""
        return math.ceil(100 * (1 + MIN_EDGE) / self.prob - 1e-9) / 100

    @property
    def match(self) -> tuple[str, str, str]:
        return self.home, self.away, str(self.start_utc)[:10]


@dataclass
class Bet:
    legs: list[Option]
    stake: int = 0
    odds: float = field(init=False)
    prob: float = field(init=False)

    def __post_init__(self):
        self.odds = math.prod(l.odds for l in self.legs)
        self.prob = math.prod(l.prob for l in self.legs)

    @property
    def edge(self) -> float:
        return self.prob * self.odds - 1

    @property
    def kind(self) -> str:
        return {1: "Sencilla", 2: "Doble", 3: "Triple"}.get(len(self.legs), f"Combinada ({len(self.legs)})")


def stake_fraction(prob: float, odds: float) -> float:
    """Fracción de la banca de una apuesta: KELLY x Kelly con la ventaja recortada."""
    ventaja = (prob * odds - 1) * EDGE_KEEP
    return 0.0 if ventaja <= 0 or odds <= 1 else min(KELLY * ventaja / (odds - 1), MAX_PER_BET)


def best_per_match(options: list[Option], singles: bool = False) -> list[Option]:
    """Una por partido (dos del mismo partido repiten el riesgo): la que más hace crecer la
    banca (ventaja² / (cuota − 1)), que castiga las cuotas altas con ventaja incierta."""
    validas = [o for o in options if o.edge >= MIN_EDGE and LEG_ODDS[0] <= o.odds <= LEG_ODDS[1]
               and (not singles or o.odds < SINGLES_MAX_ODDS)]
    mejores: dict = {}
    for o in sorted(validas, key=lambda o: -o.edge ** 2 / (o.odds - 1)):
        mejores.setdefault(o.match, o)
    return list(mejores.values())


def _pair_up(legs: list[Option], n_bets: int) -> list[list[Option]]:
    """Hasta `n_bets` apuestas sin repetir partido. Las selecciones de cuota baja se juntan de a
    dos (la ventaja se suma) en la misma casa (un cupón no mezcla casas), buscando mercados distintos; las demás van solas."""
    libres, grupos = list(legs[:2 * n_bets]), []
    while libres and len(grupos) < n_bets:
        a = libres.pop(0)
        parejas = [b for b in libres if b.house == a.house and TARGET_ODDS[0] <= a.odds * b.odds <= TARGET_ODDS[1]]
        if a.odds < TARGET_ODDS[0] and parejas:
            b = max(parejas, key=lambda b: (b.market != a.market, b.edge))
            libres.remove(b)
            grupos.append([a, b])
        else:
            grupos.append([a])
    return grupos


def plan(options: list[Option], bank: float, max_bets: int = MAX_BETS, singles: bool = False) -> list[Bet]:
    """Apuestas del día con su monto. Lista vacía = hoy no se apuesta. `singles`: solo sencillas
    con cuota menor de SINGLES_MAX_ODDS, sin juntarlas en dobles. Se eligen por ventaja y salen de la más a la
    menos probable (pedido del usuario, 31-dic-2026): elegirlas por probabilidad acierta más pero rinde menos."""
    mejores = best_per_match(options, singles)
    apuestas = [Bet(g) for g in ([[o] for o in mejores[:max_bets]] if singles else _pair_up(mejores, max_bets))]
    fr = [stake_fraction(b.prob, b.odds) for b in apuestas]
    total = sum(fr)
    escala = min(1.0, MAX_PER_DAY / total) if total else 0.0
    for b, f in zip(apuestas, fr):
        b.stake = int(bank * f * escala // ROUND_TO * ROUND_TO)
        if b.stake < MIN_STAKE:  # la casa no acepta menos: se sube solo si sigue bajo el tope
            b.stake = MIN_STAKE if MIN_STAKE <= bank * MAX_PER_BET else 0
    return sorted((b for b in apuestas if b.stake > 0), key=lambda b: -b.prob)


def shortlist(options: list[Option], singles: bool = False) -> list[Option]:
    """Para cuando tu casa no paga el mínimo (pedido del usuario, 30-dic-2026): hasta SHORTLIST selecciones,
    primero las que ya tienen ventaja y luego las que están cerca de tenerla; en cada grupo, de la más a la menos
    probable. Máximo una por mercado y dos por partido."""
    cerca = [o for o in options if o.edge >= NEAR_EDGE and LEG_ODDS[0] <= o.odds <= LEG_ODDS[1]
             and (not singles or max(o.odds, o.min_odds) < SINGLES_MAX_ODDS)]
    cerca.sort(key=lambda o: (0, -o.edge ** 2 / (o.odds - 1)) if o.edge >= MIN_EDGE else (1, -o.edge))
    salida: list[Option] = []
    for o in cerca:
        mismo = [x for x in salida if x.match == o.match]
        if len(mismo) < 2 and all(x.market != o.market for x in mismo):
            salida.append(o)
    return sorted(salida[:SHORTLIST], key=lambda o: (o.edge < MIN_EDGE, -o.prob))


def outcomes(bets: list[Bet]) -> dict:
    """Total, prob. de cerrar el día en ganancia y peor caso. Las apuestas no comparten partido."""
    from itertools import product

    total = sum(b.stake for b in bets)
    gana = 0.0
    for r in product((True, False), repeat=len(bets)):
        p = math.prod(b.prob if ok else 1 - b.prob for b, ok in zip(bets, r))
        if sum(b.stake * (b.odds - 1) if ok else -b.stake for b, ok in zip(bets, r)) > 0:
            gana += p
    return {"total": total, "prob_gana": gana, "max": sum(b.stake * (b.odds - 1) for b in bets),
            "esperado": sum(b.stake * b.edge for b in bets)}


def tickets(bets: list[Bet]) -> list[dict]:
    """Boletos para tips_log.record (Reportes)."""
    from .config import competition_name

    return [{"tipo": b.kind, "odds": b.odds, "prob": b.prob, "stake": b.stake, "budget": None,
             "legs": [{"competition": l.competition, "competition_name": competition_name(l.competition),
                       "utc_date": l.start_utc, "home_team": l.home, "away_team": l.away, "market": l.market,
                       "pick": l.pick, "prob_modelo": l.model_prob, "prob_ajustada": l.prob, "cuota": l.odds}
                      for l in b.legs]} for b in bets]


HELP = f"""
**Qué se apuesta.** Solo selecciones donde Rushbet o BWIN pagan al menos {MIN_EDGE:.0%} más que el precio justo. El precio
justo sale de Pinnacle, la casa con menos margen, quitándole su ganancia. Mira resultado, doble oportunidad, goles, ambos
marcan, hándicap, empate no válido, córners y tarjetas.

**Cuánto.** Un porcentaje de tu banca según la ventaja: máximo {MAX_PER_BET:.0%} por apuesta y {MAX_PER_DAY:.0%} por día,
hasta {MAX_BETS} apuestas. Si la banca baja, el monto baja solo; si sube, sube solo.

**Cómo se arman.** Una selección por partido. Las de cuota baja se juntan de a dos
si son de la misma casa; las demás van solas. Con **"Sencillas con cuota menor de 2"** (en ⚙️ Opciones) no se juntan y las
cuotas de {SINGLES_MAX_ODDS:.0f} o más no entran. Se muestran de menor a mayor riesgo: la primera es la que más veces acierta.

| En un año típico | Ganadas | Perdidas | Banca | Fallos seguidos |
|---|---|---|---|---|
| Con dobles | 174 | 200 | +26% | 8 |
| Sencillas con cuota menor de {SINGLES_MAX_ODDS:.0f} | 256 | 138 | +23% | 5 |

La ganancia esperada es parecida: las sencillas aciertan más seguido, pero cada acierto paga menos. Los fallos seguidos son la
peor racha típica del año.

**Si tu casa no paga el mínimo.** Pasa seguido: de cada 10 apuestas con ventaja vistas 3 horas antes, a la hora y media
siguen pagando 8, y a la hora del partido menos de la mitad. Abre **"¿Tu casa paga otra cosa?"**, escribe las cuotas que ves
y la app elige las que sí valen la pena, en la casa que sea.

**Reglas para que funcione**
1. Consulta el mismo día, unas 3 horas antes del primer partido, y apuesta en la siguiente media hora.
2. No apuestes por debajo de la cuota mínima indicada: ahí la ventaja ya no existe.
3. No subas el monto para recuperar una pérdida ni por estar en buena racha.
4. Si el plan dice $0, ese día no se apuesta.
5. Actualiza tu banca aquí después de cada jornada.
6. En el total de tarjetas la roja cuenta 2 (máximo 3 por jugador): una sola expulsión puede tumbar un "Menos de".
7. Si la banca cae a la mitad, para: con la ventaja medida eso casi no pasa, así que algo cambió. Revisa en
Reportes → Valor de los tips si la ventaja sigue siendo positiva.

**Qué esperar.** Medido con partidos de 2026, un año típico cierra cerca de +23% y 8 de cada 10 cierran en ganancia. Si
la ventaja real fuera la mitad, sería cerca de +8%; si fuera cero, −3%. Lo prudente es contar con la mitad. Casi la mitad de los meses cierran en rojo, y es normal fallar
8 dobles seguidos o ver la banca 20% abajo. No hay ganancia asegurada: juega solo dinero que puedas perder.
"""
