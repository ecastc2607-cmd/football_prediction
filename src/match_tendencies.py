"""
Sugerencias de corners, faltas y tarjetas para partidos AÚN NO JUGADOS, a partir
del promedio histórico real de cada equipo — no del modelo de goles.

La fuente es data/tracking/match_stats_log.csv, que se alimenta de dos formas:
  - Automáticamente, cada vez que la pestaña "En vivo" consulta un partido real.
  - A propósito, corriendo scripts/backfill_match_stats.py contra Goal API.

Desde nov-2026, si se pasa la competición, el esperado sale del mismo modelo
de Tips (totals_model: lo que genera cada equipo Y lo que le generan sus
rivales, encogido hacia el promedio de la liga). La suma simple de promedios
propios acertaba Sí/No en 8.5 corners el 55% de las veces (peor que decir
siempre "Sí", 58%) y en Champions erraba por 3.7 corners de media contra 3.0
del modelo. Sin competición queda la tendencia simple de antes. Con pocos partidos en el log el promedio es poco fiable
— por eso cada pick se marca como de baja confianza cuando alguno de los dos
equipos tiene menos de match_stats_log.MIN_SAMPLE_FOR_CONFIDENCE partidos.

Líneas de referencia: son las que el propio proyecto usa para decidir "Sí" o
"No" (no la cuota exacta de ninguna casa de apuestas en particular) — elegidas
porque son los valores de over/under más comunes en estos mercados.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import config
from .match_stats_log import MIN_SAMPLE_FOR_CONFIDENCE, team_averages

CORNERS_LINE = 8.5
FALTAS_LINE = 22.5
TARJETAS_LINE = 3.5  # de ambos equipos; la roja cuenta 2


@dataclass
class TendencyPick:
    label: str                 # "Corners", "Faltas", "Tarjetas"
    line: float
    expected: float | None     # suma esperada de ambos equipos, o None si falta muestra
    probable: str | None       # "Sí" / "No" / None
    low_confidence: bool
    sample_home: int
    sample_away: int

    def describe(self) -> str:
        """Texto compacto para una celda de tabla."""
        if self.expected is None:
            return "Sin datos"
        marca = "⚠ " if self.low_confidence else ""
        return f"{marca}{self.probable} · {self.expected:.1f} esp."


def load_team_averages(competition_code: str) -> pd.DataFrame:
    """Promedios por equipo de esa competición, indexados por nombre de equipo
    (para no repetir el groupby en cada partido de la jornada)."""
    averages = team_averages(competition_code)
    return averages.set_index("team") if not averages.empty else averages


def _lookup(averages_by_team: pd.DataFrame, team: str, column: str) -> tuple[float | None, int]:
    if averages_by_team.empty or team not in averages_by_team.index:
        return None, 0
    row = averages_by_team.loc[team]
    return row[column], int(row["partidos"])


def _model_pick(competition: str, home_team: str, away_team: str, label: str, line: float,
                h_n: int, a_n: int) -> TendencyPick | None:
    """El pick con el modelo de Tips (special_markets.stat_prediction), o None
    si la liga no tiene historial suficiente."""
    from . import special_markets as sm

    col = {"Corners": "cor", "Faltas": "fal", "Tarjetas": "tar"}[label]
    try:
        pr = sm.stat_prediction(config.strength_code(competition), home_team, away_team, col, line)
    except Exception:
        return None
    if not pr:
        return None
    return TendencyPick(label, line, round(pr["esperado"], 1), "Sí" if pr["p_mas"] >= 0.5 else "No",
                        h_n < MIN_SAMPLE_FOR_CONFIDENCE or a_n < MIN_SAMPLE_FOR_CONFIDENCE, h_n, a_n)


def pick_tendencies(averages_by_team: pd.DataFrame, home_team: str, away_team: str,
                    competition: str | None = None) -> list[TendencyPick]:
    """Sugerencias de corners/faltas/tarjetas para un partido. Con `competition`,
    el esperado es el del modelo de Tips; sin ella (o sin historial de la liga),
    la suma de los promedios de load_team_averages(). Nunca falla: si falta la
    muestra de alguno de los dos equipos, esa fila queda en "Sin datos".
    """
    if competition:
        _, h_n = _lookup(averages_by_team, home_team, "partidos")
        _, a_n = _lookup(averages_by_team, away_team, "partidos")
        modelo = [_model_pick(competition, home_team, away_team, label, line, h_n, a_n)
                  for label, line in (("Corners", CORNERS_LINE), ("Faltas", FALTAS_LINE), ("Tarjetas", TARJETAS_LINE))]
        if all(modelo):
            return modelo
    picks = []
    for label, column, line in [
        ("Corners", "corners_prom", CORNERS_LINE),
        ("Faltas", "faltas_prom", FALTAS_LINE),
    ]:
        h_val, h_n = _lookup(averages_by_team, home_team, column)
        a_val, a_n = _lookup(averages_by_team, away_team, column)
        if h_val is None or a_val is None:
            picks.append(TendencyPick(label, line, None, None, True, h_n, a_n))
            continue
        expected = round(h_val + a_val, 1)
        picks.append(TendencyPick(
            label, line, expected, "Sí" if expected >= line else "No",
            h_n < MIN_SAMPLE_FOR_CONFIDENCE or a_n < MIN_SAMPLE_FOR_CONFIDENCE,
            h_n, a_n,
        ))

    # Tarjetas de ambos equipos, como las cuenta la casa (la roja vale 2).
    h_am, h_n = _lookup(averages_by_team, home_team, "tarjetas_amarillas_prom")
    h_ro, _ = _lookup(averages_by_team, home_team, "tarjetas_rojas_prom")
    a_am, a_n = _lookup(averages_by_team, away_team, "tarjetas_amarillas_prom")
    a_ro, _ = _lookup(averages_by_team, away_team, "tarjetas_rojas_prom")
    if h_am is None or a_am is None:
        picks.append(TendencyPick("Tarjetas", TARJETAS_LINE, None, None, True, h_n, a_n))
    else:
        expected = round(config.card_total(h_am + a_am, (h_ro or 0) + (a_ro or 0)), 1)
        picks.append(TendencyPick(
            "Tarjetas", TARJETAS_LINE, expected, "Sí" if expected >= TARJETAS_LINE else "No",
            h_n < MIN_SAMPLE_FOR_CONFIDENCE or a_n < MIN_SAMPLE_FOR_CONFIDENCE,
            h_n, a_n,
        ))

    return picks
