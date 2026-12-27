"""Movimiento de las cuotas prepartido de BWIN: apertura -> ahora (pedido del usuario, dic-2026).

Alerta de la Jornada y revisión 30 min antes del inicio, para actuar antes del
cierre del mercado. Lo que se compara es la probabilidad SIN margen de cada
opción (1X2, goles 2.5 y ambos anotan), no la cuota cruda: así un cambio en el
margen de la casa no cuenta como movimiento.

Medido antes de fijar los umbrales (dic-2026):
- BWIN, 688 partidos capturados con resultado: la cuota de cierre predice mejor
  que la de apertura en los tres mercados (log-loss 1X2 0.556 vs 0.565). El
  lado que se reforzó 8 pts o más ganó 56% contra 46% que daba la apertura
  (57% el cierre): ROI +21.9% a la cuota de apertura, -5.7% a la de cierre. El
  que se debilitó 8 pts o más ganó 36.7% contra 51.3% (40.5% el cierre): ROI
  -34% a la apertura y -16% incluso al cierre. Entre 5 y 8 pts, lo mismo más
  suave (52.5% vs 44.7%; 42.0% vs 48.2%).
- La apertura de BWIN es floja: algún mercado se mueve 5 pts o más en el 56%
  de los partidos, 8 o más en el 26% y 10 o más en el 12% (en Bet365, con
  football-data, 5 pts ya es el top 8%). Por eso la alerta va en 8 pts.
- El 82% del movimiento de BWIN ya pasó 30 min antes del inicio; de ahí al
  cierre se mueve 0.5 pts en la mediana y no sigue la tendencia (correlación
  -0.01, 551 partidos). La revisión a 30 min ve casi el cierre y deja tiempo
  para actuar.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

ALERTA_PTS = 8.0    # ~1 de cada 4 partidos en BWIN: cambio significativo
VIGILAR_PTS = 5.0   # se muestra en la tabla, sin alarma
REVISION_MIN = 30   # la revisión previa al cierre
# Desde cuántos minutos antes del inicio las cuotas se piden frescas (cada pocos
# minutos) en vez de reutilizar la foto de hasta 20 min: así hay una foto en la
# marca de los 30 min aunque la captura corra cada 5.
FRESCA_DESDE_MIN = REVISION_MIN + 15
FRESCA_MAX_AGE_MIN = 3

# (mercado, ((clave de odds_api.PRICE_KEYS, nombre), ...), columna del modelo por opción)
MARKETS = (
    ("1X2", (("home", "Gana {local}"), ("draw", "Empate"), ("away", "Gana {visitante}"))),
    ("Goles", (("over", "Más de 2.5 goles"), ("under", "Menos de 2.5 goles"))),
    ("Ambos anotan", (("btts_yes", "Ambos anotan: sí"), ("btts_no", "Ambos anotan: no"))),
)
# Probabilidad del modelo (en %) de cada opción, desde una fila de predicciones.
MODEL_PROB = {
    "home": lambda p: p.get("home_win"), "draw": lambda p: p.get("draw"), "away": lambda p: p.get("away_win"),
    "over": lambda p: p.get("over_2_5"),
    "under": lambda p: None if p.get("over_2_5") is None else 100 - p["over_2_5"],
    "btts_yes": lambda p: p.get("btts"),
    "btts_no": lambda p: None if p.get("btts") is None else 100 - p["btts"],
}


def _cuota(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if v == v and v > 1 else None


def _sin_margen(cuotas: list[float]) -> list[float]:
    inv = [1 / c for c in cuotas]
    total = sum(inv)
    return [100 * i / total for i in inv]


def level(delta: float) -> str:
    """'alerta' (>= ALERTA_PTS), 'vigilar' (>= VIGILAR_PTS) o ''."""
    d = abs(delta)
    return "alerta" if d >= ALERTA_PTS else "vigilar" if d >= VIGILAR_PTS else ""


def moves(row: dict, local: str = "Local", visitante: str = "Visitante") -> list[dict]:
    """Una entrada por opción con cuota de apertura y actual: {"mercado",
    "clave", "opcion", "apertura", "ahora", "p_apertura", "p_ahora", "delta"}
    (probabilidades sin margen, en %; delta en puntos). `row` es una fila de
    odds_api.get_odds_table con fuente 365scores (trae open_<clave>)."""
    salida = []
    for mercado, opciones in MARKETS:
        ap = [_cuota(row.get(f"open_{k}")) for k, _ in opciones]
        ah = [_cuota(row.get(f"co_{k}")) for k, _ in opciones]
        if None in ap or None in ah:
            continue
        p_ap, p_ah = _sin_margen(ap), _sin_margen(ah)
        for i, (clave, nombre) in enumerate(opciones):
            salida.append({
                "mercado": mercado, "clave": clave,
                "opcion": nombre.format(local=local, visitante=visitante),
                "apertura": ap[i], "ahora": ah[i], "p_apertura": p_ap[i], "p_ahora": p_ah[i],
                "delta": p_ah[i] - p_ap[i],
            })
    return salida


def significant(row: dict, local: str = "Local", visitante: str = "Visitante",
                min_pts: float = VIGILAR_PTS) -> list[dict]:
    """Las opciones que se movieron al menos `min_pts`, de mayor a menor movimiento.
    En los mercados de dos opciones (goles, ambos anotan) los dos lados se mueven
    lo mismo al revés: se deja solo el que subió, para no repetir."""
    salida = []
    for m in moves(row, local, visitante):
        if abs(m["delta"]) < min_pts:
            continue
        if m["mercado"] != "1X2" and m["delta"] < 0:
            continue
        salida.append(dict(m, nivel=level(m["delta"])))
    return sorted(salida, key=lambda m: -abs(m["delta"]))


def action(delta: float, modelo: float | None, p_ahora: float) -> str:
    """Qué hacer con una opción que se movió (lectura del análisis histórico)."""
    if delta <= -VIGILAR_PTS:
        texto = ("El mercado se alejó: si ya apostaste esto, piensa en cubrir o cerrar; "
                 "no entres aunque la cuota se vea alta.")
    else:
        texto = ("El mercado la reforzó: si la tomaste antes, vas ganando a la cuota; "
                 "la de ahora ya es la justa, no la persigas.")
    if modelo is not None:
        if modelo >= p_ahora + ALERTA_PTS:
            texto += f" El modelo ve más ({modelo:.0f}%)."
        elif modelo <= p_ahora - ALERTA_PTS:
            texto += f" El modelo ve menos ({modelo:.0f}%)."
    return texto


# Cuota "quieta": no se alejó más de esto (pts de prob. sin margen) ni de la apertura ni en las
# últimas 24 h, con al menos QUIETA_HORAS de seguimiento.
QUIETA_PTS = 2.0
QUIETA_HORAS = 3
STAT_MARKETS = (
    ("Corners", (("corners_over", "Más de {linea} córners"), ("corners_under", "Menos de {linea} córners")), "corners_line"),
    ("Tarjetas", (("cards_over", "Más de {linea} tarjetas"), ("cards_under", "Menos de {linea} tarjetas")), "cards_line"),
)


def steady(row: dict, fotos: list[dict], local: str = "Local", visitante: str = "Visitante",
           ahora: datetime | None = None) -> list[dict]:
    """Opciones de `row` con la cuota quieta. `fotos`: filas guardadas de ese partido (el historial
    solo guarda cambios, así que la última anterior a la ventana de 24 h también cuenta). Mismo
    formato que moves(), más "linea" y "horas" de seguimiento."""
    ahora = ahora or datetime.now(timezone.utc)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    corte = (ahora - timedelta(hours=24)).strftime(fmt)
    fotos = sorted((f for f in fotos if str(f.get("fetched_at") or "")), key=lambda f: str(f["fetched_at"]))
    salida = []
    for mercado, opciones, col in [(m, o, None) for m, o in MARKETS] + list(STAT_MARKETS):
        # Córners y tarjetas se publican días después que el 1X2: cada mercado se sigue desde su primera foto.
        propias = [f for f in fotos if all(_cuota(f.get(f"co_{k}")) for k, _ in opciones)]
        if not propias:
            continue
        desde = datetime.strptime(str(propias[0]["fetched_at"])[:19] + "Z", fmt).replace(tzinfo=timezone.utc)
        horas = (ahora - desde).total_seconds() / 3600
        if horas < QUIETA_HORAS:
            continue
        dia = [f for f in propias if str(f["fetched_at"]) < corte][-1:] \
            + [f for f in propias if str(f["fetched_at"]) >= corte] + [row]
        linea = _cuota(row.get(col)) if col else None
        if col and (linea is None or any(_cuota(f.get(col)) != linea for f in dia)):
            continue  # la casa cambió de línea: no es la misma apuesta
        ap = [_cuota(row.get(f"open_{k}")) for k, _ in opciones]
        serie = [[_cuota(f.get(f"co_{k}")) for k, _ in opciones] for f in dia]
        if None in ap or None in serie[-1]:
            continue
        p_ap, ps = _sin_margen(ap), [_sin_margen(s) for s in serie]
        for i, (clave, nombre) in enumerate(opciones):
            v = [p[i] for p in ps]
            if max(v) - min(v) > QUIETA_PTS or abs(v[-1] - p_ap[i]) > QUIETA_PTS:
                continue
            salida.append({
                "mercado": mercado, "clave": clave, "linea": linea, "horas": horas,
                "opcion": nombre.format(local=local, visitante=visitante, linea=f"{linea:g}" if linea else ""),
                "apertura": ap[i], "ahora": serie[-1][i], "p_apertura": p_ap[i], "p_ahora": v[-1],
                "delta": v[-1] - p_ap[i],
            })
    return salida


# Medido el 26-dic-2026, con la fortaleza calculada solo con partidos anteriores:
# - Ganador, goles y ambos anotan (552 partidos): 21 casos, 48% real contra 51% que daba la cuota.
# - Córners (569) y tarjetas (459): 64 casos, 53.1% contra 53.2% (±6.4), ROI -6% ±11. Córners solos
#   +7.6 ±11.3 (20 casos) y tarjetas solas -3.5 ±7.7 (44): ninguno se distingue del azar.
STEADY_HELP = """**🔵 Quieta:** el modelo acierta en ese mercado más de lo que espera (fortaleza) y la cuota casi no se ha movido desde la
apertura. Es información, **no una señal para apostar**: en los partidos ya jugados, estas cuotas acertaron lo mismo que ya
decía la cuota (en córners y tarjetas, 53% contra 53% en 64 casos)."""


def short_action(delta: float, modelo: float | None, p_ahora: float) -> str:
    """action() en pocas palabras: las celdas de la tabla no parten el texto en líneas."""
    texto = "⛔ No entrar" if delta <= -VIGILAR_PTS else "✋ No perseguir"
    if modelo is not None and abs(modelo - p_ahora) >= ALERTA_PTS:
        texto += f" · modelo ve {'más' if modelo > p_ahora else 'menos'}"
    return texto


ACTION_HELP = """**⛔ No entrar:** el mercado se alejó. No entres aunque la cuota se vea alta; si ya la apostaste, piensa en cubrir o cerrar.

**✋ No perseguir:** el mercado la reforzó. La cuota de ahora ya es la justa; si la tomaste antes, vas ganando a la cuota."""


def minutes_to_kickoff(kickoff_utc: str, ahora: datetime | None = None) -> float | None:
    try:
        inicio = datetime.strptime(str(kickoff_utc)[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    ahora = ahora or datetime.now(timezone.utc)
    return (inicio - ahora).total_seconds() / 60


def needs_fresh(kickoffs_utc, ahora: datetime | None = None) -> bool:
    """True si algún partido empieza dentro de FRESCA_DESDE_MIN minutos."""
    for k in kickoffs_utc:
        m = minutes_to_kickoff(k, ahora)
        if m is not None and 0 < m <= FRESCA_DESDE_MIN:
            return True
    return False


def review_label(kickoff_utc: str, ahora: datetime | None = None) -> str:
    """Estado de la revisión de 30 min antes, para mostrar."""
    m = minutes_to_kickoff(kickoff_utc, ahora)
    if m is None:
        return ""
    if m <= 0:
        return "Ya empezó"
    if m <= REVISION_MIN:
        return f"⏰ Revisar ya · faltan {m:.0f} min"
    inicio = datetime.strptime(str(kickoff_utc)[:19], "%Y-%m-%dT%H:%M:%S")
    revision = inicio - timedelta(minutes=REVISION_MIN) - timedelta(hours=5)  # hora Colombia
    hoy_col = ((ahora or datetime.now(timezone.utc)) - timedelta(hours=5)).date()
    dia = "" if revision.date() == hoy_col else revision.strftime("%d/%m ")
    return f"Revisión {dia}{revision.strftime('%I:%M %p').lstrip('0').lower()}"
