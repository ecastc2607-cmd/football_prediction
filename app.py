"""
Dashboard de Streamlit: conecta en vivo con el pipeline (src/) para mostrar
predicciones reales de la jornada y la calibración histórica del proyecto.

Correr local:
    streamlit run app.py

Desplegado en Streamlit Community Cloud: configura FOOTBALL_DATA_API_KEY en
"Secrets" (no se sube el .env al repo).
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

from src import (config, half_backtest, my_bets, special_markets, national_teams, odds_api, odds_movement, reports,
                 same_day, scores365, season_store, tips_log)
from src.live_odds import record as record_live_odds
from src.competition_status import resolve_current_season_and_matchday
from src.fetch_football_data import FootballDataClient, fetch_competition
from src.goal_api_client import (
    GOAL_API_KEY,
    GoalApiClient,
    GoalApiRateLimited,
    clear_memo as goal_clear_memo,
    get_match_stats as goal_get_match_stats,
)
from src.highlightly_client import (
    HIGHLIGHTLY_API_KEY,
    HighlightlyRateLimited,
    get_match_stats as highlightly_get_match_stats,
)
from src.live_matches import adjusted_live_probabilities, get_live_matches
from src.live_snapshots import evaluate as evaluate_live_snapshots
from src.live_snapshots import record as record_live_snapshot
from src.market_anchor import anchored_prematch_xg
from src.match_stats_log import get_cached_stats, log_match_stats
from src.match_context import get_standings_map, rivalry_label
from src.match_tendencies import load_team_averages, pick_tendencies
from src.calibration import adjust_predictions
from src.matchday_predictions import matchday_predictions_df
from src.calibration import Calibrator
from src.parlay_backtest import backtest as parlay_backtest
from src.parlay_backtest import summary as parlay_summary
from src.parlay_builder import MIN_LEG_PROB
from src.parlay_builder import TIERS as PARLAY_TIERS
from src.parlay_builder import build_parlays, legs_from_candidates
from src.predict_matchday import LIVE_STATUSES, finished_fixtures
from src.tips_log import FINISHED_AFTER  # 150 min desde el inicio = partido terminado
from src.backtest_walkforward import SOURCE as BACKTEST_SOURCE
from src.support_leagues import ensure_support_leagues
from src.prediction_log import MARKETS
from src.timezones import BOGOTA_TZ, format_bogota, to_bogota
from src.value_tips import (GAP_STATE, LIVE_MODEL_WEIGHT, MAX_DAILY_EXPOSURE, MIN_MODEL_PROB, candidate_picks,
                             drop_redundant, market_strength, strength_marks, strength_values, team_form_columns,
                             evaluate, live_candidate_picks, special_candidates, totals_candidates)

st.set_page_config(page_title="Football Analytics · Jornada", page_icon="⚽", layout="wide")

# --- API key: variable de entorno / .env local, o st.secrets en Streamlit Cloud ---
API_KEY = os.getenv("FOOTBALL_DATA_API_KEY") or config.FOOTBALL_DATA_API_KEY
if not API_KEY and "FOOTBALL_DATA_API_KEY" in st.secrets:
    API_KEY = st.secrets["FOOTBALL_DATA_API_KEY"]

if not API_KEY:
    st.error(
        "Falta FOOTBALL_DATA_API_KEY. En local, ponla en el .env del proyecto. "
        "En Streamlit Cloud, agrégala en Settings → Secrets."
    )
    st.stop()

# Corners, faltas y tarjetas: Goal API es la fuente principal (1.000 peticiones/día
# gratis contra las 100 de Highlightly, y una sola petición por partido en vez de
# dos). Highlightly queda como respaldo automático. Ambas son opcionales: si faltan
# las dos, ese bloque simplemente no se muestra, sin error.
GOAL_KEY = os.getenv("GOAL_API_KEY") or GOAL_API_KEY
if not GOAL_KEY and "GOAL_API_KEY" in st.secrets:
    GOAL_KEY = st.secrets["GOAL_API_KEY"]

HIGHLIGHTLY_KEY = os.getenv("HIGHLIGHTLY_API_KEY") or HIGHLIGHTLY_API_KEY
if not HIGHLIGHTLY_KEY and "HIGHLIGHTLY_API_KEY" in st.secrets:
    HIGHLIGHTLY_KEY = st.secrets["HIGHLIGHTLY_API_KEY"]

STATS_KEY_PRESENT = bool(GOAL_KEY or HIGHLIGHTLY_KEY)

# Cuotas reales para "Tips" (The Odds API, plan gratis). Opcional: sin key, los
# Tips funcionan igual con la cuota escrita a mano.
ODDS_KEY = os.getenv("ODDS_API_KEY") or odds_api.ODDS_API_KEY
if not ODDS_KEY:
    # Opcional de verdad: en local sin secrets.toml, st.secrets lanza al solo
    # preguntar por una clave, y eso no debe tumbar la app entera.
    try:
        ODDS_KEY = st.secrets.get("ODDS_API_KEY", "")
    except Exception:
        ODDS_KEY = ""


def mantener_scroll(prefijo_clave: str, nonce) -> None:
    """Conserva el desplazamiento horizontal de una tabla (st.dataframe con
    key) cuando Streamlit la redibuja al abrir/cerrar columnas o detalles
    (pedido del usuario: no volver al inicio). Un script mínimo en la misma
    página guarda la posición en sessionStorage del navegador y la restaura
    en la tabla nueva. `nonce` cambia en cada clic para que el script se
    vuelva a ejecutar."""
    import streamlit.components.v1 as components

    components.html(f"""<script>
    (function() {{
      const doc = window.parent.document, mem = window.parent.sessionStorage;
      const clave = "scroll_{prefijo_clave}", fin = Date.now() + 4000;
      function vigilar() {{
        doc.querySelectorAll('[class*="st-key-{prefijo_clave}"] .dvn-scroller').forEach(function(s) {{
          if (!s.dataset.vigilado) {{
            s.dataset.vigilado = "1";
            const v = mem.getItem(clave);
            if (v) {{ s.scrollLeft = +v; }}
            s.addEventListener("scroll", function() {{ mem.setItem(clave, s.scrollLeft); }});
          }}
        }});
        if (Date.now() < fin) {{ setTimeout(vigilar, 150); }}
      }}
      vigilar();
    }})();
    </script><!-- {nonce} -->""", height=0)


def ayuda(texto: str, titulo: str = "ℹ️ Cómo leer esto") -> None:
    """Texto explicativo plegado (pedido del usuario, nov-2026): las vistas
    muestran primero los datos; la explicación se abre con un clic."""
    with st.expander(titulo, expanded=False):
        st.markdown(texto)


@st.cache_data(ttl=1800, show_spinner="Descargando datos de la competición...")
def load_competition(code: str, season: int) -> pd.DataFrame:
    # La Europa League no está en el plan gratis de football-data.org (verificado
    # contra su API y su tabla de cobertura), así que corre sobre Goal API en vez
    # de football-data.org — ver src/europa_league.py. Si esto falla, la excepción
    # sube tal cual y la queda contenida por el propio try/except de la pestaña
    # Jornada (por competición, no afecta a las otras 6).
    if code in config.GOAL_API_COMPETITIONS:
        return _load_goal_api_competition(code, season)
    # Temporada cerrada: sale del archivo versionado, sin consultar la API.
    cerrada = season_store.closed_path(code, season)
    if cerrada.exists():
        return pd.read_csv(cerrada)
    client = FootballDataClient(api_key=API_KEY)
    df = fetch_competition(client, code, season)
    season_store.save_if_closed(df, code, season)
    return df


@st.cache_data(ttl=3 * 3600, show_spinner="Descargando datos de la competición...")
def _load_goal_api_competition(code: str, season: int) -> pd.DataFrame:
    """Europa League y selecciones: 3 h de caché en vez de 30 min, porque Goal
    API da solo 1.000 peticiones/día para TODO (incluidos corners/faltas/tarjetas)
    — el "en vivo" usa su propia consulta aparte, así que esto no atrasa marcadores.

    Si la descarga falla (ej. cuota agotada) y hay una copia en disco, se usa
    esa con un aviso, en vez de dejar toda la jornada sin predicciones."""
    try:
        return config.goal_api_module(code).fetch_competition(season)
    except Exception as e:
        path = config.PROCESSED_DIR / f"matches_{code}_{season}.csv"
        if not path.exists():
            raise
        st.warning(
            f"⏳ {config.competition_name(code)}: no se pudo actualizar desde Goal API "
            f"({e}). Se muestran los últimos datos guardados."
        )
        return pd.read_csv(path)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_support_leagues(season: int) -> None:
    """Eredivisie/Primeira Liga para el respaldo doméstico de Europa League.
    Vienen versionadas en el repo; esto solo baja lo que falte o tenga más de
    una semana (como mucho una vez al día por el caché). Si falla, se sigue
    con lo guardado — nunca debe tumbar la jornada."""
    try:
        ensure_support_leagues(season, api_key=API_KEY)
    except Exception:
        pass


def _csv_sin_descanso(code: str, season: int) -> bool:
    path = config.matches_path(code, season)
    return path.exists() and "home_ht_goals" not in pd.read_csv(path, nrows=0).columns


def _prepare_competition(code: str, season: int, matchday: int | None = None) -> None:
    # Asegura que los datos de esta y la temporada anterior estén descargados.
    # Si la jornada que se mira ya terminó por completo en el archivo local, la
    # temporada en curso no se vuelve a pedir: nada de esa jornada cambia.
    if matchday is None or not season_store.jornada_finished_locally(code, season, matchday):
        load_competition(code, season)
    load_competition(code, season - 1)
    # Archivos bajados por una versión anterior del código (sin marcador al
    # descanso) siguen en disco mientras la caché de descarga está vigente tras
    # un deploy — pasó con Premier League (oct-2026): columnas por tiempo en "-"
    # hasta forzar la actualización. Se detecta y se vuelve a descargar solo.
    if any(_csv_sin_descanso(code, s) for s in (season, season - 1)):
        load_competition.clear()
        _load_goal_api_competition.clear()
        load_competition(code, season)
        load_competition(code, season - 1)
    if code in config.CUP_STYLE_COMPETITIONS:
        load_support_leagues(season)
    if code in config.STRENGTH_FROM:  # Copa BetPlay: las fuerzas salen de la Liga BetPlay
        _prepare_competition(config.strength_code(code), season)


@st.cache_data(ttl=1800, show_spinner="Calculando predicciones...")
def get_predictions(code: str, season: int, matchday: int) -> pd.DataFrame:
    _prepare_competition(code, season, matchday)
    # Favorito corregido en Nations League (calibration.FAV_RECAL_LEAGUES); el log guarda las crudas.
    return adjust_predictions(matchday_predictions_df(code, season, matchday, seasons_back=1))


@st.cache_data(ttl=300, show_spinner="Calculando predicciones...")
def get_predictions_con_jugados(code: str, season: int, matchday: int) -> pd.DataFrame:
    """Igual que get_predictions, pero también incluye los partidos ya en vivo
    o terminados de la jornada (get_predictions se queda solo con lo pendiente,
    a propósito, porque otros consumidores como log_predictions.py no deben
    mezclar partidos ya jugados). Usada por "Detalle por partido" para no
    hacer desaparecer un partido de la tabla apenas arranca o termina — TTL
    más corto porque el estado en vivo cambia rápido."""
    _prepare_competition(code, season, matchday)
    # Favorito corregido en Nations League (calibration.FAV_RECAL_LEAGUES); el log guarda las crudas.
    return adjust_predictions(matchday_predictions_df(code, season, matchday, seasons_back=1, include_played=True))


@st.cache_data(ttl=1800, show_spinner="Detectando jornada actual...")
def auto_status(code: str):
    if code in config.GOAL_API_COMPETITIONS:
        return config.goal_api_module(code).resolve_current_season_and_matchday()
    client = FootballDataClient(api_key=API_KEY)
    return resolve_current_season_and_matchday(client, code)


@st.cache_data(ttl=180, show_spinner="Buscando partidos en vivo...")
def load_live_matches(codes: tuple[str, ...]) -> pd.DataFrame:
    client = FootballDataClient(api_key=API_KEY)
    football_data_codes = [c for c in codes if c not in config.GOAL_API_COMPETITIONS]
    # Reutiliza el caché de 30 min de load_competition en vez de re-descargar
    # la liga si la vista principal ya la trajo hace un momento.
    live_df = get_live_matches(client, football_data_codes, ensure_data=load_competition)

    # Europa League y selecciones corren aparte, sobre Goal API (ver
    # src/europa_league.py y src/national_teams.py). Aisladas a propósito: si
    # una de las dos falla, se ignora y el resto sigue mostrando su "en vivo"
    # con total normalidad — nunca debe tumbar la pestaña.
    for goal_code in (c for c in codes if c in config.GOAL_API_COMPETITIONS):
        try:
            extra_live = config.goal_api_module(goal_code).get_live_matches(ensure_data=load_competition)
        except Exception:
            extra_live = pd.DataFrame()
        if not extra_live.empty:
            live_df = pd.concat([live_df, extra_live], ignore_index=True)

    return live_df


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def upcoming_kickoffs() -> dict:
    """{competición: [inicios UTC ISO de partidos por jugar o en juego]}.

    Para no consultar APIs cada vez que alguien abre/refresca la app:
      1. Primero los CSV de partidos ya descargados (0 consultas): traen el
         calendario completo de la temporada.
      2. Solo las competiciones SIN CSV (típico tras un reinicio de Streamlit
         Cloud): football-data.org con UNA consulta para todas las que falten;
         las europeas menores, selecciones y Colombia, 365scores (gratis).
    Caché de 6 h compartida por todas las sesiones: los horarios casi nunca
    cambian, y el filtro "en juego o por jugar" se aplica afuera, en
    nearest_competition, con la hora del momento."""
    hoy = datetime.now(timezone.utc).date()
    inicios: dict[str, list[str]] = {}
    faltan_fd = []
    for code in config.COMPETITIONS:
        locales = season_store.local_upcoming_kickoffs(code)
        if locales is not None:
            inicios[code] = locales
        elif code not in config.GOAL_API_COMPETITIONS:
            faltan_fd.append(code)
    if faltan_fd:
        try:
            datos = FootballDataClient(api_key=API_KEY)._get("/matches", {
                "dateFrom": hoy.isoformat(), "dateTo": (hoy + pd.Timedelta(days=9)).isoformat(),
                "competitions": ",".join(faltan_fd),
            })
            for m in datos.get("matches", []):
                if m.get("status") in ("SCHEDULED", "TIMED", *LIVE_STATUSES):
                    inicios.setdefault(m["competition"]["code"], []).append(m["utcDate"])
        except Exception:
            pass
    # Gratis y en una consulta. Goal API no conoce la Copa BetPlay: devolvía los partidos de TODAS
    # las ligas y la Copa quedaba por defecto aunque ya hubiera terminado.
    ids = {scores365.COMPETITION_IDS[c]: c for c in config.GOAL_API_COMPETITIONS
           if c not in inicios and c in scores365.COMPETITION_IDS}
    if ids:
        try:
            datos = scores365._get("/games/", {
                "competitions": ",".join(map(str, ids)), "startDate": f"{hoy:%d/%m/%Y}",
                "endDate": f"{hoy + pd.Timedelta(days=9):%d/%m/%Y}"}) or {}
            for g in datos.get("games", []):
                if g.get("competitionId") in ids and g.get("statusGroup") != 4:  # 4 = terminado
                    inicios.setdefault(ids[g["competitionId"]], []).append(scores365._utc(g["startTime"]))
        except Exception:
            pass
    return inicios


# Un partido que empezó hace menos de esto se considera EN CURSO (90' + descanso
# + añadido) y cuenta como el más próximo de todos (pedido del usuario).
IN_PLAY_WINDOW = pd.Timedelta(minutes=115)


def nearest_competition() -> str | None:
    """La competición con un partido en curso o, si no hay, la del próximo
    partido por empezar. Entre varias con partidos en curso, la del que empezó
    más recientemente (le queda más por jugar)."""
    ahora = pd.Timestamp.now(tz="UTC")
    mejor, mejor_clave = None, None
    for code, lista in upcoming_kickoffs().items():
        if code not in config.COMPETITIONS:
            continue
        inicios = [t for t in pd.to_datetime(pd.Series(lista), utc=True, errors="coerce")
                   if pd.notna(t) and t > ahora - IN_PLAY_WINDOW]
        if not inicios:
            continue
        en_curso = [t for t in inicios if t <= ahora]
        # En curso: (0, más reciente primero); por empezar: (1, el más cercano).
        clave = (0, -max(en_curso).value) if en_curso else (1, min(inicios).value)
        if mejor_clave is None or clave < mejor_clave:
            mejor, mejor_clave = code, clave
    return mejor


@st.cache_data(ttl=3600, show_spinner=False)
def load_live_evaluation() -> pd.DataFrame:
    return evaluate_live_snapshots()


@st.cache_data(ttl=600, show_spinner=False)
def load_day_fixtures(competition_code: str, date: str) -> list:
    """IDs de Goal API de TODOS los partidos de esa liga y fecha, en una sola
    petición. Se cachea aparte para que consultar 8 partidos en vivo de la misma
    liga cueste 1 + 8 peticiones y no 8 + 8."""
    if not GOAL_KEY:
        return []
    try:
        return GoalApiClient(api_key=GOAL_KEY).fixtures_by_date(date, competition_code)
    except GoalApiRateLimited:
        raise
    except Exception:
        return []


@st.cache_data(ttl=300, show_spinner=False)
def load_match_stats(home: str, away: str, date_iso: str, competition_code: str):
    """Goal API primero; si no devuelve nada, se intenta con Highlightly."""
    if GOAL_KEY:
        fixtures = load_day_fixtures(competition_code, date_iso[:10])
        stats = goal_get_match_stats(
            home, away, date_iso, competition_code, api_key=GOAL_KEY, fixtures=fixtures
        )
        if stats:
            return stats
    if HIGHLIGHTLY_KEY:
        return highlightly_get_match_stats(
            home, away, date_iso, competition_code, api_key=HIGHLIGHTLY_KEY
        )
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_standings(code: str, season: int) -> dict:
    if code in config.GOAL_API_COMPETITIONS:
        try:
            return config.goal_api_module(code).get_standings_map(season)
        except Exception:
            return {}  # la columna "Posiciones" ya sabe mostrar "-" si esto viene vacío
    client = FootballDataClient(api_key=API_KEY)
    return get_standings_map(client, code, season)


@st.cache_data(ttl=3 * 3600, show_spinner="Buscando amistosos internacionales...")
def load_friendlies() -> pd.DataFrame:
    # 3 h: son ~10 peticiones a Goal API por consulta (una por día de la
    # ventana), y esta pestaña se ejecuta en cada carga aunque nadie la mire.
    return national_teams.fetch_friendlies_window()


@st.cache_data(ttl=1800, show_spinner="Calculando predicciones de amistosos...")
def get_friendlies_predictions() -> pd.DataFrame:
    fixtures = load_friendlies()
    if fixtures.empty:
        return pd.DataFrame()
    season = national_teams.current_season()
    load_competition("NT", season)
    load_competition("NT", season - 1)
    strength = national_teams.team_strength_for_competition_safe([season, season - 1])
    return national_teams.predict_friendlies(fixtures, strength)


@st.cache_data(ttl=1800, show_spinner="Reuniendo los partidos del día en todas las competiciones...")
def load_day_predictions(fecha_iso: str) -> pd.DataFrame:
    """Predicciones de TODOS los partidos por jugar en `fecha_iso` (día de
    Colombia), de cualquier competición + amistosos. Mira la jornada actual y
    la siguiente de cada liga: un mismo día puede caer en el cierre de una y
    el arranque de la otra. Una competición que falle se salta sin afectar al resto."""
    frames = []
    for code in config.COMPETITIONS:
        try:
            estado = auto_status(code)
        except Exception:
            continue
        for md in (estado.matchday, estado.matchday + 1):
            try:
                df = get_predictions(code, int(estado.season), int(md))
            except Exception:
                continue
            if not df.empty:
                frames.append(df)
    try:
        amistosos = get_friendlies_predictions()
        if not amistosos.empty:
            frames.append(amistosos.assign(competition="AMI", competition_name="Amistoso internacional"))
    except Exception:
        pass
    if not frames and not fecha_iso:
        return pd.DataFrame()
    # Copas nacionales (dic-2026): Copa del Rey, FA Cup, EFL Cup, Coppa Italia,
    # DFB-Pokal y Coupe de France, con el modelo por categoría (src/cup_model.py).
    try:
        from src import cup_model
        copas = cup_model.day_predictions(fecha_iso)
        if not copas.empty:
            frames.append(copas)
    except Exception:
        pass
    if not frames:
        return pd.DataFrame()

    todo = pd.concat(frames, ignore_index=True)
    dia_local = todo["utc_date"].map(lambda d: to_bogota(d).date().isoformat() if to_bogota(d) else "")
    todo = todo[dia_local == fecha_iso]
    todo = todo[todo["status"].isin(["SCHEDULED", "TIMED"])]
    return todo.drop_duplicates(subset=["home_team", "away_team", "utc_date"]).sort_values("utc_date")


# Estadísticas previas de 365 (columna y detalle de la Jornada): del archivo
# que guarda la captura automática; los partidos que aún no estén, en vivo.
@st.cache_data(ttl=3 * 3600, show_spinner="Trayendo estadísticas de 365scores...")
def load_pregame_stats(code: str, partidos: tuple) -> tuple[dict, pd.DataFrame]:
    """`partidos`: ((home, away, utc_date, home_short, away_short), ...).
    Devuelve ({(home, away, utc_date): game_id de 365}, filas de pregame_stats)."""
    from src import pregame_stats
    if not partidos:
        return {}, pd.DataFrame()
    fechas = sorted(p[2] for p in partidos)
    desde = (pd.Timestamp(fechas[0]) - pd.Timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
    hasta = (pd.Timestamp(fechas[-1]) + pd.Timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        juegos = scores365.games(code, desde, hasta)
    except Exception:
        juegos = []
    eventos = [{"game_id": g["id"], "home_team": (g.get("homeCompetitor") or {}).get("name"),
                "away_team": (g.get("awayCompetitor") or {}).get("name"),
                "commence_time": scores365._utc(g.get("startTime"))} for g in juegos]
    ids = {}
    for home, away, fecha, h_s, a_s in partidos:
        ev = odds_api.find_event(eventos, home, away, fecha, h_s, a_s) if eventos else None
        ids[(home, away, fecha)] = int(ev["game_id"]) if ev else None
    guardadas = pregame_stats.load()
    tengo = set(pd.to_numeric(guardadas["game_id"], errors="coerce").dropna().astype(int)) if not guardadas.empty else set()
    nuevas = [pregame_stats.fetch(gid, code) for gid in ids.values() if gid is not None and gid not in tengo]
    partes = [x for x in [guardadas, *nuevas] if not x.empty]
    return ids, (pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(columns=pregame_stats.COLUMNS))


# Árbitro (columna informativa de la Jornada, src/referees.py). El designado se pide en
# vivo; su historial sale de los archivos de events_365.
@st.cache_data(ttl=3600, show_spinner=False)
def load_referees(ids: tuple) -> dict:
    """{game_id de 365: (id del árbitro, nombre)} de los partidos pedidos."""
    from concurrent.futures import ThreadPoolExecutor
    from src import referees
    with ThreadPoolExecutor(max_workers=5) as pool:
        return dict(zip(ids, pool.map(referees.fetch, ids)))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_referee_profiles() -> pd.DataFrame:
    from src import events365, referees
    return referees.profiles(events365.load_games(), events365.load_events(), referees.load())


# Líneas de BWIN de un partido (mercados especiales; Tips y vista Avanzada).
@st.cache_data(ttl=600, show_spinner=False)
def load_bwin_special_lines(code: str, home: str, away: str, utc_date: str):
    try:
        return special_markets.bwin_lines_for(code, home, away, utc_date)
    except Exception:
        return None


@st.cache_data(ttl=600, show_spinner="Consultando cuotas de las casas...")
def load_odds_table(code: str, desde_utc: str, hasta_utc: str, paid_fallback: bool = True) -> tuple:
    """(eventos, créditos_restantes, error). Pasa por el historial versionado
    (odds_api.get_odds_table): una ventana consultada hace menos de
    SNAPSHOT_MAX_AGE_HOURS no gasta créditos, ni siquiera tras un reinicio."""
    return odds_api.get_odds_table(code, desde_utc, hasta_utc, api_key=ODDS_KEY, paid_fallback=paid_fallback)


@st.cache_data(ttl=60, show_spinner=False)
def load_live_odds(codes: tuple) -> list:
    """Cuotas en vivo de 365scores (gratis): 1 consulta + 1 por partido en juego."""
    return scores365.live_rows(list(codes), odds_api.PRICE_KEYS)


def _pesos(v: float) -> str:
    """-6000 -> '-$6,000'."""
    return f"{'-' if round(v) < 0 else ''}${abs(round(v)):,.0f}"


def _md(texto: str) -> str:
    """Escapa el $ para st.markdown/st.success: dos $ seguidos se leen como fórmula."""
    return texto.replace("$", "\\$")


def _guardar_banca() -> None:
    """La banca queda en la dirección de la página: al recargar o guardar el marcador, sigue ahí."""
    st.query_params["banca"] = str(int(st.session_state["tips_banca"]))


def _guardar_forma() -> None:
    """Igual que la banca: la forma de armar el plan queda en la dirección de la página."""
    if st.session_state["tips_forma"]:
        st.query_params["forma"] = "sencillas"
    else:
        st.query_params.pop("forma", None)


@st.fragment
def _conteo_planes() -> None:
    """Ganadas, perdidas y plata de las dos formas de armar el plan, con lo ya guardado y resuelto.
    Clic en Ganadas o Perdidas = sus partidos (pedido del usuario, dic-2026)."""
    from src import bank_plan

    registro = tips_log.load()
    # Un renglón por boleto, sin pasar por reports.tips_tickets: con todo el historial tarda ~6 s por clic.
    boletos = registro.drop_duplicates("ticket_id")
    formas = (("Con dobles", bank_plan.PLAN_NAME), ("Sencillas con cuota menor de 2", bank_plan.SINGLES_NAME))
    filas = []
    for nombre, plan in formas:
        x = boletos[(boletos["plan"] == plan) & boletos["ticket_result"].isin(["ganada", "perdida"])]
        g, n = int((x["ticket_result"] == "ganada").sum()), len(x)
        plata = float(pd.to_numeric(x["ticket_profit"], errors="coerce").sum())
        filas.append({"Forma": nombre, "Ganadas": g, "Perdidas": n - g, "Diferencia": f"{2 * g - n:+d}",
                      "Plata": _pesos(plata), "Desde": str(x["fecha"].min()) if n else "sin resultados todavía"})
    st.markdown("**Cómo va cada forma**")
    evento = st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch", key="tips_conteo_sel",
                          on_select="rerun", selection_mode="single-cell")
    celdas = list(evento.selection.cells)
    if celdas and celdas[0][1] in ("Ganadas", "Perdidas") and int(celdas[0][0]) < len(formas):
        fila, columna = int(celdas[0][0]), celdas[0][1]
        nombre, plan = formas[fila]
        det = reports.plan_detail(registro, plan, "ganada" if columna == "Ganadas" else "perdida")
        st.markdown(f"**↳ {nombre} · {columna.lower()} ({filas[fila][columna]})**")
        if det.empty:
            st.caption("Todavía no hay ninguna.")
        else:
            # Como texto: vacío en el segundo partido de un doble (un número sin dato se ve "None").
            for col, texto in (("Cuota total", "{:.2f}".format), ("Apostado", _pesos), ("Plata", _pesos)):
                det[col] = [texto(v) if pd.notna(v) else "" for v in det[col]]
            st.dataframe(det, hide_index=True, width="stretch", column_config={
                "Fecha": st.column_config.Column("Fecha (Colombia)"),
                "Partido": st.column_config.Column(width=290),
                "Cuota": st.column_config.NumberColumn(format="%.2f"),
                "Cuota total": st.column_config.Column(help="La de la apuesta completa."),
                "Plata": st.column_config.Column(help="Lo que ganó o perdió la apuesta completa.")})
            if det["Boleto"].str.startswith("Doble").any():
                st.caption("Un doble ocupa dos renglones seguidos; su cuota total, lo apostado y su plata salen "
                           "solo en el primero.")
    else:
        st.caption("👆 Haz clic en un número de **Ganadas** o **Perdidas** para ver los partidos y la apuesta.")
    st.caption(_md(f"Con una banca de referencia de {_pesos(bank_plan.REFERENCE_BANK)}, no con la tuya. Los resultados se completan "
                   "al abrir Reportes. Con menos de 100 apuestas, casi todo es suerte."))


@st.cache_data(ttl=1800, show_spinner=False)
def _ligas_del_dia(desde: str, hasta: str) -> tuple:
    """Ligas del plan con partidos por jugar entre esas horas UTC."""
    from src import value_feed

    return tuple(sorted(value_feed.day_leagues(desde, hasta)))


def _opciones_con_ventaja(dia_iso: str, solo_colombia: bool, buscar: bool) -> tuple[list, str, str]:
    """(selecciones del día, hora de las cuotas, aviso). `buscar`: pide cuotas frescas a OddsPapi
    (3 consultas por cada 5 ligas); si no, usa lo último guardado, si todavía sirve."""
    from src import value_feed
    from src.value_tips import market_strength

    ini = datetime.combine(datetime.fromisoformat(dia_iso).date(), datetime.min.time(), tzinfo=BOGOTA_TZ)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    ahora = datetime.now(timezone.utc)
    desde = max(ini.astimezone(timezone.utc), ahora).strftime(fmt)
    hasta = (ini + pd.Timedelta(days=1)).astimezone(timezone.utc).strftime(fmt)
    aviso = ""
    if buscar:
        try:
            ligas = _ligas_del_dia(desde[:14] + "00:00Z", hasta)
        except Exception:
            ligas = ()
        if ligas:
            datos, aviso = value_feed.refresh(list(ligas), max_age_h=1.0)
        else:
            datos, aviso = value_feed.load(), "Ese día no hay partidos en las ligas que cubre el plan."
    else:
        datos = value_feed.load()
    d = datos[(datos["start_utc"] >= desde) & (datos["start_utc"] < hasta)] if not datos.empty else datos
    if d.empty:
        return [], "", aviso or ("Todavía no hay cuotas de las dos casas para comparar en los partidos de ese día." if buscar else "")
    vigentes = value_feed.fresh(d, ahora)
    if vigentes.empty:
        return [], "", aviso or (f"Las últimas cuotas guardadas son de {format_bogota(str(d['fetched_at'].max()))} y ya no sirven "
                                 "para saber si hay ventaja. Pulsa el botón para traer las de ahora.")
    tablas = {}
    for code in vigentes["competition"].unique() if not solo_colombia else ():  # casas de afuera
        try:
            tablas[code] = load_odds_table(code, ini.astimezone(timezone.utc).strftime(fmt), hasta, False)[0]
        except Exception:
            tablas[code] = []

    def otra_casa(r, clave):
        return value_feed.table_price(tablas, r, clave)

    op = value_feed.options(d, desde, hasta, None if solo_colombia else otra_casa, market_strength, ahora)
    return op, str(vigentes["fetched_at"].min()), aviso


@st.fragment
def _reemplazos(opciones: list, banca: float, sencillas: bool, hora: str) -> None:
    """Las apuestas del día y las que siguen, con una columna para escribir lo que paga tu casa: el plan se
    rehace con esas cuotas (pedido del usuario, 30-dic-2026: ninguna casa pagaba lo sugerido)."""
    from dataclasses import replace

    from src import bank_plan, value_feed

    lista = bank_plan.shortlist(opciones, sencillas)
    if not lista:
        return
    st.markdown("**¿Tu casa paga otra cosa?**")
    st.caption("Escribe en **Tu casa paga** la cuota que ves; sirve cualquier casa. Con esas cuotas te digo cuáles valen la pena "
               "y cuánto apostar. 🟢 ya paga lo suficiente en Rushbet o BWIN · 🟡 le falta poco. "
               "En cada color, de menor a mayor riesgo.")
    nombre = [value_feed.pick_label(o.market, o.pick, o.home, o.away) for o in lista]
    tabla = st.data_editor(pd.DataFrame({
        " ": ["🟢" if o.edge >= bank_plan.MIN_EDGE else "🟡" for o in lista],
        "Apuesta": nombre, "Partido": [f"{o.home} vs {o.away}" for o in lista],
        "Hora": [format_bogota(o.start_utc) for o in lista], "Gana": [f"{o.prob:.0%}" for o in lista],
        "Paga al menos": [o.min_odds for o in lista], "Tu casa paga": [""] * len(lista),
        "La mejor que vi": [f"{o.odds:.2f} {o.house}" for o in lista]}),
        hide_index=True, width="stretch", height=35 * (len(lista) + 1) + 3, disabled=[" ", "Apuesta", "Partido", "Hora", "Gana", "Paga al menos", "La mejor que vi"],
        key=f"tips_reemplazos_{hora}_{sencillas}", column_config={
            "Paga al menos": st.column_config.NumberColumn(format="%.2f", help="Por debajo de esta cuota no hay ventaja."),
            # Texto y no número: con el navegador en español, la celda numérica lee 1.72 como 172.
            "Tu casa paga": st.column_config.TextColumn(help="Con punto o con coma: 1.72 o 1,72.", max_chars=6)})
    cuotas = pd.to_numeric(tabla["Tu casa paga"].fillna("").astype(str).str.strip().str.replace(",", "."), errors="coerce")
    suyas = [replace(o, odds=float(q), house="tu casa", link="") for o, q in zip(lista, cuotas) if q > 1]
    if not suyas:
        return
    raras = [o for o in suyas if o.edge > value_feed.MAX_EDGE]
    if raras:
        st.warning("Revisa " + ", ".join(f"**{value_feed.pick_label(o.market, o.pick, o.home, o.away)}** ({o.odds:.2f})" for o in raras)
                   + ": paga demasiado para ser cierto. Puede ser otra línea u otro partido, y no la cuento.")
    apuestas = bank_plan.plan([o for o in suyas if o not in raras], banca, singles=sencillas)
    if not apuestas:
        st.info("**Ninguna de esas cuotas alcanza el mínimo.** Prueba otra de la lista; si ninguna llega, hoy no se apuesta."
                if not any(o.edge >= bank_plan.MIN_EDGE for o in suyas if o not in raras)
                else "Hay cuotas que alcanzan, pero con esta banca el monto queda por debajo del mínimo de la casa.")
        return
    st.dataframe(pd.DataFrame([{
        "Apuesta": " + ".join(value_feed.pick_label(l.market, l.pick, l.home, l.away) for l in b.legs),
        "Partido": " + ".join(f"{l.home} vs {l.away}" for l in b.legs), "Cuota": f"{b.odds:.2f}", "Apostar": _pesos(b.stake),
        "Recibes": _pesos(b.stake * b.odds), "Gana": f"{100 * b.prob:.0f} de cada 100", "Ventaja": f"{b.edge:+.1%}"}
        for b in apuestas]), hide_index=True, width="stretch")
    st.caption(_md(f"Total: {_pesos(sum(b.stake for b in apuestas))}. **Haz estas en lugar de las de arriba**, no además."
                   + ("" if sencillas else " Un doble solo sirve si las dos cuotas son de la misma casa.")))


def _pierna(partido: str, hora: str, pick: str, cuota: str, detalle: str) -> str:
    return f"**{pick}** · `{cuota}`  \n<small>{' · '.join(x for x in (partido, hora, detalle) if x)}</small>"


def render_bank_plan(apuestas: list, banca: float, hora: str, hay_ventaja: bool = False) -> None:
    """Cuánto apostar hoy y en qué: un número grande y una tarjeta por apuesta. `hay_ventaja`: había
    selecciones que valían la pena (para explicar por qué el plan sale en $0 con una banca muy chica)."""
    from src import bank_plan, value_feed

    r = bank_plan.outcomes(apuestas)
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Hoy apuesta en total", _pesos(r["total"]),
                  help=f"Es el {r['total'] / banca:.1%} de tu banca. El tope por día es {bank_plan.MAX_PER_DAY:.0%}.")
        c2.metric("Apuestas", len(apuestas))
        c3.metric("Si hoy fallan todas, te quedan", _pesos(banca - r["total"]))
    if not apuestas and hay_ventaja:
        minimo = bank_plan.MIN_STAKE / bank_plan.MAX_PER_BET
        st.warning(_md(f"Hay apuestas con ventaja, pero con esta banca el monto prudente queda por debajo del mínimo "
                       f"({_pesos(bank_plan.MIN_STAKE)}). El plan necesita una banca de al menos {_pesos(minimo)}."))
        return
    if not apuestas:
        st.info("**Hoy no apuestes.** Ninguna casa está pagando más del precio justo en los partidos del día. "
                "Guardar la banca también es parte del plan.")
        return
    if len(apuestas) > 1:
        st.caption("De menor a mayor riesgo: la primera es la que más veces acierta.")
    for i, (col, b) in enumerate(zip(st.columns(max(len(apuestas), 2)), apuestas), 1):
        with col.container(border=True):
            st.markdown(f"##### {i}. {b.kind} · gana {100 * b.prob:.0f} de cada 100")
            for l in b.legs:
                detalle = f"{l.house}, no menos de {l.min_odds:.2f}"
                if l.competition in config.PLAN_LEAGUES:
                    detalle = f"{config.competition_name(l.competition)} · {detalle}"
                if l.strength is not None and l.strength >= 5:
                    detalle += " · 🔵 fortaleza"
                st.markdown(_pierna(f"{l.home} vs {l.away}", format_bogota(l.start_utc),
                                    value_feed.pick_label(l.market, l.pick, l.home, l.away), f"{l.odds:.2f}", detalle),
                            unsafe_allow_html=True)
            st.markdown(_md(f"### Apuesta {_pesos(b.stake)}"))
            st.caption(_md(f"Cuota {b.odds:.2f} · recibes {_pesos(b.stake * b.odds)} si acierta · ventaja {b.edge:+.1%}"))
            for l in b.legs:
                if l.link:
                    st.link_button(f"Abrir {l.home} en {l.house} ↗", l.link, width="stretch")
    local = to_bogota(hora)
    st.caption((f"Cuotas de las {local.strftime('%H:%M')} del {local.strftime('%d/%m')}. " if local else "")
               + "Si tu casa ya paga menos del mínimo indicado, no hagas esa apuesta: la ventaja se fue.")


@st.cache_data(ttl=1800, show_spinner=False)
def load_plan_leagues_table(fecha_iso: str, _version: float):
    from src import plan_leagues
    return plan_leagues.day_table(fecha_iso)


def render_plan_leagues(fecha_iso: str) -> None:
    """Tabla de Tips parecida a la de la Jornada, solo con las ligas poco conocidas (pedido del usuario, dic-2026)."""
    from src import plan_leagues

    ruta = plan_leagues.STRENGTH_PATH
    try:
        with st.spinner("Armando la tabla de ligas poco conocidas..."):
            tabla, fuerza = load_plan_leagues_table(fecha_iso, ruta.stat().st_mtime if ruta.exists() else 0.0)
    except Exception as e:  # informativa: nunca debe tumbar Tips
        st.caption(f"No se pudo armar la tabla de ligas poco conocidas: {e}")
        return
    if tabla.empty:
        st.caption("No hay partidos por jugar de estas ligas en el día elegido.")
        return
    ligas = sorted(tabla["Liga"].unique())
    if len(ligas) > 1:
        elegidas = st.multiselect("Ligas", ligas, key="tips_ligas_menores", placeholder="Todas las ligas")
        if elegidas:
            tabla = tabla[tabla["Liga"].isin(elegidas)]
    tabla = tabla.assign(Fecha=tabla["utc_date"].map(format_bogota))
    # La Fuerza queda donde la trae day_table: tras las estadísticas y antes del marcador, como en la Jornada.
    orden = ["Partido", "Liga", "Fecha"]
    tabla = tabla[orden + [c for c in tabla.columns if c not in orden and c != "utc_date"]]
    colores = pd.DataFrame("", index=tabla.index, columns=tabla.columns)
    for col in fuerza.columns:
        colores[col] = fuerza.loc[tabla.index, col].map(lambda v: _diverging_cell_css(v, 25.0))
    st.dataframe(
        tabla.style.apply(lambda _: colores, axis=None).format({c: "{:.0f}%" for c in ("Over 2.5 %", "BTTS %")}, na_rep="-"),
        width="stretch", hide_index=True, key="tabla_ligas_menores",
        column_config={"Partido": st.column_config.Column(pinned=True),
                       "Fuerza (mayor → menor)": st.column_config.Column(
                           width="large", help="Mercados del partido, del más fuerte al más débil: puntos de acierto real − esperado "
                                               "(▲ fortaleza, ▼ debilidad)."),
                       "Últimos 10 partidos": st.column_config.Column(
                           # En píxeles: "large" (400) cortaba el texto desde los disparos a puerta.
                           width=530, help="Local/visitante, en sus últimos 10 partidos de esta liga. En %: Gan = partidos ganados, "
                                           "Amb = ambos marcaron, +2.5 = más de 2.5 goles, Inv = valla invicta. Promedio del equipo "
                                           "por partido: Puerta = disparos a puerta, Cor = corners, Tar = tarjetas."),
                       "⚠": st.column_config.Column(help="Alguno de los dos equipos tiene menos de "
                                                         f"{plan_leagues.MIN_TEAM_GAMES} partidos guardados en la liga.")})
    ayuda(titulo="ℹ️ Cómo leer esto · ligas poco conocidas", texto=_md(plan_leagues.HELP))


def live_refresh_button(key: str) -> None:
    """Botón para traer marcador, minuto y cuotas en vivo frescos. Limpia la
    caché ANTES de que la sección los cargue, en la misma ejecución del clic:
    sin st.rerun(), que devolvía la vista a la pestaña "Jornada"."""
    if st.button("🔄 Actualizar en vivo", key=key, help="Marcador, minuto y cuotas BWIN del momento"):
        load_live_matches.clear()
        load_live_odds.clear()


def live_data_time(cuotas: list) -> str:
    """Hora (Colombia) de la foto de cuotas en vivo que se está mostrando."""
    horas = [c.get("fetched_at") for c in cuotas or [] if c.get("fetched_at")]
    local = to_bogota(max(horas)) if horas else None
    return local.strftime("%H:%M:%S") if local else ""


@st.cache_data(ttl=60, show_spinner=False)
def load_live_stats(game_id: int, home_id, away_id) -> dict:
    """Estadísticas en vivo de 365scores (gratis): remates, xG real, corners,
    faltas, tarjetas. Reemplaza a Goal API en vivo, que costaba 2 de sus 1.000
    peticiones/día por partido cada 5 min y agotó la cuota (oct-2026)."""
    return scores365.live_stats(game_id, home_id, away_id)


@st.cache_data(ttl=1800, show_spinner=False, max_entries=2)
def load_prematch_rows(ids: tuple, mtime: float) -> dict:
    """{event_id de 365: última fila de cuotas guardada antes del inicio}."""
    h = pd.read_csv(odds_api.SNAPSHOT_PATH, low_memory=False)
    h = h[h["event_id"].isin(ids) & (h["fetched_at"] < h["commence_time"])].sort_values("fetched_at")
    return {r["event_id"]: r for r in h.drop_duplicates("event_id", keep="last").to_dict("records")}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_comeback_records() -> pd.DataFrame:
    from src import comebacks, odds_patterns
    return comebacks.team_records(odds_patterns.load())


def render_comeback_alerts(cuotas: list) -> None:
    """Alerta: un favorito va perdiendo, con la probabilidad de que remonte (src/comebacks.py)."""
    from src import comebacks

    previas = load_prematch_rows(tuple(sorted(str(c.get("event_id")) for c in cuotas)),
                                 odds_api.SNAPSHOT_PATH.stat().st_mtime) if cuotas else {}
    avisos = comebacks.alerts(cuotas, previas)
    if not avisos:
        st.caption("🔔 Favoritos perdiendo: ninguno ahora mismo.")
        return
    try:
        historial = load_comeback_records()
    except Exception:
        historial = pd.DataFrame()
    st.subheader("🔔 Favoritos que van perdiendo")
    for a in avisos:
        st.warning(f"**{a['equipo']}** (favorito, {a['p_previa']:.0%} antes del partido) pierde · {a['partido']} "
                   f"{a['marcador']} · min. {a['minuto']}'. De cada 10 casos así, gana ~{a['gana'] * 10:.0f} y "
                   f"no pierde ~{a['no_pierde'] * 10:.0f}.")
        st.dataframe(comebacks.table(a), hide_index=True, width="stretch")
        texto = comebacks.record_text(a["equipo"], historial)
        if texto:
            st.caption("📚 " + texto)
    ayuda(titulo="ℹ️ Cómo leer esto · favoritos que van perdiendo", texto=
        "**Historial**: cuántas veces remontó un favorito igual de fuerte, perdiendo por los mismos goles en ese "
        "minuto (907 partidos de las 5 grandes ligas). **BWIN**: lo que dice su cuota en vivo, sin margen. "
        "**Cuota mínima**: por debajo de ella, apostar pierde a la larga según el historial. "
        "'Paga más que el historial' **no es una señal probada**: puede ser que BWIN sepa algo que el historial no ve "
        "(una expulsión, un lesionado). En 128 partidos, apostarle al favorito la primera vez que iba perdiendo "
        "dio +11% (±21) a ganar y −5% (±8) a no perder: no se distingue del azar. "
        "**Si doblas** (tu apuesta más otras dos iguales) y no gana, pierdes el triple; pasó en 6 de cada 10."
    )


def live_event_state(row, cuotas: list):
    """(row, evento_365) con marcador y minuto REALES de 365scores cuando el
    partido aparece ahí (football-data no da el minuto: se estimaba desde la
    hora de inicio), y las estadísticas en vivo {equipo: {...}} o None."""
    evento = odds_api.find_event(cuotas, row.home_team, row.away_team, row.utc_date) if cuotas else None
    if not evento:
        return row, None, None
    row = row.copy()
    if evento.get("home_score") is not None and evento.get("away_score") is not None:
        row["home_goals"], row["away_goals"] = int(evento["home_score"]), int(evento["away_score"])
    if evento.get("game_minute") not in (None, "") and float(evento["game_minute"]) >= 0:
        row["minuto_estimado"] = int(float(evento["game_minute"]))
    stats = {}
    try:
        stats = load_live_stats(int(str(evento["event_id"]).split(":")[1]),
                                evento.get("home_id"), evento.get("away_id"))
    except Exception:
        stats = {}
    stats_vivo = {row.home_team: stats["home"], row.away_team: stats["away"]} if stats else None
    return row, evento, stats_vivo


def live_adjustment(row, stats_vivo: dict | None = None) -> tuple[dict | None, dict | None, dict | None]:
    """(ajuste, ancla, estadísticas) del 1X2/goles EN VIVO de un partido de
    load_live_matches — compartido por las pestañas "En vivo" y "Tips" para
    que ambas muestren exactamente la misma probabilidad. `stats_vivo` viene
    de live_event_state (365scores): acá ya no se consulta Goal API."""
    if pd.isna(row.get("pre_home_xg")) or pd.isna(row.get("pre_away_xg")):
        return None, None, stats_vivo
    # Base pre-partido anclada al mercado si hay cuotas previas guardadas
    # (sin gastar créditos); si no, la del modelo.
    base_l, base_v, ancla = anchored_prematch_xg(
        float(row.pre_home_xg), float(row.pre_away_xg), row.competition,
        row.home_team, row.away_team, row.utc_date,
    )
    ajuste = adjusted_live_probabilities(
        int(row.home_goals), int(row.away_goals), int(row.minuto_estimado),
        base_l, base_v, (stats_vivo or {}).get(row.home_team), (stats_vivo or {}).get(row.away_team),
    )
    return dict(ajuste, base_home_xg=base_l, base_away_xg=base_v), ancla, stats_vivo


def odds_window(df: pd.DataFrame) -> tuple[str, str]:
    """Ventana UTC de días completos que cubre los partidos de `df` — estable
    entre consultas, para que el historial reconozca la misma ventana."""
    inicio = pd.to_datetime(df["utc_date"], utc=True)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return inicio.min().floor("D").strftime(fmt), (inicio.max().floor("D") + pd.Timedelta(days=1)).strftime(fmt)


def make_odds_lookup(tables: dict, only_colombia: bool = True):
    """odds_lookup para build_parlays: cuota real de un pick a partir de las
    tablas {competición: eventos} ya traídas."""
    def lookup(row, clave):
        eventos = tables.get(row.get("competition"))
        if not eventos:
            return None
        evento = odds_api.find_event(eventos, row["home_team"], row["away_team"], row["utc_date"],
                                     row.get("home_team_short") or "", row.get("away_team_short") or "")
        return odds_api.row_price(evento, clave, only_colombia) if evento else None
    return lookup


def _con_precio_justo(combinadas: list, df: pd.DataFrame) -> list:
    """Agrega a cada selección su hora y, si está guardado, el precio justo de Pinnacle."""
    from src import value_feed

    justo = value_feed.fair_lookup(value_feed.fresh(value_feed.load()))
    filas = {(r.home_team, r.away_team): r for r in df.itertuples()}
    for l in (l for p in combinadas for l in p.legs):
        r = filas.get((l.home_team, l.away_team))
        if r is not None:
            l.start_utc = str(r.utc_date)
            # Córners y tarjetas: la cuota de 365scores casi nunca es la de BWIN, así que el valor sería falso.
            l.sharp_prob = None if l.market in value_feed.STATS else justo(r.competition, l.home_team, l.away_team, r.utc_date, l.market, l.pick)
    return combinadas


def parlays_with_real_odds(df: pd.DataFrame, only_colombia: bool = True,
                           paid_fallback: bool = True, extra_legs: dict | None = None) -> tuple[list, list[str]]:
    """Arma las combinadas, y solo para las competiciones que aparecen en ellas
    trae cuotas reales (2 créditos por competición, o 0 si están en el
    historial reciente) y las vuelve a armar ya con esas cuotas.
    Devuelve (combinadas, avisos)."""
    calibracion = load_calibrator()
    base = build_parlays(df, calibracion, extra_legs=extra_legs, strength_of=market_strength)
    if not base:
        return base, []
    comp_por_partido = {(r.home_team, r.away_team): r.competition for r in df.itertuples()}
    comps = {comp_por_partido.get((l.home_team, l.away_team)) for p in base for l in p.legs}
    tablas, avisos, restante = {}, [], None
    for code in sorted(c for c in comps if c in odds_api.SPORT_KEYS or c in scores365.CUP_COMPETITION_IDS):
        desde, hasta = odds_window(df[df["competition"] == code])
        eventos, rest, error = load_odds_table(code, desde, hasta, paid_fallback and bool(ODDS_KEY)
                                               and code not in scores365.CUP_COMPETITION_IDS)
        restante = rest if rest is not None else restante
        if error:
            avisos.append(f"{config.competition_name(code)}: {error}")
        else:
            tablas[code] = eventos
    if restante is not None:
        avisos.append(f"Créditos de The Odds API restantes este mes: {restante}")
    return _con_precio_justo(build_parlays(df, calibracion, make_odds_lookup(tablas, only_colombia), extra_legs=extra_legs,
                                           strength_of=market_strength), df), avisos


@st.cache_data(ttl=1800, show_spinner=False)
def load_tendency_averages(code: str) -> pd.DataFrame:
    """Promedios de corners/faltas/tarjetas por equipo, desde el log histórico
    (data/tracking/match_stats_log.csv). Se cachea 30 min porque el archivo
    solo crece cuando alguien mira "En vivo" o corre el backfill — no hace
    falta releerlo en cada interacción."""
    return load_team_averages(code)


def _render_stats_table(stats: dict) -> None:
    """Solo el dibujo de la tabla a partir de un dict de stats ya obtenido —
    sin tocar la API ni el log. Compartido por el camino "fresco" (API) y el
    camino "cacheado" (log persistente)."""
    # Solo las columnas que la fuente realmente entregó: Goal API trae
    # posesión y remates además de lo básico, Highlightly no siempre, y un
    # resultado cacheado antiguo puede no tener los campos "bonus".
    etiquetas = {
        "corners": "Corners", "faltas": "Faltas",
        "tarjetas_amarillas": "T. amarillas", "tarjetas_rojas": "T. rojas",
        "posesion": "Posesión %", "remates_a_puerta": "Remates a puerta",
    }
    stat_df = pd.DataFrame(stats).T
    columnas = [c for c in etiquetas if c in stat_df.columns and stat_df[c].notna().any()]
    st.dataframe(
        stat_df[columnas].rename(columns=etiquetas), width="stretch",
        # Fija el nombre del equipo (índice) para no perder la referencia al
        # revisar las demás columnas — se usa igual en "En vivo" y en
        # "Resultados ya jugados", que comparten esta misma función.
        column_config={"_index": st.column_config.Column(pinned=True)},
    )


def render_stats_block(home_team: str, away_team: str, utc_date: str, competition_code: str,
                        season: int = 0, matchday: int = 0) -> None:
    """Corners/faltas/tarjetas REALES de un partido EN VIVO: siempre pide el
    dato fresco al API (el marcador y las estadísticas cambian mientras se
    juega, así que cachear de más mostraría un dato viejo) — el único límite es
    el caché corto de 5 min de load_match_stats. De paso deja el resultado
    guardado en el log, así que retroalimenta el promedio que usan las
    tendencias de jornadas futuras (pick_tendencies) y, cuando el partido
    termine, sirve como caché permanente vía render_finished_stats_block.

    `season`/`matchday` quedan en 0 cuando no se conocen con certeza (esta
    pestaña mezcla varias competiciones a la vez), lo cual no afecta a
    team_averages (agrupa por equipo, no por jornada) ni a get_cached_stats
    (busca por fecha, no por season).
    """
    if not STATS_KEY_PRESENT:
        st.caption("Configura GOAL_API_KEY (o HIGHLIGHTLY_API_KEY) para ver corners/faltas/tarjetas.")
        return

    rate_limited = False
    try:
        stats = load_match_stats(home_team, away_team, utc_date, competition_code)
    except (GoalApiRateLimited, HighlightlyRateLimited) as e:
        stats, rate_limited = None, True
        st.warning(f"⏳ {e}")

    if stats:
        log_match_stats(competition_code, season, matchday, utc_date, home_team, away_team, stats)
        _render_stats_table(stats)
    elif not rate_limited:
        st.caption("Sin estadísticas disponibles todavía para este partido.")


def render_finished_stats_block(home_team: str, away_team: str, utc_date: str, competition_code: str,
                                 season: int, matchday: int) -> None:
    """Igual que render_stats_block, pero para un partido YA TERMINADO: el
    resultado y las estadísticas ya no cambian, así que primero se busca en el
    log persistente (data/tracking/match_stats_log.csv) y solo si NO está ahí
    se llama al API.

    Antes, "Resultados ya jugados" pedía el dato al API cada vez que se abría
    esa sección — un mismo partido consultado dos veces (por ejemplo, verlo una
    vez y volver más tarde) gastaba cuota dos veces, y eso agotó las 1.000
    peticiones/día de Goal API en un solo día de uso normal. Con esto, un
    partido consultado una vez no vuelve a tocar el API nunca más.
    """
    cached = get_cached_stats(competition_code, home_team, away_team, utc_date)
    if cached:
        st.caption("📦 Desde el histórico guardado — no gastó cuota de API.")
        _render_stats_table(cached)
        return
    render_stats_block(home_team, away_team, utc_date, competition_code, season, matchday)


@st.cache_data(ttl=1800, show_spinner="Armando combinadas...")
def load_parlays(code: str, season: int, matchday: int) -> list:
    df = get_predictions(code, season, matchday)
    return _con_precio_justo(build_parlays(df, load_calibrator(), strength_of=market_strength), df) if not df.empty else []


@st.cache_data(ttl=1800, show_spinner=False)
def load_calibrator() -> Calibrator:
    """Calibración por mercado ajustada con TODAS las predicciones ya resueltas
    — se actualiza sola a medida que el log crece."""
    return Calibrator.from_log(load_calibration_log(), half_backtest=half_backtest.load())


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_half_market_calibration() -> pd.DataFrame:
    """Acierto real vs prometido de los mercados de un solo tiempo, según el
    backtest guardado (data/tracking/half_markets_backtest.csv)."""
    bt = half_backtest.load()
    if bt.empty:
        return pd.DataFrame()
    tabla = half_backtest.leg_calibration(bt)
    return tabla.assign(Acierto=tabla["Acierto"] * 100, Prometido=tabla["Prometido"] * 100)


@st.cache_data(ttl=6 * 3600, show_spinner="Evaluando la estrategia en jornadas pasadas...")
def load_parlay_backtest() -> pd.DataFrame:
    return parlay_summary(parlay_backtest(load_calibration_log()))


_TIER_META = {
    "Alta probabilidad": ("🟢", "Gana aprox. 2 de cada 5 veces o más."),
    "Equilibrada": ("🟡", "Gana aprox. 1 de cada 3-4 veces."),
    "Cuota alta": ("🔴", "Gana aprox. 1 de cada 4-8 veces: paga más, falla la mayoría."),
}


def render_parlays(parlays: list, avisos: list[str] | None = None) -> None:
    """Sugerencias armadas como lo haría el usuario a mano: por porcentaje y fortaleza, con mercados
    distintos y sin repetir partidos. Una tarjeta por combinada."""
    from src.value_feed import pick_label

    ayuda(titulo="ℹ️ Cómo se arman estas combinadas", texto=(
        f"- Entra lo que el modelo ve con **{MIN_LEG_PROB:.0%} o más**, ya corregido con los resultados reales.\n"
        "- Se descartan los mercados 🔴 **débiles** en esa liga: son los que peor les ha ido a los tips.\n"
        "- Se ordenan por **porcentaje + fortaleza** y se prefieren mercados distintos.\n"
        "- **Cada partido sale en una sola combinada:** si falla, no se caen varias.\n"
        "- **A la larga** compara lo que paga la casa con el precio justo de Pinnacle. Si es negativo, ese es el costo "
        "promedio de jugarla aunque el modelo la vea bien. Las que sí tienen ventaja están en el plan de banca de Tips."))
    for aviso in avisos or []:
        st.caption(f"ℹ️ {aviso}")
    if not parlays:
        st.info("No hay combinadas para sugerir: faltan al menos 2 partidos con picks fuertes.")
    else:
        for col, p in zip(st.columns(max(len(parlays), 2)), parlays):
            with col.container(border=True):
                st.markdown(f"##### {_TIER_META[p.risk][0]} {p.risk} · cuota {p.estimated_odds:.2f}"
                            + ("" if p.all_real_odds else " (estimada)"))
                for l in p.legs:
                    pick = {"+": "Más de ", "-": "Menos de "}.get(l.pick[:1], l.pick[:1]) + l.pick[1:]
                    detalle = f"{l.probability:.0%}" + (f" · 🔵 fortaleza {l.strength:+.0f}" if (l.strength or 0) >= 5 else "")
                    texto = (pick if l.market == "Goles" else pick_label(l.market, pick, *l.match.split(" vs ", 1))
                             if l.market in ("Resultado", "Doble oportunidad", "Ambos anotan") else f"{l.market}: {pick}")
                    st.markdown(_pierna(l.match, format_bogota(l.start_utc) if l.start_utc else "", texto,
                                        f"{l.payout_odds:.2f}", detalle), unsafe_allow_html=True)
                st.markdown(f"**Acierta {100 * p.combined_probability:.0f} de cada 100** según el modelo")
                v = p.real_value
                st.caption("Sin precio de Pinnacle para comparar: ventaja sin confirmar." if v is None else
                           f"A la larga: {v:+.1%} por peso apostado" + (" ✅" if v > 0 else " (la casa paga menos de lo justo)"))

    with st.expander("📈 ¿Cómo le habría ido a esta estrategia en jornadas ya jugadas?"):
        try:
            resumen = load_parlay_backtest()
        except Exception as e:
            resumen = pd.DataFrame()
            st.caption(f"No se pudo calcular ({e}).")
        if resumen.empty:
            st.caption("Todavía no hay jornadas resueltas suficientes.")
        else:
            st.dataframe(
                resumen, width="stretch", hide_index=True,
                column_config={
                    "Acierto real": st.column_config.NumberColumn(format="percent"),
                    "Prob. prometida": st.column_config.NumberColumn(format="percent"),
                    "Retorno por $1": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            st.caption(
                "Cada jornada resuelta se armó con una calibración ajustada SIN esa jornada (no ve su "
                "propio resultado). 'Retorno por $1' usa la cuota estimada en casa: por debajo de 1.00 "
                "se habría perdido plata. Muestra todavía chica: tómalo como tendencia, no como promesa."
            )


@st.cache_data(ttl=1800)
def load_calibration_log() -> pd.DataFrame:
    path = config.ROOT_DIR / "data" / "tracking" / "predictions_log.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _to_bool_series(s: pd.Series) -> pd.Series:
    """'True'/'False' (como quedan tras pasar por CSV) -> booleano real, NaN
    para lo que no se pudo resolver en ese mercado (no cuenta ni como acierto
    ni como fallo — ver STAT_MARKETS en prediction_log.py)."""
    texto = s.astype(str).str.strip().str.lower()
    return texto.map({"true": True, "false": False})


# --- Sidebar ---
st.sidebar.title("⚽ Football Analytics")
st.sidebar.caption("Modelo de Poisson sobre datos reales de football-data.org")

# Por defecto, la competición con el partido más próximo que aún no empezó. Se
# decide UNA vez por sesión (al abrir/refrescar el navegador): recalcularlo en
# cada interacción le cambiaría la liga al usuario apenas arranque un partido.
if "_comp_por_defecto" not in st.session_state:
    try:
        st.session_state["_comp_por_defecto"] = nearest_competition() or "PL"
    except Exception:
        st.session_state["_comp_por_defecto"] = "PL"
_opciones_comp = list(config.COMPETITIONS.keys())
comp_code = st.sidebar.selectbox(
    "Competición",
    options=_opciones_comp,
    index=_opciones_comp.index(st.session_state["_comp_por_defecto"]),
    format_func=lambda c: config.COMPETITIONS[c],
)

# Temporada/jornada se auto-detectan al cambiar de competición (football-data.org
# ya calcula cuál está en curso); el usuario puede seguir ajustándolas a mano.
if st.session_state.get("_last_comp") != comp_code:
    try:
        # Dentro de la barra lateral: el spinner de auto_status (solo corre la
        # primera vez o al cambiar de liga) dejaba un elemento ANTES de las
        # pestañas en el área principal; en la ejecución siguiente ya no estaba,
        # las pestañas cambiaban de posición y Streamlit las volvía a dibujar en
        # "Jornada" (el primer clic en Reportes > Mis apuestas devolvía a Jornada).
        with st.sidebar:
            status = auto_status(comp_code)
        st.session_state["season_input"] = status.season
        st.session_state["matchday_input"] = status.matchday
        st.session_state["_status_reason"] = status.reason
    except Exception as e:
        # Nunca debe tumbar TODA la app (las dos pestañas, las 7 competiciones):
        # si la auto-detección falla (ej. un timeout puntual de la API), se cae a
        # un valor por defecto razonable y se avisa, en vez de dejar todo en blanco.
        st.session_state.setdefault("season_input", datetime.now(timezone.utc).year)
        st.session_state.setdefault("matchday_input", 1)
        st.session_state["_status_reason"] = (
            f"No se pudo detectar la jornada automáticamente ({e}). Ajusta temporada/jornada a mano."
        )
    st.session_state["_last_comp"] = comp_code

season = st.sidebar.number_input("Temporada (año de inicio)", step=1, key="season_input")
matchday = st.sidebar.number_input("Jornada", min_value=1, step=1, key="matchday_input")
st.sidebar.caption(f"🎯 {st.session_state.get('_status_reason', '')}")

if st.sidebar.button("🔄 Forzar actualización de datos"):
    load_competition.clear()
    _load_goal_api_competition.clear()
    goal_clear_memo()
    get_predictions.clear()
    get_predictions_con_jugados.clear()
    auto_status.clear()
    load_live_matches.clear()
    load_tendency_averages.clear()
    load_parlays.clear()
    load_calibrator.clear()
    load_friendlies.clear()
    get_friendlies_predictions.clear()
    st.rerun()

st.sidebar.divider()
st.sidebar.caption(
    "Los equipos marcados de baja confianza tienen muy pocos partidos propios en "
    "los datos cargados (casi siempre recién ascendidos): el modelo se apoya "
    "sobre todo en el promedio de liga para ellos."
)

# Colores (guía de visualización del proyecto): azul = acierto real /
# fortaleza, naranja = lo esperado por el modelo, rojo = debilidad, gris neutro
# en el punto medio de la escala divergente.
COLOR_REAL, COLOR_ESPERADO = "#3987e5", "#eb6834"
COLOR_FUERTE, COLOR_NEUTRO, COLOR_DEBIL = "#3987e5", "#8a8a86", "#e66767"


_FUERZA_CORTO = {"1X2": "1X2", "over_2_5": "Goles", "btts": "Ambos anotan", "Especial (Avanzada)": "Especial"}


@st.cache_data(ttl=1800, show_spinner=False)
def _strength_sources(_mtime_pred: float, _mtime_bt: float):
    """Tablas de fuerza de Reportes (predicciones del modelo) y backtest de
    mercados especiales, cacheadas por fecha de los archivos."""
    log = load_calibration_log()
    largo = reports.predictions_long(log, include_backtest=True) if not log.empty else pd.DataFrame()
    liga, equipo = reports.strength_tables(largo)
    return liga, equipo, special_markets.load_backtest()


def _special_strength(bt: pd.DataFrame, comp: str, filtro) -> float | None:
    """Fuerza (acierto − esperado, encogida) de unos picks del backtest especial en la liga."""
    if bt.empty:
        return None
    d = bt[(bt["competition"] == comp) & filtro(bt)].dropna(subset=["gano"])
    if d.empty:
        return None
    return 100 * (d["gano"].mean() - d["prob"].mean()) * len(d) / (len(d) + reports.STRENGTH_PRIOR)


@st.cache_data(ttl=120, show_spinner=False)
def load_odds_movement_table(code: str, desde_utc: str, hasta_utc: str, fresca: bool) -> list:
    """Cuotas BWIN (365scores) de la ventana, con su apertura. Cerca del inicio
    (`fresca`) se piden de nuevo cada pocos minutos: revisión de 30 min antes."""
    eventos, _, _ = odds_api.get_odds_table(
        code, desde_utc, hasta_utc, paid_fallback=False,
        max_age_minutes=odds_movement.FRESCA_MAX_AGE_MIN if fresca else None)
    return eventos or []


@st.cache_data(ttl=1800, show_spinner=False, max_entries=4)
def load_odds_photos(code: str, mtime: float) -> dict:
    """{event_id: fotos guardadas} de los partidos por jugar de una liga (cacheado por fecha del archivo)."""
    h = pd.read_csv(odds_api.SNAPSHOT_PATH, low_memory=False)
    h = h[(h["competition"] == code) & (h["source"] == scores365.SOURCE)
          & (h["commence_time"] >= datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))]
    return {k: g.to_dict("records") for k, g in h.groupby("event_id")}


@st.cache_data(ttl=1800, show_spinner=False, max_entries=4)
def load_last_photos(code: str, _mtime: float) -> list:
    """Última cuota BWIN guardada antes del inicio de cada partido de la liga."""
    from src import top_score
    return top_score.last_photos(code)


def _marcadores_top(show: pd.DataFrame, comp: str) -> list[tuple[str, float, bool]]:
    """Marcador top de cada partido: con la cuota de ahora si está por jugar, con la última de antes
    del inicio si ya empezó, y con el modelo si no hay cuota (src/top_score.py)."""
    from src import top_score

    pend = show[show["_estado"] == "pendiente"]
    actuales = []
    if comp in scores365.COMPETITION_IDS and not pend.empty:
        try:  # misma consulta (y misma caché) que la alerta de movimiento de cuotas
            actuales = load_odds_movement_table(comp, *odds_window(pend), odds_movement.needs_fresh(pend["utc_date"]))
        except Exception:
            actuales = []
    ruta = odds_api.SNAPSHOT_PATH
    fotos = load_last_photos(comp, ruta.stat().st_mtime if ruta.exists() else 0.0)
    eventos = []
    for x, estado in zip(show.itertuples(), show["_estado"]):  # itertuples cambia los nombres con "_"
        datos = (x.home_team, x.away_team, x.utc_date, x.home_team_short or "", x.away_team_short or "")
        ev = odds_api.find_event(actuales, *datos) if estado == "pendiente" else None
        # Ida y vuelta: la foto tiene que ser de este partido, no de otro cruce de los mismos equipos.
        del_dia = [e for e in fotos if abs((pd.Timestamp(e["commence_time"]) - pd.Timestamp(x.utc_date)).days) <= 1]
        eventos.append(ev or odds_api.find_event(del_dia, *datos))
    return top_score.top_scores(show["home_xg"], show["away_xg"], eventos)


def _cuotas_quietas(ev: dict, pred: dict, comp: str) -> list[dict]:
    """Opciones que elige el modelo, en un mercado con fortaleza (la misma de la tabla de Jornada; en
    córners y tarjetas, la de esa línea) y con la cuota quieta (odds_movement.steady)."""
    from src.value_tips import STRENGTH_MARK_MIN, market_strength

    mtime = odds_api.SNAPSHOT_PATH.stat().st_mtime
    quietas = odds_movement.steady(ev, load_odds_photos(comp, mtime).get(ev.get("event_id"), []),
                                   pred["home_team_short"], pred["away_team_short"])
    if not quietas:
        return []
    rutas = (config.ROOT_DIR / "data" / "tracking" / "predictions_log.csv", special_markets.BACKTEST_PATH)
    liga, equipo, _ = _strength_sources(*(r.stat().st_mtime if r.exists() else 0 for r in rutas))
    base = config.strength_code(comp)
    salida = []
    for m in quietas:
        if m["linea"]:
            m["modelo"] = None
            fuerza = market_strength(comp, m["mercado"], m["clave"],
                                     f"{'Más' if m['clave'].endswith('over') else 'Menos'} de {m['linea']:g}")
        else:
            probs = {k: odds_movement.MODEL_PROB[k](pred) for k, _ in dict((n, o) for n, o in odds_movement.MARKETS)[m["mercado"]]}
            m["modelo"] = probs[m["clave"]]
            if m["modelo"] is None or m["modelo"] < max(p or 0 for p in probs.values()):
                continue  # la fortaleza es de lo que el modelo elige, no del lado contrario
            nombre = {"1X2": "Resultado (1X2)", "Goles": "Goles +/-2.5"}.get(m["mercado"], m["mercado"])
            fuerza = reports.match_strength(liga, equipo, base, pred["home_team"], pred["away_team"], nombre)[0]
        if fuerza is not None and fuerza >= STRENGTH_MARK_MIN:
            salida.append(dict(m, fuerza=fuerza))
    return salida


def _alertas_cuotas(df: pd.DataFrame, comp: str) -> None:
    """Alerta de la Jornada: cambio significativo de la cuota BWIN entre su
    apertura y ahora, con la revisión de 30 min antes del inicio para actuar
    antes del cierre del mercado (umbrales y lectura en src/odds_movement.py)."""
    if comp not in scores365.COMPETITION_IDS or df.empty:
        return
    pend = df[df["utc_date"].map(lambda k: (odds_movement.minutes_to_kickoff(k) or -1) > 0)]
    if pend.empty:
        return

    def _render():
        fresca = odds_movement.needs_fresh(pend["utc_date"])
        desde, hasta = odds_window(pend)
        try:
            eventos = load_odds_movement_table(comp, desde, hasta, fresca)
        except Exception:
            eventos = []
        st.subheader("🚨 Movimiento de cuotas BWIN · apertura → ahora")
        if not eventos:
            st.caption("BWIN todavía no tiene cuotas para estos partidos.")
            return
        filas, quietas, hora_cuota = [], [], None
        for pred in pend.to_dict("records"):
            ev = odds_api.find_event(eventos, pred["home_team"], pred["away_team"], pred["utc_date"],
                                     pred.get("home_team_short") or "", pred.get("away_team_short") or "")
            if not ev:
                continue
            hora_cuota = max(hora_cuota or "", str(ev.get("fetched_at") or ""))
            partido = f"{pred['home_team_short']} vs {pred['away_team_short']}"
            faltan = odds_movement.minutes_to_kickoff(pred["utc_date"])
            for m in _cuotas_quietas(ev, pred, comp):
                quietas.append({
                    "Partido": partido, "Opción": m["opcion"], "Qué hacer": f"🔵 Quieta · fortaleza {m['fuerza']:+.0f}",
                    "Cambio": f"{m['delta']:+.1f} pts", "Cuota": f"{m['apertura']:.2f} → {m['ahora']:.2f}",
                    "Prob.": f"{m['p_apertura']:.0f}% → {m['p_ahora']:.0f}%",
                    "Modelo": f"{m['modelo']:.0f}%" if m["modelo"] is not None else "-",
                    "Revisión": odds_movement.review_label(pred["utc_date"]).replace("Revisión ", ""),
                })
            for m in odds_movement.significant(ev, pred["home_team_short"], pred["away_team_short"]):
                modelo = odds_movement.MODEL_PROB[m["clave"]](pred)
                accion = odds_movement.action(m["delta"], modelo, m["p_ahora"])
                emoji = "🔴" if m["nivel"] == "alerta" else "🟡"
                filas.append({
                    "Partido": partido, "Opción": m["opcion"],
                    "Qué hacer": odds_movement.short_action(m["delta"], modelo, m["p_ahora"]),
                    "Cambio": f"{emoji} {m['delta']:+.1f} pts", "Cuota": f"{m['apertura']:.2f} → {m['ahora']:.2f}",
                    "Prob.": f"{m['p_apertura']:.0f}% → {m['p_ahora']:.0f}%",
                    "Modelo": f"{modelo:.0f}%" if modelo is not None else "-",
                    "Revisión": odds_movement.review_label(pred["utc_date"]).replace("Revisión ", ""),
                })
                if m["nivel"] != "alerta":
                    continue
                texto = (f"**{partido}** · {m['opcion']}: {m['apertura']:.2f} → {m['ahora']:.2f} "
                         f"({m['p_apertura']:.0f}% → {m['p_ahora']:.0f}%, {m['delta']:+.1f} pts). {accion}")
                if faltan is not None and faltan <= odds_movement.REVISION_MIN:
                    st.error(f"⏰ Revisión de 30 min · empieza en {faltan:.0f} min — {texto}")
                else:
                    st.warning(f"{odds_movement.review_label(pred['utc_date'])} — {texto}")
        if not filas:
            st.success(f"Sin cambios de {odds_movement.VIGILAR_PTS:.0f} pts o más entre la apertura y ahora.")
        if filas or quietas:
            st.dataframe(pd.DataFrame(filas + quietas), hide_index=True, use_container_width=True)
        if filas:
            st.markdown(odds_movement.ACTION_HELP)
        if quietas:
            st.markdown(odds_movement.STEADY_HELP)
        else:
            st.caption("🔵 Ninguna cuota quieta con fortaleza por ahora en estos partidos.")
        if hora_cuota:
            st.caption(f"Cuotas BWIN de {format_bogota(hora_cuota)} (hora Colombia).")
        st.caption(
            "Cambio = probabilidad sin margen de BWIN entre su cuota de apertura y la de ahora. "
            f"🔴 {odds_movement.ALERTA_PTS:.0f} pts o más (~1 de cada 4 partidos), "
            f"🟡 entre {odds_movement.VIGILAR_PTS:.0f} y {odds_movement.ALERTA_PTS:.0f}. En 688 partidos de BWIN la cuota "
            "de cierre acertó mejor que la de apertura: el lado que se reforzó 8 pts o más ganó 56% (la apertura "
            "le daba 46%) y el que se debilitó ganó 37% (le daba 51%), con ROI de −16% incluso a la cuota de "
            "cierre. "
            f"Desde {odds_movement.FRESCA_DESDE_MIN} min antes del inicio la cuota se pide fresca cada pocos minutos "
            "y esta sección se actualiza sola; a los 30 min ya pasó el 82% del movimiento de BWIN, así que es el "
            "momento de actuar antes del cierre.")

    cerca = odds_movement.needs_fresh(pend["utc_date"])
    st.fragment(_render, run_every=120 if cerca else None)()


def _jornada_strength(show: pd.DataFrame, comp: str) -> pd.DataFrame:
    """Fuerza por celda de la tabla Jornada: una columna por mercado mostrado."""
    comp = config.strength_code(comp)  # Copa BetPlay: la fuerza de la Liga BetPlay
    ruta_pred = config.ROOT_DIR / "data" / "tracking" / "predictions_log.csv"
    ruta_bt = special_markets.BACKTEST_PATH
    liga, equipo, bt = _strength_sources(ruta_pred.stat().st_mtime if ruta_pred.exists() else 0,
                                         ruta_bt.stat().st_mtime if ruta_bt.exists() else 0)
    mercados = {"1X2": "Resultado (1X2)", "over_2_5": "Goles +/-2.5", "btts": "Ambos anotan"}
    for c in show.columns:
        for nombre in ("Corners", "Faltas", "Tarjetas"):
            if c.startswith(nombre + " ("):
                mercados[c] = nombre
    salida = pd.DataFrame(index=show.index)
    for col, merc in mercados.items():
        if col in show.columns:
            salida[col] = [reports.match_strength(liga, equipo, comp, r.home_team, r.away_team, merc)[0]
                           for r in show.itertuples()]
    # Fueras de juego / tiros al arco: picks del modelo (el lado más probable) en esa liga.
    for nombre in ("Fueras de juego", "Tiros al arco", "Disparos totales"):
        if nombre in show.columns:
            pref = "Remates totales" if nombre == "Disparos totales" else nombre
            v = _special_strength(bt, comp, lambda d, n=pref: d["mercado"].str.startswith(n + ":") & (d["prob"] >= 0.5))
            salida[nombre] = [v if show.at[i, nombre] != "Sin datos" else None for i in show.index]
    if "_especial_mercado" in show.columns:
        salida["Especial (Avanzada)"] = [
            _special_strength(bt, comp, lambda d, m=m: (d["mercado"] == m) & (d["prob"] >= special_markets.min_prob_for(m)))
            if isinstance(m, str) else None for m in show["_especial_mercado"]]
    return salida.astype(float)


def _hex_mix(a: str, b: str, t: float) -> str:
    """Color entre a y b (t de 0 a 1), en hex."""
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def _diverging_cell_css(diferencia, tope: float) -> str:
    """Fondo de una celda del mapa: rojo (debilidad) - gris - azul (fortaleza)."""
    if pd.isna(diferencia):
        return ""
    t = max(-1.0, min(1.0, float(diferencia) / tope))
    fondo = _hex_mix(COLOR_NEUTRO, COLOR_FUERTE if t > 0 else COLOR_DEBIL, abs(t))
    return f"background-color: {fondo}; color: #ffffff; text-align: center"


FUERZA_TIPS_AYUDA = (
    "Cuánto acierta este mercado en esta liga POR ENCIMA de lo que saldría sin modelo (puntos). "
    "🔵 Fortaleza ≥ +5 · ⚪ Neutral · 🔴 Débil ≤ −5. Corners, faltas y tarjetas se miden contra la frecuencia "
    "real de la línea en la liga (antes se comparaban contra 50% y salían 'fuertes' en casi todas por sesgo).")
ALERTA_365_AYUDA = (
    "Aviso cuando las cifras de 365scores (últimos partidos de cada equipo, todas las competiciones) "
    "contradicen el pick: el equipo del pick gana 20+ pts menos de sus partidos que el rival (30 en doble "
    "oportunidad, 40 en hándicap positivo); goles o ambos marcan muy lejos de lo que pide el pick; o la suma "
    "de promedios de corners / tarjetas / tiros al arco del otro lado de la línea; en 'Más tarjetas' / 'Más "
    "corners' / 'Más tiros al arco', el equipo del pick promedia 0.3+ tarjetas / 1+ corner / 1+ tiro al arco "
    "menos que el rival. No cambia el estado: "
    "revisa el partido antes de apostar.")
FORMA_TIPS_AYUDA = (
    "En cuántos de los últimos 10 partidos del equipo (cualquier competición con datos) se dio lo que pide "
    "el pick. Si el pick es de UN equipo (resultado, hándicap, tiros al arco por equipo), al otro se le "
    "cuenta lo que lograron SUS rivales: p. ej. 'Arsenal +1.5' → en el visitante, en cuántos de sus "
    "partidos el rival no perdió por 2 o más. '–' = sin historial suficiente o mercado que no se mide así "
    "(1er tiempo, primer gol).")

tab_jornada, tab_vivo, tab_amistosos, tab_tips, tab_reportes, tab_cuotas, tab_analizador, tab_avanzada = st.tabs(
    ["📅 Jornada", "🔴 En vivo", "🌍 Amistosos", "💡 Tips", "📊 Reportes", "📈 Cuotas", "🧮 Analizador de cuotas",
     "🧪 Avanzada"]
)

# ============================== PESTAÑA: JORNADA ==============================
with tab_jornada:
    st.title(f"{config.COMPETITIONS[comp_code]} · Jornada {matchday}")

    try:
        df = get_predictions(comp_code, int(season), int(matchday))
    except Exception as e:
        st.error(f"No se pudo calcular la jornada: {e}")
        st.stop()

    if df.empty:
        st.info(
            "Esta jornada ya terminó por completo (sin partidos por jugar), así que no hay "
            "predicciones que mostrar aquí — pero sí puedes ver sus resultados y estadísticas "
            "más abajo, en 'Resultados ya jugados'."
        )
    else:
        # --- Métricas resumen ---
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Partidos", len(df))
        c2.metric("Over 2.5 promedio", f"{df['over_2_5'].mean():.0f}%")
        c3.metric("BTTS promedio", f"{df['btts'].mean():.0f}%")
        c4.metric("Con baja confianza", int(df["low_confidence"].sum()))

        try:
            _alertas_cuotas(df, comp_code)
        except Exception as e:  # la alerta nunca debe tumbar la Jornada
            st.caption(f"No se pudo revisar el movimiento de cuotas: {e}")

        st.divider()

        # --- Gráfico 1X2 ---
        melt = df.melt(
            id_vars=["home_team", "away_team", "home_team_short", "away_team_short"],
            value_vars=["home_win", "draw", "away_win"],
            var_name="resultado", value_name="probabilidad",
        )
        # Nombres cortos ("Sunderland vs Leeds Utd") para que el eje no trunque ni
        # encime etiquetas; el nombre oficial completo queda en el tooltip.
        melt["partido"] = melt["home_team_short"] + " vs " + melt["away_team_short"]
        melt["partido_completo"] = melt["home_team"] + " vs " + melt["away_team"]
        orden_map = {"home_win": (0, "Local"), "draw": (1, "Empate"), "away_win": (2, "Visitante")}
        melt["orden"] = melt["resultado"].map(lambda k: orden_map[k][0])
        melt["resultado"] = melt["resultado"].map(lambda k: orden_map[k][1])

        chart = alt.Chart(melt).mark_bar(height=18).encode(
            x=alt.X("probabilidad:Q", stack="zero", axis=alt.Axis(format=".0f", title="Probabilidad (%)")),
            y=alt.Y("partido:N", sort=None, title=None,
                    axis=alt.Axis(labelLimit=220, labelFontSize=12, labelPadding=8)),
            color=alt.Color(
                "resultado:N",
                scale=alt.Scale(domain=["Local", "Empate", "Visitante"], range=["#2a78d6", "#eb6834", "#1baf7a"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            order=alt.Order("orden:Q"),
            tooltip=["partido_completo", "resultado", alt.Tooltip("probabilidad:Q", format=".1f")],
        ).properties(height=alt.Step(34))  # alto por partido: con 2 partidos las etiquetas se encimaban

        st.altair_chart(chart, use_container_width=True)

        # --- Tabla detallada ---
        st.subheader("Detalle por partido")
        standings = load_standings(comp_code, int(season))
        # A diferencia del gráfico de arriba (solo lo pendiente), esta tabla
        # también trae los partidos ya en vivo o terminados de la jornada —
        # matchday_predictions_df ya los deja ordenados al final.
        show = get_predictions_con_jugados(comp_code, int(season), int(matchday)).copy()
        # Estado efectivo: el CSV local puede seguir diciendo "programado" hasta la
        # descarga diaria, así que también cuenta la hora de inicio (un partido que
        # arrancó hace más de FINISHED_AFTER ya terminó). Pendientes primero, por
        # fecha; luego en vivo; los finalizados al final (pedido del usuario).
        ahora_utc = pd.Timestamp.now(tz="UTC")
        inicio_utc = pd.to_datetime(show["utc_date"], utc=True, errors="coerce")
        show["_estado"] = "pendiente"
        show.loc[show["status"].isin(LIVE_STATUSES) | (inicio_utc <= ahora_utc), "_estado"] = "en vivo"
        show.loc[(show["status"] == "FINISHED") | (inicio_utc + FINISHED_AFTER < ahora_utc), "_estado"] = "finalizado"
        show = (show.assign(_orden=show["_estado"].map({"pendiente": 0, "en vivo": 1, "finalizado": 2}), _ini=inicio_utc)
                .sort_values(["_orden", "_ini"]).drop(columns=["_orden", "_ini"]).reset_index(drop=True))
        show["Partido"] = show["home_team"] + " vs " + show["away_team"]
        show["Fecha"] = show["utc_date"].map(lambda d: format_bogota(d))
        show["1X2"] = show.apply(lambda r: f"{r.home_win:.0f}% / {r.draw:.0f}% / {r.away_win:.0f}%", axis=1)
        show["xG"] = show.apply(lambda r: f"{r.home_xg} - {r.away_xg}", axis=1)

        def _por_tiempo(r, prefijo):
            local, visita = r.get(f"{prefijo}_home_xg"), r.get(f"{prefijo}_away_xg")
            if pd.isna(local) or pd.isna(visita):
                return "-"
            # Entre paréntesis, la probabilidad de que ESE equipo anote al menos
            # uno en la mitad; "algún gol" es la del partido (cualquiera de los dos).
            anota_l, anota_v = 1 - math.exp(-local), 1 - math.exp(-visita)
            return (f"L {local:.2f} ({anota_l:.0%}) – V {visita:.2f} ({anota_v:.0%}) · "
                    f"algún gol {r.get(f'{prefijo}_p_goal'):.0f}%")

        show["1er tiempo"] = show.apply(lambda r: _por_tiempo(r, "h1"), axis=1) if "h1_home_xg" in show else "-"
        show["2do tiempo"] = show.apply(lambda r: _por_tiempo(r, "h2"), axis=1) if "h2_home_xg" in show else "-"
        show["⚠"] = show["low_confidence"].map({True: "Baja confianza", False: ""})
        show["Posiciones"] = show.apply(
            lambda r: f"{standings.get(r.home_team, '-')}° vs {standings.get(r.away_team, '-')}°"
            if standings else "-",
            axis=1,
        )

        def _contexto(r):
            rivalidad = rivalry_label(r.home_team_short, r.away_team_short) or ""
            estado = {"en vivo": "🔴 En vivo", "finalizado": "✅ Finalizado"}.get(r._estado, "")
            if estado and rivalidad:
                return f"{estado} · {rivalidad}"
            return estado or rivalidad

        show["Contexto"] = show.apply(_contexto, axis=1)

        # --- Tendencias de corners/faltas/tarjetas (promedio histórico, no del
        # modelo de goles) para partidos que TODAVÍA no se juegan. ---
        tendency_averages = load_tendency_averages(comp_code)
        columnas_tabla = ["Partido", "Fecha", "Posiciones", "xG", "1X2", "over_2_5", "btts"]
        ayuda(titulo="ℹ️ Cómo leer esto · 1er / 2do tiempo", texto=
            "⏱️ **1er / 2do tiempo**: goles esperados de cada equipo (L = local, V = visitante) solo en "
            "esa mitad; entre paréntesis, la probabilidad de que ESE equipo marque al menos un gol en "
            "la mitad; 'algún gol' = que marque cualquiera de los dos. Ej.: L 1.27 (72%) – V 0.23 (21%) "
            "· algún gol 78% → el local marca en esa mitad 72% de las veces, el visitante 21%, y hay "
            "algún gol 78%. '-' = sin historial propio con marcador al descanso. Para apuestas de un "
            "solo tiempo: las casas cobran más margen en esos mercados, así que una cuota más alta no "
            "es por sí sola una mejor apuesta."
        )
        if tendency_averages.empty:
            st.caption(
                "📐 Corners/faltas/tarjetas: todavía no hay historial guardado para esta "
                "competición (se acumula automáticamente al ver la pestaña 'En vivo', o de una "
                "vez con `python scripts/backfill_match_stats.py`)."
            )
        else:
            picks_por_partido = [
                pick_tendencies(tendency_averages, r.home_team, r.away_team, comp_code) for r in show.itertuples()
            ]
            for i, label in enumerate(("Corners", "Faltas", "Tarjetas")):
                linea = picks_por_partido[0][i].line
                show[f"{label} (+{linea})"] = [p[i].describe() for p in picks_por_partido]
            columnas_tabla += [c for c in show.columns if c.startswith(("Corners (", "Faltas (", "Tarjetas ("))]
            ayuda(titulo="ℹ️ Cómo leer esto · corners, faltas y tarjetas", texto=
                "📐 Corners/faltas/tarjetas: total esperado de los dos equipos con el mismo modelo de "
                "Tips (lo que genera cada equipo y lo que le generan sus rivales, no el modelo de goles); "
                "Sí/No = más o menos probable que la línea. En tarjetas la roja cuenta 2, como en las casas. ⚠ = alguno de los dos equipos tiene menos de "
                "5 partidos registrados todavía — el número es orientativo, no confiable aún."
            )

        # --- Fueras de juego, tiros al arco y mercado especial (vista Avanzada) ---
        cortos = dict(zip(show["home_team"], show["home_team_short"])) | dict(zip(show["away_team"],
                                                                                  show["away_team_short"]))

        def _stat_celda(r, col):
            pr = special_markets.stat_prediction(comp_code, r.home_team, r.away_team, col)
            return f"{pr['lado']} de {pr['linea']:g} · {pr['esperado']:.1f} esp. ({pr['prob']:.0%})" if pr else "Sin datos"

        especiales = []
        for r in show.itertuples():
            try:
                pk = special_markets.best_special_pick(comp_code, float(r.home_xg), float(r.away_xg),
                                                       r.home_team, r.away_team)
            except (TypeError, ValueError):
                pk = None
            especiales.append(pk)
        def _mas_tarjetas(r):
            pr = special_markets.more_cards_prediction(config.strength_code(comp_code), r.home_team, r.away_team)
            if not pr:
                return "Sin datos"
            return (f"{r.home_team_short} {pr['home']:.0%} · empate {pr['draw']:.0%} · {r.away_team_short} "
                    f"{pr['away']:.0%} ({pr['esp_home']:.1f} vs {pr['esp_away']:.1f})")

        def _mas_corners(r):
            pr = special_markets.more_corners_prediction(config.strength_code(comp_code), r.home_team, r.away_team)
            if not pr:
                return "Sin datos"
            return (f"{r.home_team_short} {pr['home']:.0%} · empate {pr['draw']:.0%} · {r.away_team_short} "
                    f"{pr['away']:.0%} ({pr['esp_home']:.1f} vs {pr['esp_away']:.1f})")

        def _mas_sot(r):
            pr = special_markets.more_sot_prediction(config.strength_code(comp_code), r.home_team, r.away_team)
            if not pr:
                return "Sin datos"
            return (f"{r.home_team_short} {pr['home']:.0%} · empate {pr['draw']:.0%} · {r.away_team_short} "
                    f"{pr['away']:.0%} ({pr['esp_home']:.1f} vs {pr['esp_away']:.1f})")

        show["Más tarjetas"] = show.apply(_mas_tarjetas, axis=1)
        show["Más corners"] = show.apply(_mas_corners, axis=1)
        show["Más tiros al arco"] = show.apply(_mas_sot, axis=1)

        def _mas_off(r):
            pr = special_markets.more_off_prediction(config.strength_code(comp_code), r.home_team, r.away_team)
            if not pr:
                return "Sin datos"
            return (f"{r.home_team_short} {pr['home']:.0%} · empate {pr['draw']:.0%} · {r.away_team_short} "
                    f"{pr['away']:.0%} ({pr['esp_home']:.1f} vs {pr['esp_away']:.1f})")

        show["Más fueras de juego"] = show.apply(_mas_off, axis=1)

        def _mas_faltas(r):
            pr = special_markets.more_fouls_prediction(config.strength_code(comp_code), r.home_team, r.away_team)
            if not pr:
                return "Sin datos"
            return (f"{r.home_team_short} {pr['home']:.0%} · empate {pr['draw']:.0%} · {r.away_team_short} "
                    f"{pr['away']:.0%} ({pr['esp_home']:.1f} vs {pr['esp_away']:.1f})")

        show["Más faltas"] = show.apply(_mas_faltas, axis=1)
        show["Fueras de juego"] = show.apply(lambda r: _stat_celda(r, "off"), axis=1)
        show["Tiros al arco"] = show.apply(lambda r: _stat_celda(r, "sot"), axis=1)
        show["Disparos totales"] = show.apply(lambda r: _stat_celda(r, "sho"), axis=1)
        show["Especial (Avanzada)"] = [
            "-" if not pk else pk["mercado"] + (f" · {cortos.get(pk['equipo'], pk['equipo'])}" if pk["equipo"] else "")
            + f" ({pk['prob']:.0%})" for pk in especiales]
        show["_especial_mercado"] = [pk["mercado"] if pk else None for pk in especiales]
        columnas_tabla += ["Más tarjetas", "Más corners", "Más tiros al arco", "Más fueras de juego", "Más faltas",
                           "Fueras de juego", "Tiros al arco", "Disparos totales",
                           "Especial (Avanzada)"]

        # --- Estadísticas de 365scores (últimos partidos de cada equipo, todas las competiciones) ---
        from src import pregame_stats
        try:
            ids_365, stats_365 = load_pregame_stats(comp_code, tuple(
                (r.home_team, r.away_team, r.utc_date, r.home_team_short, r.away_team_short)
                for r in show.itertuples()))
        except Exception:
            ids_365, stats_365 = {}, pd.DataFrame()
        filas_365 = {i: pregame_stats.for_match(stats_365, ids_365.get((r.home_team, r.away_team, r.utc_date)))
                     for i, r in zip(show.index, show.itertuples())}
        show["Estadísticas 365"] = [pregame_stats.compact(filas_365[i]) for i in show.index]
        columnas_tabla += ["Estadísticas 365"]

        # --- Árbitro, justo después de Tarjetas (pedido del usuario, dic-2026) ---
        try:
            from src import referees
            ids_partido = [ids_365.get((r.home_team, r.away_team, r.utc_date)) for r in show.itertuples()]
            arbitros = load_referees(tuple(sorted({i for i in ids_partido if i})))
            perfiles_arb = load_referee_profiles()
            liga_arb = config.strength_code(comp_code)
            perfiles_fal = referees.foul_profiles(liga_arb)
            show["Árbitro"] = [referees.describe(*arbitros.get(i, (None, "")), perfiles_arb)
                               + referees.describe_fouls(arbitros.get(i, (None, ""))[0], perfiles_fal)
                               for i in ids_partido]
            pos = next((i for i, c in enumerate(columnas_tabla) if c.startswith("Tarjetas (")), len(columnas_tabla) - 1)
            columnas_tabla.insert(pos + 1, "Árbitro")
            ayuda(titulo="ℹ️ Cómo leer esto · árbitro", texto=
                "🧑‍⚖️ **Árbitro**: el designado según 365scores, sus tarjetas por partido (la roja cuenta 2; suma los dos "
                "equipos) y si saca más (**estricto**) o menos (**suave**) de lo esperado para los equipos que pitó. "
                "'Sin designar' = 365scores todavía no lo publica: en unas ligas sale días antes y en otras cerca del partido. "
                "Es información, **no una señal para apostar**: en 385 partidos, apostar 'más' con estrictos y 'menos' "
                "con suaves perdió 7% (±6) — la cuota de BWIN ya parece tenerlo en cuenta. No entra en el pronóstico "
                "de tarjetas ni en Tips.\n\n"
                "✋ **Faltas del árbitro**: 'pita mucho' o 'deja jugar' frente a lo esperado para los equipos que pitó, y su "
                "promedio de faltas por partido. En **Liga BetPlay, Serie A y LaLiga** sí ajusta las faltas esperadas "
                "(total y por equipo, también en Tips), porque ahí mejoró el acierto; en las demás es solo información. "
                "Si no está designado o tiene menos de 8 partidos, no cambia nada. No sabemos si le gana a la cuota: "
                "compara siempre con la de tu casa."
            )
        except Exception as e:  # informativo: nunca debe tumbar la Jornada
            st.caption(f"No se pudo consultar el árbitro: {e}")
        ayuda(titulo="ℹ️ Cómo leer esto · Más tarjetas, corners, tiros, fueras de juego y faltas", texto=
            "🟨 **Más tarjetas**: probabilidad de que cada equipo reciba MÁS tarjetas que el otro (o empate), "
            "con las tarjetas esperadas de cada uno; recalibrada, ventaja chica sobre la frecuencia de la liga. "
            "🚩 **Más corners**: lo mismo con corners (acá el modelo tiene más ventaja: ~64% de acierto cuando dice "
            "≥60%, contra ~56% sin modelo). 🎯 **Más tiros al arco**: lo mismo con tiros al arco (~72% cuando "
            "dice ≥65%, contra ~56% sin modelo; en Tips solo si BWIN abre tiros al arco en el partido). "
            "🚩 **Más fueras de juego**: qué equipo cae más en fuera de juego (~58% cuando dice ≥50%, contra "
            "~41% sin modelo; en Tips solo si BWIN abre fueras de juego). ✋ **Más faltas**: qué equipo comete "
            "más faltas (~61% cuando dice ≥55%, contra ~48% sin modelo). "
            "🚩 **Fueras de juego / 🎯 Tiros al arco**: total de los dos equipos (mismo modelo que corners/"
            "tarjetas: promedios de cada equipo + binomial negativa) contra la línea principal de BWIN; entre "
            "paréntesis, la probabilidad de ese lado. **Especial (Avanzada)**: el mercado especial más "
            "probable del partido entre los que el backtest aprueba en esta liga (ver 🧪 Avanzada → 📖 "
            "Qué significa cada mercado)."
        )

        # --- Fuerza de cada mercado según Reportes (liga × mercado y equipos) ---
        fuerza = _jornada_strength(show, comp_code)
        orden_fuerza = []
        for i in show.index:
            fila = fuerza.loc[i].dropna().sort_values(ascending=False)
            orden_fuerza.append(" · ".join(
                f"{_FUERZA_CORTO.get(c, c.split(' (')[0])} {'▲' if v >= 3 else '▼' if v <= -3 else '='}{abs(v):.0f}"
                for c, v in fila.items()) or "Sin datos")
        show["Fuerza (mayor → menor)"] = orden_fuerza
        columnas_tabla += ["Fuerza (mayor → menor)"]
        # Por tiempo y marcador más probable, justo antes de Contexto (pedido del usuario).
        # Marcador top con las cuotas de BWIN (pedido del usuario, dic-2026): acierta más que el del modelo.
        from src import top_score
        marcadores = _marcadores_top(show, comp_code)
        show["top_score"] = [top_score.label(*m) for m in marcadores]
        fuerza_marcador = pd.Series([top_score.strength(m[1]) for m in marcadores], index=show.index, dtype=float)
        columnas_tabla += ["1er tiempo", "2do tiempo", "top_score"]
        columnas_tabla += ["Contexto", "⚠"]  # al final: son avisos/contexto, no el pronóstico en sí

        # "Más …" al lado de su mercado principal, plegables (pedido del usuario,
        # nov-2026): clic en el encabezado del mercado (ej. "Tarjetas (+3.5) ▸")
        # despliega "Más tarjetas" a su lado; otro clic (en cualquiera de las dos)
        # la pliega. st.dataframe no agrupa columnas: se usa su selección de
        # columna. La key y los nombres de columna NO cambian (la flecha va en la
        # etiqueta): así la tabla no se reinicia y conserva la posición en que
        # estabas (pedido del usuario). Cada cambio de selección se compara con
        # el anterior: seleccionar una columna la abre/cierra, y deseleccionarla
        # (segundo clic) también.
        grupos_mas = {"Tarjetas": ("Tarjetas (", "Más tarjetas"), "Corners": ("Corners (", "Más corners"),
                      "Faltas": ("Faltas (", "Más faltas"),
                      "Tiros al arco": ("Tiros al arco", "Más tiros al arco"),
                      "Fueras de juego": ("Fueras de juego", "Más fueras de juego")}
        clave_abiertos = f"jornada_mas_{comp_code}"
        abiertos = st.session_state.setdefault(clave_abiertos, set())
        n_tabla = st.session_state.get(clave_abiertos + "_n", 0)
        clave_tabla = f"tabla_jornada_{comp_code}_{n_tabla}"

        def _grupo_de(col):
            for g, (principal, mas) in grupos_mas.items():
                if col == mas or col == principal or str(col).startswith(principal):
                    return g
            return None

        # Clic de la corrida anterior: abre/cierra y la key avanza (tabla sin
        # selección, lista para el próximo clic). Al redibujarse, la posición
        # horizontal la restaura mantener_scroll.
        sel_ahora = list(((st.session_state.get(clave_tabla) or {}).get("selection") or {}).get("columns") or [])
        if sel_ahora and _grupo_de(sel_ahora[0]):
            abiertos.symmetric_difference_update({_grupo_de(sel_ahora[0])})
            st.session_state.pop(clave_tabla, None)
            n_tabla += 1
            st.session_state[clave_abiertos + "_n"] = n_tabla
            clave_tabla = f"tabla_jornada_{comp_code}_{n_tabla}"
        mas_cols = {mas for _, mas in grupos_mas.values()}
        orden = [c for c in columnas_tabla if c not in mas_cols]
        principal_de = {}  # columna principal de la tabla -> grupo
        for grupo, (principal, mas) in grupos_mas.items():
            pos = next((i for i, c in enumerate(orden) if c == principal or c.startswith(principal)), None)
            if pos is None or mas not in show.columns:
                continue
            principal_de[orden[pos]] = grupo
            orden.insert(pos + 1, mas)  # siempre en los datos; se muestra solo si está abierto
        columnas_tabla = orden
        # Los datos de la tabla no cambian al abrir/cerrar (solo column_order):
        # así la tabla no se vuelve a montar y no salta al inicio.
        ocultas = {grupos_mas[g][1] for g in grupos_mas if g not in abiertos}

        renombre = {"over_2_5": "Over 2.5 %", "btts": "BTTS %", "top_score": "Marcador top"}
        # Flecha AL INICIO del encabezado (▸ se puede desplegar, ▾ ya está
        # desplegado): el menú ⋮ de la columna aparece a la derecha al pasar el
        # mouse y tapaba la flecha cuando iba al final.
        st.caption("👆 Clic en un encabezado con ▸ para desplegar 'Más …' a su lado (▾ = desplegado).",
                   help="▸ Tarjetas, ▸ Corners, ▸ Faltas, ▸ Fueras de juego y ▸ Tiros al arco despliegan a su lado "
                        "qué equipo supera al rival en ese mercado; otro clic en el mismo encabezado lo pliega. El "
                        "menú ⋮ de la derecha del encabezado es solo para ordenar.")
        tabla_j = show[columnas_tabla].rename(columns=renombre)
        colores_j = pd.DataFrame("", index=tabla_j.index, columns=tabla_j.columns)
        for col in fuerza.columns:
            destino = renombre.get(col, col)
            if destino in colores_j.columns:
                colores_j[destino] = fuerza[col].map(lambda v: _diverging_cell_css(v, 25.0))
        # Fuera de `fuerza`: su escala es otra y descuadraría la columna que ordena los mercados.
        colores_j[renombre["top_score"]] = fuerza_marcador.map(lambda v: _diverging_cell_css(v, top_score.COLOR_RANGE))
        # Over 2.5 y Ambos anotan sin decimales (pedido del usuario, oct-2026).
        formato_j = {c: "{:.0f}%" for c in ("Over 2.5 %", "BTTS %") if c in tabla_j.columns}
        st.dataframe(
            tabla_j.style.apply(lambda _: colores_j, axis=None).format(formato_j, na_rep="-"),
            width="stretch", hide_index=True, key=clave_tabla,
            column_order=[c for c in tabla_j.columns if c not in ocultas],
            on_select="rerun", selection_mode="single-column",
            # Fija "Partido" para no perder la referencia de qué equipos son al
            # revisar las columnas de pronóstico más a la derecha.
            column_config={"Partido": st.column_config.Column(pinned=True),
                           # Ancho para que se lea el encabezado completo con su flecha.
                           **{c: st.column_config.Column(
                               f"{'▾' if g in abiertos else '▸'} {c}", width="medium", help=f"Clic para {'plegar' if g in abiertos else 'desplegar'} "
                                                    f"'{grupos_mas[g][1]}' a su lado.")
                              for c, g in principal_de.items()},
                           "Fuerza (mayor → menor)": st.column_config.Column(
                               width="large", help="Mercados de este partido ordenados de más fuerte a más débil "
                                                   "según Reportes (puntos de acierto real − esperado)."),
                           "Árbitro": st.column_config.Column(
                               width="large", help="Tarjetas y faltas por partido del árbitro frente a lo esperado. Las "
                                                   "tarjetas son solo informativas; las faltas ajustan el pronóstico "
                                                   "en Liga BetPlay, Serie A y LaLiga."),
                           "Estadísticas 365": st.column_config.Column(
                               width="large", help="De 365scores, local/visitante, en sus últimos partidos de todas "
                                                   "las competiciones: Gan = partidos ganados, Ambos = ambos marcaron, "
                                                   "+2.5 = más de 2.5 goles, Invicta = valla invicta (en %); "
                                                   "Corners y Tarj = promedio por partido. Detalle debajo de la tabla.")},
        )
        mantener_scroll(f"tabla_jornada_{comp_code}_", n_tabla)
        with st.expander("📊 Estadísticas de 365scores por partido (últimos partidos, todas las competiciones)"):
            con_365 = [i for i in show.index if not filas_365[i].empty]
            if not con_365:
                st.caption("365scores todavía no tiene estadísticas previas de estos partidos.")
            else:
                elegido = st.selectbox("Partido", con_365, format_func=lambda i: show.at[i, "Partido"],
                                       key=f"stats365_{comp_code}_{matchday}")
                d = filas_365[elegido]
                txt = d.drop_duplicates("side").set_index("side")["games_text"]
                local_lbl = f"{show.at[elegido, 'home_team_short']} ({txt.get('home', '')})"
                visita_lbl = f"{show.at[elegido, 'away_team_short']} ({txt.get('away', '')})"
                st.dataframe(pregame_stats.detail_table(d, local_lbl, visita_lbl), hide_index=True, width="stretch")
                st.caption(f"Foto tomada {format_bogota(d['fetched_at'].iloc[0])} (hora Colombia). Las cifras cambian "
                           "cada vez que el equipo juega; la captura automática guarda una por partido antes del inicio.")
        ayuda(titulo="ℹ️ Cómo leer esto · marcador top", texto=top_score.HELP)
        ayuda(titulo="ℹ️ Cómo leer esto · colores de fuerza", texto=
            "🎨 **Color = fuerza del modelo en ese mercado según Reportes**: azul = acierta más de lo que "
            "espera (fortaleza), rojo = acierta menos (debilidad), gris = según lo esperado, sin color = sin "
            "historial. Sale de liga × mercado ('Fortalezas y debilidades') y de los dos equipos ('Por "
            "equipo'), ponderado por cantidad de predicciones y acercado a neutro con poca muestra (con 10 "
            "predicciones, +40 pts queda en +20). La columna 'Fuerza' los ordena de mayor a menor "
            "(▲ fortaleza, ▼ debilidad, en puntos). Fueras de juego, tiros al arco y el especial salen del "
            "backtest de la vista Avanzada."
        )

    # --- Resultados ya jugados en esta jornada ---
    st.divider()
    st.subheader("✅ Resultados ya jugados en esta jornada")
    played = finished_fixtures(comp_code, int(season), int(matchday))
    if played.empty:
        st.caption("Ningún partido de esta jornada ha terminado todavía.")
    else:
        for _, row in played.iterrows():
            marcador = (
                f"{int(row['home_goals'])}-{int(row['away_goals'])}"
                if pd.notna(row["home_goals"]) else "?-?"
            )
            label = f"{row['home_team']} {marcador} {row['away_team']} · {format_bogota(row['utc_date'])}"
            with st.expander(label):
                render_finished_stats_block(
                    row["home_team"], row["away_team"], row["utc_date"], comp_code,
                    season=int(season), matchday=int(matchday),
                )

    # --- Combinadas sugeridas ---
    st.divider()
    st.subheader("🎯 Combinadas sugeridas")
    # Cuotas reales automáticas desde 365scores (BWIN, gratis). The Odds API
    # (gasta ~2 de los 500 créditos/mes) solo a pedido, si 365scores no trae nada.
    clave_cuotas = f"cuotas_reales_{comp_code}_{int(season)}_{int(matchday)}"
    df_combinadas = get_predictions(comp_code, int(season), int(matchday))
    if comp_code in odds_api.SPORT_KEYS and not df_combinadas.empty:
        combinadas, avisos_cuotas = parlays_with_real_odds(
            df_combinadas, paid_fallback=bool(st.session_state.get(clave_cuotas)))
        sin_365 = any("365scores no trajo" in a for a in avisos_cuotas)
        if sin_365 and ODDS_KEY and not st.session_state.get(clave_cuotas):
            if st.button("💱 Traer cuotas de The Odds API (~2 créditos)", key=f"btn_{clave_cuotas}"):
                st.session_state[clave_cuotas] = True
                combinadas, avisos_cuotas = parlays_with_real_odds(df_combinadas, paid_fallback=True)
        render_parlays(combinadas, avisos=avisos_cuotas)
    else:
        render_parlays(load_parlays(comp_code, int(season), int(matchday)))

    # --- Calibración histórica ---
    st.divider()
    st.subheader("📊 Calibración del proyecto")
    log = load_calibration_log()
    resolved = log[log["status"] == "resolved"] if not log.empty else pd.DataFrame()

    # Backtest = partidos ya jugados predichos después, con datos anteriores a
    # cada partido (ver src/backtest_walkforward.py). Útil como referencia, pero
    # nunca mezclado por defecto con lo que de verdad se predijo antes.
    origenes = {
        "Antes del partido": lambda d: d[d["source"] != BACKTEST_SOURCE],
        "Backtest (jornadas ya jugadas)": lambda d: d[d["source"] == BACKTEST_SOURCE],
        "Todo": lambda d: d,
    }
    origen = st.radio(
        "Origen de las predicciones", list(origenes), horizontal=True, key="calib_origen",
        help="'Antes del partido': logueadas antes de jugarse (la medida honesta). 'Backtest': "
             "Nations League y Europa League, integradas con la temporada en marcha — cada "
             "partido se predijo después, pero solo con resultados anteriores a su inicio.",
    )
    if not resolved.empty:
        resolved = origenes[origen](resolved)

    if resolved.empty:
        st.caption("Todavía no hay predicciones resueltas para este origen.")
    else:
        resolved = resolved.copy()
        resolved["hit"] = _to_bool_series(resolved["hit"])
        overall = resolved["hit"].mean()
        st.metric(f"Acierto 1X2 · {origen.lower()} (todas las competiciones)", f"{overall:.0%}",
                   f"{int(resolved['hit'].sum())}/{len(resolved)}")

        by_comp = resolved.groupby("competition")["hit"].agg(aciertos="sum", total="count").reset_index()
        by_comp["tasa"] = by_comp["aciertos"] / by_comp["total"] * 100
        by_comp["competencia"] = by_comp["competition"].map(config.COMPETITIONS).fillna(by_comp["competition"])

        bar = alt.Chart(by_comp).mark_bar(color="#2a78d6").encode(
            x=alt.X("competencia:N", title=None, sort="-y"),
            y=alt.Y("tasa:Q", title="% de acierto", scale=alt.Scale(domain=[0, 100])),
            tooltip=["competencia", "aciertos", "total", alt.Tooltip("tasa:Q", format=".0f")],
        ).properties(height=280)
        st.altair_chart(bar, use_container_width=True)

        # --- Tendencia por liga y por mercado ---
        # El % de arriba mezcla en un solo número resultado/goles/córners/etc.
        # Esta tabla abre esa caja: por liga, qué tan bien acierta CADA mercado
        # por separado — para saber si un 75% de acierto viene sobre todo del
        # ganador del partido, de los goles, o de otra cosa.
        st.markdown("**Tendencia por liga y mercado**")
        ayuda(titulo="ℹ️ Cómo leer esto · acierto por mercado", texto=
            "% de acierto de cada mercado por separado. Corners/Faltas/Tarjetas solo tienen "
            "datos desde que se empezó a registrar la tendencia junto con la predicción — "
            "'—' significa que todavía no hay muestra para ese cruce, no que haya fallado."
        )
        filas = []
        for comp, grupo in resolved.groupby("competition"):
            fila = {"Liga": config.competition_name(comp)}
            for label, columna in MARKETS:
                if columna == "hit":
                    serie = grupo["hit"]  # ya convertida arriba
                elif columna in grupo.columns:
                    serie = _to_bool_series(grupo[columna])
                else:
                    serie = pd.Series(dtype=object)
                validos = serie.dropna()
                fila[label] = f"{validos.mean():.0%} ({len(validos)})" if len(validos) > 0 else "—"
            filas.append(fila)

        tabla_mercados = pd.DataFrame(filas)
        st.dataframe(
            tabla_mercados, width="stretch", hide_index=True,
            column_config={"Liga": st.column_config.Column(pinned=True)},
        )

    # Mercados de un solo tiempo: fuera del selector de origen porque su única
    # fuente por ahora es el backtest (el registro antes del partido recién
    # empieza a guardarlos).
    calib_mitades = load_half_market_calibration()
    if not calib_mitades.empty:
        with st.expander("⏱️ Mercados de un solo tiempo — ¿qué tan bien acierta el modelo?"):
            st.dataframe(
                calib_mitades, width="stretch", hide_index=True,
                column_config={
                    "Acierto": st.column_config.NumberColumn("Acierto real", format="%.0f%%"),
                    "Prometido": st.column_config.NumberColumn("Prob. prometida", format="%.0f%%"),
                },
            )
            st.caption(
                "Backtest de los partidos ya jugados de la temporada (cada uno predicho solo con "
                "partidos anteriores), con el lado más probable de cada mercado. 'Gol' en cada tiempo "
                "sale bien calibrado; '+/-1.5' por tiempo promete más de lo que acierta. Probado en "
                "combinadas: agregarlos NO mejoró el retorno (el margen de la casa es mayor en estos "
                "mercados), así que las combinadas no los usan por ahora."
            )

# ============================== PESTAÑA: EN VIVO ==============================
with tab_vivo:
    st.title("🔴 Partidos en vivo")
    ayuda(titulo="ℹ️ Cómo leer esto · minuto y cuotas en vivo", texto=
        "Minuto: real en Europa League y selecciones; estimado desde la hora de inicio en las "
        "ligas (puede quedarse pegado si football-data.org tarda en marcar el final). 1X2 en vivo "
        "**ajustado por lo que pasa en la cancha**: el ritmo de gol de cada equipo se actualiza con "
        "sus remates (a puerta ~0,20 de xG, desviados ~0,05), el que va perdiendo ataca un poco más "
        "y se cuenta el tiempo añadido. Debajo, entre paréntesis, lo que daría solo el modelo de "
        "antes del partido. No es una cuota de casa de apuestas."
    )

    live_refresh_button("refresh_vivo")

    live_df = load_live_matches(tuple(config.COMPETITIONS.keys()))

    if live_df.empty:
        st.info(f"No hay partidos en juego ahora mismo en las {len(config.COMPETITIONS)} competiciones.")
    else:
        try:
            cuotas_vivo = load_live_odds(tuple(sorted(set(live_df["competition"]))))
        except Exception:
            cuotas_vivo = []
        if live_data_time(cuotas_vivo):
            st.caption(f"Cuotas BWIN de las {live_data_time(cuotas_vivo)} · se renuevan solas cada minuto "
                       "al interactuar con la app, o al pulsar 'Actualizar en vivo'.")
        try:
            render_comeback_alerts(cuotas_vivo)
        except Exception as e:  # la alerta nunca debe tumbar En vivo
            st.caption(f"No se pudo revisar los favoritos que van perdiendo: {e}")
        for _, row in live_df.iterrows():
            live_1x2 = (
                f"{row.live_home_win:.0f}% / {row.live_draw:.0f}% / {row.live_away_win:.0f}%"
                if pd.notna(row.live_home_win) else "sin datos suficientes"
            )
            row, evento_vivo, stats_vivo = live_event_state(row, cuotas_vivo)
            ajuste, ancla, stats_vivo = live_adjustment(row, stats_vivo)
            if ajuste:
                base_l, base_v = ajuste["base_home_xg"], ajuste["base_away_xg"]
                stats_l = (stats_vivo or {}).get(row.home_team)
                stats_v = (stats_vivo or {}).get(row.away_team)
                record_live_snapshot({
                    "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "competition": row.competition, "home_team": row.home_team, "away_team": row.away_team,
                    "utc_date": row.utc_date, "minute": int(row.minuto_estimado),
                    "home_goals": int(row.home_goals), "away_goals": int(row.away_goals),
                    "pre_home_xg": float(row.pre_home_xg), "pre_away_xg": float(row.pre_away_xg),
                    "base_home_xg": base_l, "base_away_xg": base_v, "market_anchor": ancla is not None,
                    "home_shots": (stats_l or {}).get("remates_totales"),
                    "home_shots_on": (stats_l or {}).get("remates_a_puerta"),
                    "away_shots": (stats_v or {}).get("remates_totales"),
                    "away_shots_on": (stats_v or {}).get("remates_a_puerta"),
                    "pre_home": row.live_home_win / 100 if pd.notna(row.live_home_win) else None,
                    "pre_draw": row.live_draw / 100 if pd.notna(row.live_draw) else None,
                    "pre_away": row.live_away_win / 100 if pd.notna(row.live_away_win) else None,
                    "adj_home": ajuste["home_win"], "adj_draw": ajuste["draw"], "adj_away": ajuste["away_win"],
                })

            # Cuota en vivo de BWIN (365scores); cada cambio queda guardado con
            # la probabilidad del modelo en ese minuto (live_odds_snapshots.csv).
            if evento_vivo:
                if ajuste:
                    evento_vivo = dict(
                        evento_vivo, model_home=round(ajuste["home_win"], 4), model_draw=round(ajuste["draw"], 4),
                        model_away=round(ajuste["away_win"], 4),
                        model_home_xg_rem=round(ajuste["home_xg_remaining"], 3),
                        model_away_xg_rem=round(ajuste["away_xg_remaining"], 3),
                    )
                record_live_odds([evento_vivo])

            def _cuota(clave):
                precio = odds_api.row_price(evento_vivo, clave) if evento_vivo else None
                return precio[0] if precio else None

            c_liga, c_local, c_marcador, c_visitante, c_1x2 = st.columns([1.3, 2, 1, 2, 1.6])
            c_liga.caption(f"{row.competition_name} · {format_bogota(row.utc_date)} · min. {row.minuto_estimado}'")
            c_local.write(row.home_team)
            c_marcador.markdown(f"**{row.home_goals} - {row.away_goals}**")
            c_visitante.write(row.away_team)
            if ajuste:
                c_1x2.markdown(f"**1X2: {ajuste['home_win']:.0%} / {ajuste['draw']:.0%} / {ajuste['away_win']:.0%}**")
                c_1x2.caption(f"(solo pre-partido: {live_1x2})")
                # Desglose como tabla: una fila por dato; columnas local /
                # empate-o-total / visitante. La cuota BWIN va junto a la
                # probabilidad del modelo y su valor (prob × cuota − 1).
                fmt_cuota = lambda c: f"{c:.2f}" if c else "-"  # noqa: E731
                fmt_valor = lambda p, c: f"{p * c - 1:+.0%}" if c else "-"  # noqa: E731
                c_1, c_x, c_2 = _cuota("home"), _cuota("draw"), _cuota("away")
                filas_detalle = [
                    ("Prob. en vivo (modelo)", f"{ajuste['home_win']:.0%}", f"{ajuste['draw']:.0%}",
                     f"{ajuste['away_win']:.0%}"),
                    ("Cuota BWIN en vivo", fmt_cuota(c_1), fmt_cuota(c_x), fmt_cuota(c_2)),
                    ("Valor (prob × cuota − 1)", fmt_valor(ajuste["home_win"], c_1),
                     fmt_valor(ajuste["draw"], c_x), fmt_valor(ajuste["away_win"], c_2)),
                ]
                c_over, c_under = _cuota("over"), _cuota("under")
                if c_over or c_under:
                    filas_detalle.append((
                        "Goles: prob. · cuota · valor", "",
                        f"+2.5: {ajuste['over_2_5']:.0%} · {fmt_cuota(c_over)} · {fmt_valor(ajuste['over_2_5'], c_over)}"
                        f"  |  −2.5: {ajuste['under_2_5']:.0%} · {fmt_cuota(c_under)} · "
                        f"{fmt_valor(ajuste['under_2_5'], c_under)}", ""))
                if ajuste["home_xg_observed"] is not None and ajuste["away_xg_observed"] is not None:
                    s_l, s_v = stats_vivo[row.home_team], stats_vivo[row.away_team]
                    n = lambda v: f"{float(v):.0f}"  # noqa: E731 — 10.0 -> "10"
                    filas_detalle += [
                        ("Remates (a puerta)",
                         f"{n(s_l.get('remates_totales'))} ({n(s_l.get('remates_a_puerta'))})", "",
                         f"{n(s_v.get('remates_totales'))} ({n(s_v.get('remates_a_puerta'))})"),
                        ("xG aprox. por remates", f"{ajuste['home_xg_observed']:.2f}", "",
                         f"{ajuste['away_xg_observed']:.2f}"),
                    ]
                if ancla:
                    filas_detalle.append(("xG base: cuotas previas", f"{ancla['market_home_xg']:.2f}", "",
                                          f"{ancla['market_away_xg']:.2f}"))
                filas_detalle += [
                    ("xG pre-partido: modelo", f"{row.pre_home_xg:.2f}", "", f"{row.pre_away_xg:.2f}"),
                    (f"Goles esperados en lo que falta (~{ajuste['remaining_minutes']:.0f}')",
                     f"{ajuste['home_xg_remaining']:.2f}", "", f"{ajuste['away_xg_remaining']:.2f}"),
                    ("No pierde (doble oportunidad)",
                     f"{ajuste['home_win'] + ajuste['draw']:.0%} · {fmt_cuota(_cuota('dc_1x'))}", "",
                     f"{ajuste['away_win'] + ajuste['draw']:.0%} · {fmt_cuota(_cuota('dc_x2'))}"),
                ]
                st.dataframe(
                    pd.DataFrame(filas_detalle, columns=["Dato", row.home_team, "Empate / total", row.away_team]),
                    hide_index=True, width="stretch",
                )
                notas = []
                if not evento_vivo:
                    notas.append("sin cuota de BWIN para este partido ahora")
                if ajuste["home_xg_observed"] is None or ajuste["away_xg_observed"] is None:
                    notas.append("sin estadísticas de remates todavía: solo marcador, efecto marcador y añadido")
                if ancla:
                    notas.append("base anclada al mercado (cuotas previas al partido)")
                if notas:
                    st.caption(" · ".join(notas))
            else:
                c_1x2.caption(f"1X2: {live_1x2}")
                if evento_vivo:
                    st.caption("💱 BWIN en vivo: " + " · ".join(
                        f"{e} {fmt}" for e, fmt in (("1", _cuota("home")), ("X", _cuota("draw")), ("2", _cuota("away")))
                        if fmt))

            with st.expander("📐 Corners, faltas y tarjetas"):
                # De 365scores (gratis), no de Goal API. NO se guarda en el log:
                # log_match_stats guarda solo la primera foto de cada partido, así
                # que guardar en vivo dejaba datos parciales (ej. minuto 1, 0
                # corners) como si fueran los finales. Las finales las guarda
                # capture_live_odds.py cuando el partido termina.
                if stats_vivo:
                    _render_stats_table(stats_vivo)
                else:
                    st.caption("Sin estadísticas en vivo de 365scores para este partido todavía.")
            st.divider()

    with st.expander("📏 ¿Qué tan bien acierta el ajuste en vivo?"):
        try:
            evaluacion = load_live_evaluation()
        except Exception as e:
            evaluacion = pd.DataFrame()
            st.caption(f"No se pudo calcular ({e}).")
        if evaluacion.empty:
            st.caption(
                "Todavía no hay fotos en vivo de partidos ya terminados. Cada partido que se ve en "
                "esta pestaña deja una foto cada 10 minutos de juego (data/tracking/live_snapshots.csv); "
                "cuando termina, se compara qué método se acercó más al resultado final."
            )
        else:
            st.dataframe(evaluacion, width="stretch", hide_index=True,
                         column_config={"Log-loss": st.column_config.NumberColumn(format="%.3f")})
            st.caption("Log-loss del 1X2: más bajo = mejor. Con pocas fotos (y varias del mismo "
                       "partido) es solo una tendencia.")

# ============================== PESTAÑA: AMISTOSOS ==============================
with tab_amistosos:
    st.title("🌍 Amistosos internacionales")
    ayuda(titulo="ℹ️ Cómo leer esto · amistosos", texto=
        "Amistosos de selecciones absolutas (sin categorías juveniles ni femenino), de ayer a los "
        "próximos 8 días. Sin jornada ni tabla — el modelo no tiene ese concepto acá, así que van "
        "aparte de la pestaña 'Jornada'. Cada selección se predice con SU propio historial (Nations "
        "League + amistosos previos, hasta ~2.5 años atrás) — si ninguna de las dos no tiene ese "
        "historial, el partido se lista igual pero sin predicción."
    )

    # Solo a pedido: Streamlit ejecuta TODAS las pestañas al abrir la app, y esta
    # pedía ~18 consultas a Goal API (10 días de amistosos + Nations League) en
    # cada arranque aunque nadie la mirara. Sin st.rerun(): devolvía la vista a
    # la pestaña "Jornada".
    if not st.session_state.get("amistosos_on"):
        if st.button("🌍 Cargar amistosos", type="primary"):
            st.session_state["amistosos_on"] = True
        else:
            st.caption("Consulta los amistosos solo cuando lo pidas (ahorra consultas a Goal API).")

    fixtures_amistosos = pred_amistosos = pd.DataFrame()
    if st.session_state.get("amistosos_on"):
        if st.button("🔄 Actualizar amistosos"):
            load_friendlies.clear()
            get_friendlies_predictions.clear()
        try:
            fixtures_amistosos = load_friendlies()
            pred_amistosos = get_friendlies_predictions()
        except Exception as e:
            st.error(f"No se pudieron cargar los amistosos: {e}")

    if not st.session_state.get("amistosos_on"):
        pass
    elif fixtures_amistosos.empty:
        st.info("No hay amistosos de selecciones absolutas en esta ventana de días.")
    else:
        st.caption(f"{len(fixtures_amistosos)} amistosos encontrados · "
                   f"{len(pred_amistosos)} con predicción disponible.")
        pred_by_match = (
            {(r.home_team, r.away_team, r.utc_date): r for r in pred_amistosos.itertuples()}
            if not pred_amistosos.empty else {}
        )
        estado_label = {"FINISHED": "✅ Finalizado", "CANCELLED": "🚫 Cancelado", "POSTPONED": "🚫 Aplazado"}
        for s in LIVE_STATUSES:
            estado_label[s] = "🔴 En vivo"

        for _, row in fixtures_amistosos.iterrows():
            pred_row = pred_by_match.get((row["home_team"], row["away_team"], row["utc_date"]))
            with st.container(border=True):
                estado = estado_label.get(row["status"], "")
                cabecera = format_bogota(row["utc_date"])
                if estado:
                    cabecera += f" · {estado}"
                st.caption(cabecera)

                if row["status"] == "FINISHED" and pd.notna(row["home_goals"]):
                    marcador = f"{int(row['home_goals'])}-{int(row['away_goals'])}"
                    st.markdown(f"**{row['home_team']} {marcador} {row['away_team']}**")
                else:
                    st.markdown(f"**{row['home_team']} vs {row['away_team']}**")

                if pred_row is None:
                    st.caption("Sin historial suficiente (Nations League/amistosos) para predecir este cruce.")
                else:
                    st.write(
                        f"xG modelo: {pred_row.home_xg} - {pred_row.away_xg}  ·  "
                        f"1X2: {pred_row.home_win:.0f}% / {pred_row.draw:.0f}% / {pred_row.away_win:.0f}%"
                    )
                    st.caption(
                        f"Over 2.5: {pred_row.over_2_5:.0f}% · BTTS: {pred_row.btts:.0f}% · "
                        f"Marcador top: {pred_row.top_score} ({pred_row.top_score_prob:.0f}%)"
                    )
                    if pred_row.low_confidence:
                        st.caption(f"⚠ {pred_row.confidence_note}")


def _analizar_tips(fecha_tips, solo_colombia: bool) -> dict:
    """Análisis pesado de Tips (partidos del día, cuotas, especiales, forma y
    alerta 365). Pedido del usuario (dic-2026): un clic en una tabla re-ejecuta
    toda la app; el resultado se guarda en la sesión para no repetir 2-3 min."""
    avisos = []
    try:
        dia = load_day_predictions(fecha_tips.isoformat())
    except Exception as e:
        avisos.append(f"No se pudieron reunir los partidos del día: {e}")
        dia = pd.DataFrame()

    candidatos = candidate_picks(dia) if not dia.empty else pd.DataFrame()

    # --- Cuotas del día (365scores; The Odds API de respaldo si hay clave) ---
    # Para TODAS las competiciones del día (no solo las de los candidatos):
    # corners/tarjetas necesitan la línea de la casa para armar su pick.
    inicio_local = datetime.combine(fecha_tips, datetime.min.time(), tzinfo=BOGOTA_TZ)
    desde = inicio_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hasta = (inicio_local + pd.Timedelta(days=1)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    eventos_por_comp, restante = {}, None
    for code in (dia["competition"].unique() if not dia.empty else []):
        copa = code in scores365.CUP_COMPETITION_IDS  # copas: solo 365 (BWIN), sin The Odds API
        if code not in odds_api.SPORT_KEYS and not copa:
            continue  # amistosos: sin competición mapeada -> cuota manual
        eventos, rest, error = load_odds_table(code, desde, hasta, bool(ODDS_KEY) and not copa)
        restante = rest if rest is not None else restante
        if error:
            avisos.append(f"⚠ {config.competition_name(code)}: {error}")
            continue
        eventos_por_comp[code] = eventos

    def _evento(r):
        return odds_api.find_event(eventos_por_comp.get(r["competition"]) or [], r["home_team"], r["away_team"],
                                   r["utc_date"], r.get("home_team_short") or "", r.get("away_team_short") or "")

    if not candidatos.empty:
        candidatos["cuota_auto"] = None
        candidatos["casa"] = ""
        for idx, r in candidatos.iterrows():
            evento = _evento(r)
            precio = odds_api.row_price(evento, r.odds_key, only_colombia=solo_colombia) if evento else None
            if precio:
                candidatos.at[idx, "cuota_auto"] = precio[0]
                candidatos.at[idx, "casa"] = precio[1]
    # Corners y tarjetas (experimental, ver value_tips.TOTALS_MODEL_WEIGHT):
    # solo en la línea principal de la casa y con su cuota real.
    totales = totals_candidates(dia[~dia.get("low_confidence", False).astype(bool)] if not dia.empty else dia,
                                _evento)
    if not totales.empty:
        candidatos = pd.concat([candidatos, totales], ignore_index=True)
    # Mercados especiales (vista Avanzada, experimental): solo los que el
    # backtest aprueba en esa liga y que BWIN ofrece, con su cuota real.
    # Todos los partidos: en los de baja confianza (modelo de goles con poca
    # muestra, típico de Europa/Conference League) solo entran estadísticas.
    try:
        especiales = special_candidates(
            dia, lambda r: load_bwin_special_lines(r["competition"], r["home_team"], r["away_team"],
                                                        r["utc_date"]))
    except Exception as e:
        avisos.append(f"⚠ Mercados especiales: {e}")
        especiales = pd.DataFrame()
    if not especiales.empty:
        candidatos = pd.concat([candidatos, especiales], ignore_index=True)
    n_antes = len(candidatos)
    candidatos = drop_redundant(candidatos).reset_index(drop=True)
    if len(candidatos) < n_antes:
        avisos.append(f"Se quitaron {n_antes - len(candidatos)} picks redundantes (mismo partido, mercado y lado a "
                   "otra línea): queda el de mejor valor contra su cuota, o el de más fuerza si no hay cuota.")

    forma_local = forma_visita = alerta_365 = None
    if not candidatos.empty:
        forma_local, forma_visita = team_form_columns(candidatos)
        # Alarma 365 (pedido del usuario): el pick contra las cifras de 365scores.
        from src import pregame_stats
        alerta_365 = pd.Series("", index=candidatos.index)
        for code, grupo in candidatos.groupby("competition"):
            if code not in scores365.COMPETITION_IDS:
                continue
            partidos = tuple(dict.fromkeys(
                (r.home_team, r.away_team, r.utc_date, r.home_team_short, r.away_team_short)
                for r in grupo.itertuples()))
            try:
                ids_365, stats_365 = load_pregame_stats(code, partidos)
            except Exception:
                continue
            for i, r in grupo.iterrows():
                d = pregame_stats.for_match(stats_365, ids_365.get((r["home_team"], r["away_team"], r["utc_date"])))
                alerta_365.at[i] = pregame_stats.alarm(d, r["mercado"], r["pick"], r["home_team"], r["away_team"],
                                                       r.get("home_team_short") or "", r.get("away_team_short") or "")
    return {"dia": dia, "candidatos": candidatos, "totales": totales, "especiales": especiales,
            "restante": restante, "avisos": avisos, "forma_local": forma_local,
            "forma_visita": forma_visita, "alerta_365": alerta_365}


# ============================== PESTAÑA: TIPS ==============================
with tab_tips:
    st.title("💡 Tips de hoy")
    if "tips_banca" not in st.session_state:
        try:
            st.session_state["tips_banca"] = max(10_000, int(st.query_params.get("banca", 100_000)))
        except ValueError:
            st.session_state["tips_banca"] = 100_000
    hoy_col = datetime.now(BOGOTA_TZ).date()
    col_banca, col_fecha, col_op = st.columns([1.4, 1, 0.8], vertical_alignment="bottom")
    banca = col_banca.number_input(
        "💰 Tu banca (COP)", min_value=10_000, step=10_000, key="tips_banca", on_change=_guardar_banca,
        help="Lo único que tienes que llenar: el dinero que tienes hoy para apostar. El plan calcula cuánto va en cada apuesta.")
    fecha_tips = col_fecha.date_input("📅 Día", value=hoy_col, key="tips_fecha")
    with col_op.popover("⚙️ Opciones", width="stretch"):
        solo_colombia = st.toggle(
            "Solo casas que operan en Colombia", value=True, key="tips_solo_co",
            help="Betsson, Codere, 1xBet, bwin, Betway, Stake... — cuotas de sus sitios europeos, "
                 "parecidas pero no idénticas a las de Colombia.")
        if "tips_forma" not in st.session_state:
            st.session_state["tips_forma"] = st.query_params.get("forma") == "sencillas"
        sencillas = st.toggle(
            "Sencillas con cuota menor de 2", key="tips_forma", on_change=_guardar_forma,
            help="No junta apuestas en dobles y deja solo cuotas menores de 2: aciertas más seguido, pero cada acierto paga menos.")
    expuesto_prepartido = 0.0  # fracción de la banca ya sugerida antes del inicio (tope diario compartido)

    # Reunir todas las ligas del día es pesado la primera vez (varias APIs con
    # límite de peticiones), y Streamlit ejecuta todas las pestañas en cada
    # interacción — por eso solo arranca a pedido.
    # Sin st.rerun(): el análisis se dibuja en la misma ejecución del clic —
    # un rerun forzado devolvía la vista a la pestaña "Jornada".
    # Pedido del usuario (dic-2026): 90', 1er tiempo y en vivo como subpestañas.
    # En vivo no depende del botón de análisis.
    sub_90, sub_1t, sub_vivo = st.tabs(["⚽ 90 minutos", "⏱️ 1er tiempo", "🔴 En vivo"])
    with sub_90:
        from src import bank_plan, oddspapi, value_feed

        # El plan no depende del análisis pesado de abajo: sale de comparar casas.
        buscar = st.button("🎯 Buscar las apuestas del día", type="primary", key="tips_buscar",
                           help="Compara las cuotas de Rushbet y BWIN con el precio justo de Pinnacle. Mejor unas 3 horas antes "
                                "de los partidos, y otra vez cerca del inicio.")
        clave_plan = (fecha_tips.isoformat(), bool(solo_colombia))
        guardado = st.session_state.get("tips_plan_cache")
        vencido = bool(guardado and guardado["hora"]) and (
            datetime.now(timezone.utc) - to_bogota(guardado["hora"]) > pd.Timedelta(hours=value_feed.MAX_FAIR_AGE_HOURS))
        if buscar or not guardado or guardado["clave"] != clave_plan or vencido:
            with st.spinner("Comparando casas..."):
                op_, hora_, aviso_ = _opciones_con_ventaja(*clave_plan, buscar=buscar)
            guardado = {"clave": clave_plan, "opciones": op_, "hora": hora_, "aviso": aviso_}
            st.session_state["tips_plan_cache"] = guardado
        if guardado["aviso"]:
            st.caption(f"⚠ {guardado['aviso']}")
        if guardado["hora"]:
            apuestas_plan = bank_plan.plan(guardado["opciones"], float(banca), singles=sencillas)
            expuesto_prepartido = sum(b.stake for b in apuestas_plan) / banca
            if sencillas:
                st.caption("Modo: **sencillas con cuota menor de 2**. Se cambia en ⚙️ Opciones.")
            render_bank_plan(apuestas_plan, float(banca), guardado["hora"],
                             bool(bank_plan.best_per_match(guardado["opciones"], sencillas)))
            _reemplazos(guardado["opciones"], float(banca), sencillas, guardado["hora"])
            if fecha_tips >= hoy_col:
                # Con una banca de referencia: el historial es público y la del usuario no debe verse.
                # Las dos formas, sin importar cuál mira: así se pueden comparar.
                for nombre_, solas_ in ((bank_plan.PLAN_NAME, False), (bank_plan.SINGLES_NAME, True)):
                    tips_log.record(fecha_tips.isoformat(), nombre_, bank_plan.tickets(
                        bank_plan.plan(guardado["opciones"], bank_plan.REFERENCE_BANK, singles=solas_)), "app")
        elif not oddspapi.api_key():
            st.warning("Falta la clave de OddsPapi (ODDSPAPI_KEY) para comparar casas y armar el plan.")
        elif not guardado["aviso"]:
            st.caption("Pulsa el botón y te digo cuánto apostar y en qué. Si no hay ventaja, la respuesta es $0. Hazlo el mismo día, unas 3 horas antes del primer partido: las cuotas de tarjetas y córners salen tarde.")
        _conteo_planes()
        ayuda(titulo="ℹ️ Cómo funciona el plan de banca", texto=_md(bank_plan.HELP))
        st.divider()
        st.subheader("📊 Combinadas por estadística y tabla para armar la tuya")
        if not st.session_state.get("tips_on"):
            if st.button("🔎 Analizar partidos del día", key="tips_analizar"):
                st.session_state["tips_on"] = True
            else:
                st.caption("La primera vez puede tardar 1-3 minutos (junta todas las ligas); luego queda en caché.")
        else:
            # El análisis queda guardado en la sesión: los clics en las tablas (aquí o
            # en Jornada) ya no lo repiten. Este botón lo rehace con cuotas frescas.
            if st.button("🔄 Volver a analizar (cuotas nuevas)", key="tips_reanalizar"):
                st.session_state.pop("tips_cache", None)
    if st.session_state.get("tips_on"):
        with sub_90:
            clave_cache = (fecha_tips.isoformat(), bool(solo_colombia))
            cache_tips = st.session_state.get("tips_cache")
            if not cache_tips or cache_tips["clave"] != clave_cache:
                cache_tips = {"clave": clave_cache, **_analizar_tips(fecha_tips, solo_colombia)}
                st.session_state["tips_cache"] = cache_tips
            dia, totales, especiales, restante = (cache_tips[k] for k in ("dia", "totales", "especiales", "restante"))
            candidatos = cache_tips["candidatos"].copy()
            forma_local, forma_visita, alerta_365 = (cache_tips[k] for k in ("forma_local", "forma_visita", "alerta_365"))
            for aviso in cache_tips["avisos"]:
                st.caption(aviso)

            st.caption(f"{len(dia)} partidos por jugar ese día · {len(candidatos)} picks con ≥{MIN_MODEL_PROB:.0%} "
                       "(goles y resultado solo en partidos sin baja confianza; estadísticas en todos)"
                       + (f" (incluye {len(totales)} de corners/tarjetas)" if not totales.empty else "")
                       + (f" (incluye {len(especiales)} de mercados especiales, ver 🧪 Avanzada)"
                          if not especiales.empty else "") + ".")

            zona_combinadas = st.container()  # las sugerencias van antes que la tabla
            if dia.empty:
                st.info("No hay partidos por jugar ese día en las competiciones que sigue el proyecto.")
            elif candidatos.empty:
                st.warning(
                    "🚫 **Hoy no hay opciones de muy bajo riesgo.** Ningún pick llega al "
                    f"{MIN_MODEL_PROB:.0%} en partidos con datos suficientes. Recomendación: no apostar — "
                    "este día no cuenta para la meta."
                )
            else:
                if restante is not None:
                    st.caption(f"Créditos de The Odds API restantes este mes: {restante}")

                # --- Tabla editable: la cuota manual manda sobre la automática ---
                n_alertas = int((alerta_365 != "").sum())
                if n_alertas:
                    st.warning(f"⚠ {n_alertas} pick(s) van en contra de las estadísticas de 365scores: mira la columna "
                               "'Alerta 365' antes de apostar.")
                # "Más …" bajo su mercado principal del mismo partido (pedido del usuario,
                # nov-2026): tres tablas. (1) Picks, solo lectura: clic en "▸ Tarjetas"
                # (o Corners, Faltas, Tiros al arco, Fueras de juego) abre (2) una tabla
                # de detalle debajo con el "Más …" de ese partido. (3) Cuotas de tu casa,
                # editable (Streamlit solo detecta clics en tablas de solo lectura). Un
                # "Más …" sin fila principal en el partido va en la tabla de picks. Las
                # cuotas manuales se guardan por pick, no por posición de fila.
                mas_de = {"Más tarjetas": ("Tarjetas",), "Más corners": ("Corners",), "Más faltas": ("Faltas",),
                          "Más tiros al arco": ("Tiros al arco", "Tiros al arco por equipo"),
                          "Más fueras de juego": ("Fueras de juego",)}
                clave_partido = (candidatos["home_team"].astype(str) + "|" + candidatos["away_team"].astype(str) + "|"
                                 + candidatos["utc_date"].astype(str))
                pick_id = clave_partido + "|" + candidatos["mercado"].astype(str) + "|" + candidatos["pick"].astype(str)
                padre = {}  # índice del "Más …" -> índice de su fila principal
                for i, r in candidatos[candidatos["mercado"].isin(list(mas_de))].iterrows():
                    mismos = candidatos[(clave_partido == clave_partido[i]) & candidatos["mercado"].isin(mas_de[r["mercado"]])]
                    if not mismos.empty:
                        padre[i] = mismos.index[0]
                hijos: dict = {}
                for h, p in padre.items():
                    hijos.setdefault(p, []).append(h)
                fecha_k = fecha_tips.isoformat()
                estado_tips = st.session_state.setdefault(f"tips_ui_{fecha_k}", {})
                for k_, v_ in {"detalle": None, "manual": {}, "ver": 0, "orden": [], "orden_tabla": [],
                               "n_tabla": 0}.items():
                    estado_tips.setdefault(k_, v_)
                # 1) Clic en una celda de la tabla de picks (corrida anterior): en la
                #    columna "Mercado" de una fila con ▸ abre (o cierra) su detalle abajo.
                #    Se lee al inicio y se cambia la key: así no hace falta st.rerun()
                #    (que devolvía la vista a la pestaña Jornada).
                # La key no cambia: la tabla conserva su posición y orden. Cada cambio
                # de selección se compara con el anterior (deseleccionar = cerrar).
                clave_tabla_prev = f"tips_tabla_{fecha_k}_{estado_tips['n_tabla']}"
                seleccion = (st.session_state.get(clave_tabla_prev) or {}).get("selection") or {}
                celdas = [tuple(c) for c in (seleccion.get("cells") or [])]
                # Clic en "Mercado" (▸) abre/cierra el detalle; clic en "Cuota manual"
                # abre debajo la casilla para escribir la cuota de ese pick (pedido del
                # usuario: sin una segunda tabla que repetía los mismos picks).
                estado_tips.setdefault("editar", None)
                estado_tips.setdefault("n_det", 0)
                for clave_prev, orden_prev, contador in (
                        (clave_tabla_prev, estado_tips["orden_tabla"], "n_tabla"),
                        (f"tips_det_{fecha_k}_{estado_tips['n_det']}", estado_tips.get("orden_det", []), "n_det")):
                    sel_prev = (st.session_state.get(clave_prev) or {}).get("selection") or {}
                    celdas_prev = [tuple(c) for c in (sel_prev.get("cells") or [])]
                    if not celdas_prev or not (0 <= int(celdas_prev[0][0]) < len(orden_prev)):
                        continue
                    fila_sel, col_sel = celdas_prev[0]
                    pid = orden_prev[int(fila_sel)]
                    if col_sel == "Mercado" and contador == "n_tabla":
                        estado_tips["detalle"] = None if estado_tips["detalle"] == pid else pid
                    elif col_sel == "Cuota manual":
                        estado_tips["editar"] = None if estado_tips["editar"] == pid else pid
                    elif col_sel == "Alerta 365":
                        estado_tips["alerta"] = None if estado_tips.get("alerta") == pid else pid
                    else:
                        continue
                    st.session_state.pop(clave_prev, None)
                    estado_tips[contador] += 1  # tabla sin selección; mantener_scroll restaura la posición

                tabla = candidatos.loc[[i for i in candidatos.index if i not in padre]]
                # Orden por defecto (pedido del usuario): hora de menor a mayor y partido.
                tabla = tabla.assign(_t=pd.to_datetime(tabla["utc_date"], utc=True, errors="coerce"))                 .sort_values(["_t", "partido"], kind="stable").drop(columns="_t")
                estado_tips["orden_tabla"] = [pick_id[i] for i in tabla.index]
                abierto = next((i for i in tabla.index if i in hijos and pick_id[i] == estado_tips["detalle"]), None)
                if abierto is None:
                    estado_tips["detalle"] = None
                detalle = candidatos.loc[hijos[abierto]] if abierto is not None else candidatos.iloc[0:0]

                from src import value_feed
                justo_ = value_feed.fair_lookup(value_feed.fresh(value_feed.load()))
                prob_justa = pd.Series([justo_(r.competition, r.home_team, r.away_team, r.utc_date, r.mercado, r.pick)
                                        for r in candidatos.itertuples()], index=candidatos.index, dtype="float")

                # Primero lo que se mira para armar una combinada (dic-2026): porcentaje, fuerza y cuota.
                ORDEN_PICKS = ["Partido", "Hora", "Mercado", "Pick", "Prob. modelo", "Fuerza en la liga", "Fuerza (pts)",
                               "Mejor cuota", "A la larga", "Casa", "Cuota manual", "Fortaleza local",
                               "Fortaleza visitante", "Alerta 365", "Cuota justa", "Liga", "Qué significa"]

                def _tabla_picks(d: pd.DataFrame, con_flechas: bool) -> pd.DataFrame:
                    cuota_ = pd.Series([estado_tips["manual"].get(pick_id[i]) for i in d.index], index=d.index, dtype="float")
                    cuota_manual_ = cuota_.notna()
                    cuota_ = cuota_.fillna(pd.to_numeric(d["cuota_auto"], errors="coerce"))
                    return pd.DataFrame({
                        "Partido": d["partido"],
                        "Liga": d["competition_name"],
                        "Hora": d["utc_date"].map(format_bogota),
                        # Flecha al inicio, como en la Jornada: ▸ cerrado, ▾ abierto.
                        "Mercado": [f"{'▾' if i == abierto else '▸'} {m}" if con_flechas and i in hijos else m
                                    for i, m in zip(d.index, d["mercado"])],
                        "Pick": d["pick"],
                        "Prob. modelo": (d["prob_modelo"] * 100).round(0),
                        "Fuerza en la liga": strength_marks(d),
                        # Número al lado de la etiqueta: el texto con emoji no ordena bien.
                        "Fuerza (pts)": strength_values(d).round(0),
                        "Fortaleza local": forma_local.reindex(d.index),
                        "Fortaleza visitante": forma_visita.reindex(d.index),
                        # Solo el símbolo (pedido del usuario); el detalle sale al hacer clic.
                        "Alerta 365": ["⚠" if t else "" for t in alerta_365.reindex(d.index).fillna("")],
                        "Cuota justa": d["cuota_justa"],
                        "Mejor cuota": pd.to_numeric(d["cuota_auto"], errors="coerce").astype(float),
                        "Casa": d["casa"],
                        # Córners y tarjetas, solo con cuota manual: la de 365scores casi nunca es la de BWIN.
                        "A la larga": ((cuota_.where(~d["mercado"].isin(value_feed.STATS) | cuota_manual_) * prob_justa.reindex(d.index) - 1) * 100).round(1),
                        "Cuota manual": [f"{estado_tips['manual'][pick_id[i]]:.2f}" if pick_id[i] in estado_tips["manual"]
                                         else "✎" for i in d.index],
                        "Qué significa": (d["explicacion"].fillna("") if "explicacion" in d
                                          else pd.Series([""] * len(d), index=d.index)),
                    }, index=d.index)[ORDEN_PICKS]

                config_picks = {
                    "Partido": st.column_config.Column(pinned=True),
                    "Mercado": st.column_config.Column(
                        help="▸ = tiene un pick 'Más …' (qué equipo supera al rival): clic en esta celda para verlo en "
                             "una tabla debajo; otro clic (▾) la cierra."),
                    "Fuerza en la liga": st.column_config.Column(help=FUERZA_TIPS_AYUDA),
                    "Fuerza (pts)": st.column_config.NumberColumn(
                        format="%+.0f", width="small",
                        help="La fuerza en la liga como número: clic en este encabezado para ordenar de mayor a menor "
                             "(o de menor a mayor)."),
                    "Fortaleza local": st.column_config.Column(help=FORMA_TIPS_AYUDA),
                    "Fortaleza visitante": st.column_config.Column(help=FORMA_TIPS_AYUDA),
                    "Alerta 365": st.column_config.Column(
                        width="small", help="⚠ = el pick va en contra de las cifras de 365scores: clic en el ⚠ para ver "
                                            "el detalle arriba de la tabla. " + ALERTA_365_AYUDA),
                    "Qué significa": st.column_config.Column(
                        width="large", help="Solo en los mercados especiales (vista 🧪 Avanzada)."),
                    "Prob. modelo": st.column_config.NumberColumn(format="%.0f%%"),
                    "Mejor cuota": st.column_config.NumberColumn(format="%.2f"),
                    "A la larga": st.column_config.NumberColumn(
                        format="%+.1f%%", help="Lo que ganas o pierdes en promedio por peso apostado a esa cuota (la tuya si la "
                                               "escribiste), contra el precio justo de Pinnacle. Vacío = sin precio reciente para comparar; "
                                               "en córners y tarjetas hace falta escribir tu cuota."),
                    "Cuota manual": st.column_config.Column(
                        help="Clic en esta celda para escribir la cuota de tu casa (aparece una casilla debajo)."),
                }
                st.markdown("**🧰 Arma la tuya**")
                if hijos:
                    st.caption("👆 Clic en una celda **▸** de 'Mercado' para ver debajo su detalle (▾ = abierto).",
                               help="Las filas de Tarjetas, Corners, Faltas, Tiros al arco y Fueras de juego con ▸ "
                                    "tienen un pick 'Más …' (qué equipo supera al rival); otro clic en la misma celda "
                                    "cierra el detalle.")
                # Detalle de la alerta 365 del pick elegido (clic en su ⚠).
                alerta_i = next((i for i in candidatos.index if pick_id[i] == estado_tips.get("alerta")), None)
                if alerta_i is not None and alerta_365.get(alerta_i):
                    r_a = candidatos.loc[alerta_i]
                    st.warning(f"**{r_a['partido']} · {r_a['mercado']} · {r_a['pick']}** — "
                               f"{alerta_365[alerta_i].replace('⚠ ', '')} · _otro clic en el ⚠ lo cierra_")
                # Casilla para la cuota del pick elegido (clic en su celda "Cuota manual"):
                # va ANTES de la tabla para que al Guardar la tabla ya muestre la cuota.
                edit_i = next((i for i in candidatos.index if pick_id[i] == estado_tips["editar"]), None)
                if edit_i is not None:
                    r_e = candidatos.loc[edit_i]
                    with st.container(border=True):
                        st.markdown(f"✍️ **Cuota de tu casa** · {r_e['partido']} · {r_e['mercado']} · {r_e['pick']}")
                        c_in, c_ok, c_del = st.columns([2, 1, 1])
                        # Sin max_value a propósito: recortaría un error de tipeo (136)
                        # a un valor que parece real (20); value_tips lo marca.
                        valor_e = c_in.number_input(
                            "Cuota decimal (ej. 1,45)", min_value=1.01, step=0.01, format="%.2f",
                            value=float(estado_tips["manual"].get(pick_id[edit_i], 0) or
                                        (pd.to_numeric(r_e.get("cuota_auto"), errors="coerce") if
                                         pd.notna(pd.to_numeric(r_e.get("cuota_auto"), errors="coerce")) else 1.5)),
                            key=f"tips_cuota_in_{pick_id[edit_i]}", label_visibility="collapsed")
                        # on_click: el estado cambia ANTES de redibujar (la casilla se
                        # cierra y la tabla ya muestra la cuota en el mismo clic).
                        def _guardar_cuota(pid=pick_id[edit_i], clave_in=f"tips_cuota_in_{pick_id[edit_i]}"):
                            estado_tips["manual"][pid] = float(st.session_state[clave_in])
                            estado_tips["editar"] = None

                        def _borrar_cuota(pid=pick_id[edit_i]):
                            estado_tips["manual"].pop(pid, None)
                            estado_tips["editar"] = None

                        c_ok.button("Guardar", key=f"tips_cuota_ok_{pick_id[edit_i]}", type="primary",
                                    on_click=_guardar_cuota)
                        c_del.button("Borrar", key=f"tips_cuota_del_{pick_id[edit_i]}", on_click=_borrar_cuota)
                st.dataframe(_tabla_picks(tabla, True), hide_index=True, width="stretch",
                             key=f"tips_tabla_{fecha_k}_{estado_tips['n_tabla']}",
                             on_select="rerun", selection_mode="single-cell", column_config=config_picks)
                mantener_scroll(f"tips_tabla_{fecha_k}_", estado_tips["n_tabla"])
                if abierto is not None:
                    st.markdown(f"**↳ Detalle: {candidatos.at[abierto, 'partido']} · {candidatos.at[abierto, 'mercado']}** "
                                "— qué equipo supera al rival en ese mercado")
                    estado_tips["orden_det"] = [pick_id[i] for i in detalle.index]
                    st.dataframe(_tabla_picks(detalle, False), hide_index=True, width="stretch",
                                 key=f"tips_det_{fecha_k}_{estado_tips['n_det']}", on_select="rerun",
                                 selection_mode="single-cell", column_config=config_picks)

                n_escritas = sum(1 for i in candidatos.index if pick_id[i] in estado_tips["manual"])
                if n_escritas:
                    st.caption(f"✍️ {n_escritas} cuota(s) de tu casa escrita(s): se usan en vez de la mejor cuota.")

                manual = pd.Series([estado_tips["manual"].get(pick_id[i]) for i in candidatos.index],
                                   index=candidatos.index, dtype="float")
                auto = pd.to_numeric(candidatos["cuota_auto"], errors="coerce")
                # Una cuota manual fuera de rango NO cae a la automática en silencio:
                # queda marcada como inválida para que se corrija a la vista.
                candidatos["cuota"] = manual.where(manual.notna(), auto)
            # Combinadas entre TODAS las ligas del día (la de "Jornada" solo combina
            # partidos de una misma liga y jornada).
            if not dia.empty:
                with zona_combinadas:
                    combinadas_dia, avisos_dia = parlays_with_real_odds(
                        dia, only_colombia=solo_colombia, extra_legs=legs_from_candidates(candidatos))
                    render_parlays(combinadas_dia, avisos=avisos_dia)
                if fecha_tips >= hoy_col:
                    for nivel in sorted({c.risk for c in combinadas_dia}):
                        tips_log.record(fecha_tips.isoformat(), f"Combinada del día · {nivel}",
                                        tips_log.tickets_from_parlays([c for c in combinadas_dia if c.risk == nivel],
                                                                      dia, 100_000.0), "app")

        with sub_1t:
            # ------------------------- Tips del 1er TIEMPO -------------------------
            # Pedido del usuario (dic-2026): los mismos tips de 90' pero para el 1T,
            # con su cuota (BWIN del 1T si la hay), probabilidad y riesgo.
            if not dia.empty:
                st.subheader("⏱️ Tips del 1er tiempo")
                from src.value_tips import first_half_candidates
                try:
                    medio = first_half_candidates(dia, lambda r: load_bwin_special_lines(
                        r["competition"], r["home_team"], r["away_team"], r["utc_date"]))
                except Exception as e:
                    st.caption(f"⚠ 1er tiempo: {e}")
                    medio = pd.DataFrame()
                if medio.empty:
                    st.caption("Ningún pick del 1er tiempo llega al 65% en los partidos del día.")
                else:
                    ev_1t = evaluate(medio, float(banca))
                    ev_1t = ev_1t.assign(_t=pd.to_datetime(ev_1t["utc_date"], utc=True, errors="coerce"))                     .sort_values(["_t", "partido"], kind="stable")
                    st.dataframe(pd.DataFrame({
                        "Partido": ev_1t["partido"], "Hora": ev_1t["utc_date"].map(format_bogota),
                        "Goles esp. 1T": ev_1t["goles_1t"], "Mercado": ev_1t["mercado"], "Pick": ev_1t["pick"],
                        "Prob. modelo": (ev_1t["prob_modelo"] * 100).round(0),
                        "Riesgo": ((1 - ev_1t["prob_modelo"]) * 100).round(0),
                        "Cuota justa": ev_1t["cuota_justa"],
                        "Cuota BWIN": pd.to_numeric(ev_1t["cuota"], errors="coerce"),
                        "Valor": (pd.to_numeric(ev_1t["valor"], errors="coerce") * 100).round(1),
                        "Estado": ev_1t["estado"],
                    }), hide_index=True, width="stretch",
                        column_config={
                            "Partido": st.column_config.Column(pinned=True),
                            "Prob. modelo": st.column_config.NumberColumn(format="%.0f%%"),
                            "Riesgo": st.column_config.NumberColumn(
                                format="%.0f%%", help="Probabilidad de perder el pick según el modelo (100% − prob.)."),
                            "Cuota BWIN": st.column_config.NumberColumn(format="%.2f"),
                            "Valor": st.column_config.NumberColumn(format="%+.1f%%"),
                        })
                    ayuda(titulo="ℹ️ Cómo leer esto · 1er tiempo", texto=(
                        "Goles esperados de cada equipo solo en el 1er tiempo (modelo por tiempo) y, de ahí, la "
                        "probabilidad de cada mercado del 1T. **Riesgo** = probabilidad de perder. BWIN publica cuota del "
                        "1T solo para resultado y goles (0.5 / 1.5 / 2.5); el resto (doble oportunidad, empate no válido, "
                        "ambos marcan) sale 'Falta cuota': compáralo con la cuota de tu casa contra la 'Cuota justa'. "
                        "El modelo del 1T no tiene todavía una recalibración propia: tómalo con más cautela que los de 90'."))

    if not st.session_state.get("tips_on"):
        with sub_1t:
            st.caption("Pulsa «🔎 Analizar partidos del día» en la subpestaña ⚽ 90 minutos.")

    # Al final de la subpestaña, después de las combinadas (pedido del usuario, dic-2026).
    with sub_90:
        st.divider()
        with st.expander("🌍 Ligas poco conocidas: fortalezas y debilidades", expanded=False):
            render_plan_leagues(fecha_tips.isoformat())

    with sub_vivo:
        # ------------------------- Tips EN VIVO (BWIN) -------------------------
        # Misma regla de valor, con la probabilidad ajustada en vivo (la misma de
        # la pestaña "En vivo") y la cuota en vivo de BWIN vía 365scores. No
        # depende del botón de arriba: es liviano (reutiliza las cachés de "En vivo").
        st.subheader("🔴 Tips en vivo (BWIN)")
        live_refresh_button("refresh_tips_vivo")
        try:
            vivos = load_live_matches(tuple(config.COMPETITIONS.keys()))
        except Exception:
            vivos = pd.DataFrame()
        if vivos.empty:
            st.caption("No hay partidos en juego ahora mismo.")
        else:
            try:
                cuotas_en_vivo = load_live_odds(tuple(sorted(set(vivos["competition"]))))
            except Exception:
                cuotas_en_vivo = []
            if live_data_time(cuotas_en_vivo):
                st.caption(f"Cuotas BWIN de las {live_data_time(cuotas_en_vivo)}.")
            entradas, sin_ancla, sin_cuota = [], 0, 0
            for _, row in vivos.iterrows():
                row, evento, stats_365 = live_event_state(row, cuotas_en_vivo)
                ajuste, ancla, _ = live_adjustment(row, stats_365)
                if not ajuste:
                    continue
                if not ancla:
                    sin_ancla += 1
                    continue
                if not evento:
                    sin_cuota += 1
                    continue
                entradas.append({
                    "competition": row.competition, "competition_name": row.competition_name,
                    "utc_date": row.utc_date, "home_team": row.home_team, "away_team": row.away_team,
                    "en_vivo": f"{row.minuto_estimado}' · {row.home_goals}-{row.away_goals}",
                    "probs": {
                        "home_win": ajuste["home_win"], "draw": ajuste["draw"], "away_win": ajuste["away_win"],
                        "over_2_5": ajuste["over_2_5"], "under_2_5": ajuste["under_2_5"],
                        "dc_1x": ajuste["home_win"] + ajuste["draw"], "dc_x2": ajuste["away_win"] + ajuste["draw"],
                    },
                    "odds": {k: precio[0] for k in odds_api.PRICE_KEYS if (precio := odds_api.row_price(evento, k))},
                })
            candidatos_vivo = live_candidate_picks(entradas)
            avisos_vivo = []
            if sin_ancla:
                avisos_vivo.append(f"{sin_ancla} partido(s) sin cuota previa guardada (el ajuste no está anclado "
                                   "al mercado): no se recomiendan")
            if sin_cuota:
                avisos_vivo.append(f"{sin_cuota} partido(s) sin cuota en vivo de BWIN ahora")
            if candidatos_vivo.empty:
                st.info(f"Ningún pick en vivo llega al {MIN_MODEL_PROB:.0%} de probabilidad en este momento "
                        f"({len(vivos)} partido(s) en juego).")
            else:
                candidatos_vivo["cuota"] = pd.to_numeric(candidatos_vivo["cuota_auto"], errors="coerce")
                evaluado_vivo = evaluate(candidatos_vivo, float(banca),
                                         max_exposure=MAX_DAILY_EXPOSURE - expuesto_prepartido,
                                         model_weight=LIVE_MODEL_WEIGHT)
                tips_log.record(datetime.now(BOGOTA_TZ).date().isoformat(), "En vivo",
                                tips_log.tickets_from_singles(evaluado_vivo), "app")
                orden = {"Apostar": 0, "Sin valor": 1, "Otro pick del mismo partido": 2}
                evaluado_vivo = evaluado_vivo.assign(_o=evaluado_vivo["estado"].map(orden).fillna(3))                 .sort_values(["_o", "valor"], ascending=[True, False])
                n_apostar = int((evaluado_vivo["monto"] > 0).sum())
                if n_apostar:
                    st.success(f"✅ {n_apostar} apuesta(s) en vivo con valor ahora mismo")
                else:
                    st.warning("🚫 Ningún pick en vivo paga lo suficiente para su riesgo ahora: no apostar.")
                st.dataframe(
                    pd.DataFrame({
                        "Partido": evaluado_vivo["partido"],
                        "En vivo": evaluado_vivo["en_vivo"],
                        "Mercado": evaluado_vivo["mercado"],
                        "Pick": evaluado_vivo["pick"],
                        "Prob. en vivo": (evaluado_vivo["prob_modelo"] * 100).round(0),
                        "Cuota justa": evaluado_vivo["cuota_justa"],
                        "Cuota BWIN": evaluado_vivo["cuota"].round(2),
                        "Valor": (evaluado_vivo["valor"] * 100).round(1),
                        "Acción": evaluado_vivo["estado"],
                        "Apostar": evaluado_vivo["monto"],
                        "Recibes si acierta": (evaluado_vivo["monto"] * evaluado_vivo["cuota"].fillna(0)).round(0),
                        "Ganancia neta": evaluado_vivo["ganancia"],
                    }),
                    hide_index=True, width="stretch",
                    column_config={
                        "Partido": st.column_config.Column(pinned=True),
                        "Qué significa": st.column_config.Column(
                            width="large", help="Solo en los mercados especiales (vista 🧪 Avanzada)."),
                        "Prob. en vivo": st.column_config.NumberColumn(format="%.0f%%"),
                        "Valor": st.column_config.NumberColumn(format="%+.1f%%"),
                        "Apostar": st.column_config.NumberColumn(format="$%d"),
                        "Recibes si acierta": st.column_config.NumberColumn(format="$%d"),
                        "Ganancia neta": st.column_config.NumberColumn(format="$%d"),
                    },
                )
                ayuda(titulo="ℹ️ Cómo leer esto · ajuste en vivo", texto=
                    "🧪 Experimental: el ajuste en vivo todavía no se validó contra el mercado, así que acá el "
                    f"modelo pesa solo {LIVE_MODEL_WEIGHT:.0%} y la cuota {1 - LIVE_MODEL_WEIGHT:.0%} al calcular el "
                    "valor. La cuota en vivo cambia en segundos: confirma en BWIN que siga igual o mejor antes de "
                    "apostar. 'Cuota justa' = la mínima para no perder plata a la larga según el modelo. "
                    "El tope de 20% diario se comparte con los tips prepartido."
                )
            if avisos_vivo:
                st.caption(" · ".join(avisos_vivo))


# ============================== PESTAÑA: REPORTES ==============================


@st.cache_data(ttl=600, show_spinner="Actualizando resultados de los tips...")
def load_reports_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(log de predicciones, log de tips). Antes resuelve los tips pendientes
    con los marcadores finales de 365scores (gratis), como mucho cada 10 min."""
    tips_log.resolve()
    same_day.resolve_finished()  # las del día, sin esperar a la tarea de los lunes
    pred = config.ROOT_DIR / "data" / "tracking" / "predictions_log.csv"
    return (pd.read_csv(pred) if pred.exists() else pd.DataFrame()), tips_log.load()


def _bars_vs_expected(tabla: pd.DataFrame, categoria: str, titulo: str, horizontal: bool = True):
    """Barras de % de acierto real con una marca del % esperado por el modelo."""
    base = alt.Chart(tabla)
    tooltip = [alt.Tooltip(f"{categoria}:{'T' if not horizontal else 'N'}", title=titulo),
               alt.Tooltip("predicciones:Q", title="Predicciones"),
               alt.Tooltip("acierto_pct:Q", title="Acierto real %", format=".0f"),
               alt.Tooltip("esperado_pct:Q", title="Esperado %", format=".0f")]
    if horizontal:
        orden = alt.EncodingSortField(field="acierto_pct", order="descending")
        barras = base.mark_bar(color=COLOR_REAL, cornerRadiusEnd=4, height=14).encode(
            y=alt.Y(f"{categoria}:N", sort=orden, title=None),
            x=alt.X("acierto_pct:Q", title="% de acierto", scale=alt.Scale(domain=[0, 100])), tooltip=tooltip)
        marca = base.mark_tick(color=COLOR_ESPERADO, thickness=3, size=18).encode(
            y=alt.Y(f"{categoria}:N", sort=orden), x="esperado_pct:Q", tooltip=tooltip)
        alto = alt.Step(30)  # alto por fila: un alto fijo se ignoraba y las barras se encimaban
    else:
        # Eje ordinal (solo los días con partidos): con eje de tiempo, los días
        # sin partidos dejaban huecos y las barras quedaban como líneas.
        barras = base.mark_bar(color=COLOR_REAL, cornerRadiusEnd=4).encode(
            x=alt.X("etiqueta_x:O", sort="ascending", title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("acierto_pct:Q", title="% de acierto", scale=alt.Scale(domain=[0, 100])), tooltip=tooltip)
        marca = base.mark_tick(color=COLOR_ESPERADO, thickness=3).encode(
            x=alt.X("etiqueta_x:O", sort="ascending"), y="esperado_pct:Q", tooltip=tooltip)
        alto = 260
    return (barras + marca).properties(height=alto)


MAX_TEAMS_CHART = 30
# Aclaración pedida tras una duda real (Deportivo 1-1 Levante, oct-2026): el
# mercado mide si ACERTÓ EL PICK del modelo, que puede ser Sí o No / más o menos.
PICK_NOTE = ("Cada mercado mide si acertó el **pick del modelo**, no si pasó el evento: en Ambos anotan el "
             "pick puede ser Sí o No (y en goles, más o menos de 2.5). Ej.: si el modelo dijo 'No' y quedó 1-1, "
             "es un fallo. El pick de cada partido se ve en 'Partidos del día'.")


def _diverging_bars(tabla: pd.DataFrame, categoria: str, titulo: str):
    """Barras de (real − esperado) alrededor de 0: azul = fortaleza, rojo = debilidad."""
    orden = alt.EncodingSortField(field="diferencia", order="descending")
    tope = max(10.0, float(tabla["diferencia"].abs().max()))
    barras = alt.Chart(tabla).mark_bar(cornerRadiusEnd=4, height=16).encode(
        y=alt.Y(f"{categoria}:N", sort=orden, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("diferencia:Q", title="Real − esperado (pts)", scale=alt.Scale(domain=[-tope, tope])),
        color=alt.condition("datum.diferencia >= 0", alt.value(COLOR_FUERTE), alt.value(COLOR_DEBIL)),
        tooltip=[alt.Tooltip(f"{categoria}:N", title=titulo), alt.Tooltip("predicciones:Q", title="Predicciones"),
                 alt.Tooltip("acierto_pct:Q", title="Acierto real %", format=".0f"),
                 alt.Tooltip("esperado_pct:Q", title="Esperado %", format=".0f"),
                 alt.Tooltip("diferencia:Q", title="Real − esperado (pts)", format="+.0f")],
    )
    cero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=COLOR_NEUTRO, strokeWidth=2).encode(x="x:Q")
    return (barras + cero).properties(height=alt.Step(24))


def _summary_table(tabla: pd.DataFrame, categoria: str, titulo: str) -> None:
    st.dataframe(
        tabla.rename(columns={categoria: titulo}), hide_index=True, width="stretch",
        column_config={
            "predicciones": st.column_config.NumberColumn("Predicciones"),
            "aciertos": st.column_config.NumberColumn("Aciertos"),
            "acierto_pct": st.column_config.NumberColumn("% acierto", format="%.0f%%"),
            "esperado_pct": st.column_config.NumberColumn("% esperado", format="%.0f%%",
                                                          help="Probabilidad que el modelo le daba a sus picks."),
            "diferencia": st.column_config.NumberColumn("Real − esperado", format="%+.0f pts",
                                                        help="Positivo = fortaleza; negativo = debilidad."),
        },
    )


def _render_detail(long: pd.DataFrame, caption: str | None = None) -> None:
    """Tabla de predicciones con el pick del modelo (para entender cada ✔/✘)."""
    detalle = reports.prediction_detail(long)
    if detalle.empty:
        st.caption("Sin predicciones para ese detalle.")
        return
    detalle["Liga"] = detalle["Liga"].map(lambda c: config.competition_name(c))
    st.dataframe(detalle, hide_index=True, width="stretch", column_config={
        "Prob.": st.column_config.NumberColumn("Prob. del pick", format="%.0f%%",
                                               help="Probabilidad que el modelo le daba a su pick."),
        "Pick del modelo": st.column_config.Column(
            help="Lo que predijo el modelo: Local/Empate/Visitante, 1X/X2, +2.5/-2.5, Sí/No, más/menos de la línea."),
    })
    if caption:
        st.caption(caption)


def _league_multiselect(container, label: str, opciones: list, key: str) -> list:
    """Multiselect de ligas que agrega solas las ligas NUEVAS a la selección:
    Streamlit recuerda la selección anterior de la sesión, y una liga agregada
    después (ej. la Liga BetPlay, oct-2026) quedaba sin marcar y no aparecía."""
    vistas_key = f"{key}__vistas"
    vistas = set(st.session_state.get(vistas_key, []))
    if key in st.session_state:
        nuevas = [c for c in opciones if c not in vistas]
        st.session_state[key] = [c for c in st.session_state[key] if c in opciones] + nuevas
    st.session_state[vistas_key] = list(opciones)
    return container.multiselect(label, opciones, default=None if key in st.session_state else opciones, key=key,
                                 format_func=lambda c: config.competition_name(c))


def _min_sample_slider(label: str, conteos: pd.Series, defecto: int, key: str, help: str | None = None,
                       container=None) -> int:
    """Slider de muestra mínima con el rango que de verdad hay en el filtro: de
    la menor a la mayor cantidad de predicciones (antes era fijo 1-30: con pocos
    días filtrados, el valor por defecto superaba a todos y la tabla quedaba vacía)."""
    piso = int(conteos.min()) if len(conteos) else 1
    tope = int(conteos.max()) if len(conteos) else 1
    if tope <= piso:
        return piso
    # Si el filtro cambió y el valor guardado quedó fuera del nuevo rango, se ajusta.
    if key in st.session_state:
        st.session_state[key] = min(max(st.session_state[key], piso), tope)
    return (container or st).slider(label, piso, tope, min(max(defecto, piso), tope), key=key, help=help)


def _render_strengths_map(datos: pd.DataFrame) -> None:
    st.markdown("**Mapa de fortalezas y debilidades — liga × mercado**")
    mapa = reports.summarize(datos, ["competition", "mercado"])
    # Por defecto 1 = todas las celdas con lo que haya en el rango (pedido del
    # usuario); el slider queda para ocultar las de muestra chica.
    # Siempre arranca en el mínimo real (pedido del usuario): clave nueva para que
    # una sesión que guardaba el valor viejo (8) no lo arrastre.
    min_celda = _min_sample_slider("Mínimo de predicciones por celda",
                                   mapa["predicciones"] if not mapa.empty else pd.Series(dtype=int), 1,
                                   "rep_min_celda_v2",
                                   help="Súbelo para ocultar celdas con pocas predicciones: ahí la diferencia "
                                        "es casi puro azar.")
    mapa = mapa[mapa["predicciones"] >= min_celda] if not mapa.empty else mapa
    if mapa.empty:
        st.caption("Ninguna combinación llega a ese mínimo en el filtro.")
        return
    mapa["liga"] = mapa["competition"].map(lambda c: config.competition_name(c))
    mapa["etiqueta"] = [f"{a:.0f}% · {n}" for a, n in zip(mapa["acierto_pct"], mapa["predicciones"])]
    tope = max(15.0, float(mapa["diferencia"].abs().max()))
    # Cuadrícula de celdas que se pueden cliquear (pedido del usuario: clic en una
    # celda = filtra el detalle de abajo). Es una tabla coloreada y no un gráfico
    # de Altair porque Streamlit no admite clics en gráficos de varias capas
    # (rectángulo + texto) y sin el texto se perdía el "% · cantidad" de cada celda.
    ligas_orden = sorted(mapa["liga"].unique())
    mercados_orden = [m for m in reports.MARKETS if m in set(mapa["mercado"])] + sorted(
        set(mapa["mercado"]) - set(reports.MARKETS))
    texto = (mapa.pivot(index="liga", columns="mercado", values="etiqueta")
             .reindex(index=ligas_orden, columns=mercados_orden).fillna(""))
    dif = (mapa.pivot(index="liga", columns="mercado", values="diferencia")
           .reindex(index=ligas_orden, columns=mercados_orden))
    texto.index.name = "Liga"
    colores = dif.apply(lambda col: col.map(lambda d: _diverging_cell_css(d, tope)))
    evento = st.dataframe(
        texto.style.apply(lambda _: colores, axis=None), width="stretch", key="rep_mapa_sel",
        on_select="rerun", selection_mode="single-cell",
        height=min(35 * (len(texto) + 1) + 3, 520),
        # Columnas angostas: que entren todos los mercados sin barra horizontal.
        column_config={"_index": st.column_config.Column("Liga", width=170),
                       **{m: st.column_config.Column(m, width=78) for m in texto.columns}})
    ayuda(titulo="ℹ️ Cómo leer esto · mapa de fortalezas", texto="Cada celda: % de acierto real · cantidad de predicciones. Azul = acierta más de lo que el "
               "modelo esperaba (fortaleza); rojo = menos (debilidad); gris = según lo esperado. "
               "**Haz clic en una celda** para ver abajo sus partidos.")

    celdas_det = [f"{l} · {m}" for l, m in zip(mapa["liga"], mapa["mercado"])]
    # La celda elegida en el mapa manda sobre el selector; solo cuando cambia,
    # para que el selector siga sirviendo si no se toca el mapa.
    marcadas = list(getattr(getattr(evento, "selection", None), "cells", None) or [])
    clic = None
    if marcadas:
        fila_pos, mercado_clic = marcadas[0]
        etiqueta_clic = f"{ligas_orden[int(fila_pos)]} · {mercado_clic}" if int(fila_pos) < len(ligas_orden) else None
        if etiqueta_clic in celdas_det:  # una celda vacía (sin predicciones) no filtra nada
            clic = etiqueta_clic
    if clic and clic != st.session_state.get("rep_celda_clic"):
        st.session_state["rep_celda_detalle"] = clic
    st.session_state["rep_celda_clic"] = clic
    if st.session_state.get("rep_celda_detalle") not in celdas_det:
        st.session_state.pop("rep_celda_detalle", None)
    celda = st.selectbox("Ver el detalle de predicciones de la celda", celdas_det, key="rep_celda_detalle",
                         help="Se llena solo al hacer clic en una celda del mapa; también se puede elegir aquí.")
    fila = mapa.iloc[celdas_det.index(celda)]
    _render_detail(datos[(datos["competition"] == fila["competition"]) & (datos["mercado"] == fila["mercado"])],
                   PICK_NOTE)

    st.markdown("**Real vs esperado por mercado**")
    por_mercado = reports.summarize(datos, ["mercado"])
    st.altair_chart(_bars_vs_expected(por_mercado, "mercado", "Mercado"), use_container_width=True)
    st.caption("Barra azul: % de acierto real · marca naranja: % que el modelo esperaba. Barra más allá de "
               "la marca = el modelo es más fuerte de lo que cree en ese mercado.")


RESULTADO_ICONO = {"acierto": "✔", "fallo": "✘", "devuelto": "↺", "pendiente": "·", "sin resultado": "?"}


def _render_slip_check() -> None:
    """Analiza un boleto ANTES de apostarlo (pedido del usuario, oct-2026)."""
    with st.expander("🔍 Analizar un cupón antes de apostar", expanded=True):
        st.caption("Pega el boleto que estás armando (BetPlay o bwin: pick, mercado, partido y cuota) y el modelo "
                   "te dice si cada selección y el combinado tienen sentido; si una no conviene, te propone otra opción del "
                   "mismo partido con cuota parecida. Nada se guarda.")
        texto = st.text_area("Boleto sin confirmar", height=160, key="mb_slip")
        # El resultado queda en la sesión mientras no cambie el texto: así no se
        # borra con cualquier otro clic de la página.
        if st.button("🔍 Analizar", key="mb_slip_btn", disabled=not texto.strip()):
            with st.spinner("Buscando los partidos y lo que dice el modelo..."):
                st.session_state["mb_slip_res"] = (texto, *my_bets.analyze_slip(texto))
        guardado = st.session_state.get("mb_slip_res")
        if not guardado or guardado[0] != texto:
            return
        _, piernas, res = guardado
        if piernas.empty:
            st.warning("No se reconoció ninguna selección: pega pick, mercado, partido ('Local - Visitante') y cuota.")
            return
        if res["factible"]:
            st.success("✅ **Factible**: todas las selecciones cumplen el plan y el combinado tiene valor contra la cuota.")
        else:
            st.error("⛔ **No recomendado** — " + "; ".join(res["motivos"]) + ".")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Cuota del boleto", f"{res['cuota']:.2f}" if res.get("cuota") else "-")
        k2.metric("Prob. según el modelo", f"{res['prob']:.0%}" if res.get("prob") else "-",
                  f"la casa dice {1 / res['cuota']:.0%}" if res.get("cuota") else None, delta_color="off")
        k3.metric("Cuota justa", f"{res['cuota_justa']:.2f}" if res.get("cuota_justa") else "-",
                  help="La cuota mínima para que el boleto no pierda plata a la larga, según el modelo.")
        k4.metric("Valor esperado", f"{res['valor_pct']:+.0f}%" if res.get("valor_pct") is not None else "-",
                  help="Con la misma regla de Tips (mitad modelo, mitad lo que dice la cuota). Positivo = paga más "
                       "de lo que vale.")
        tabla = piernas.assign(
            hora=piernas["inicio"].map(lambda x: format_bogota(x) if isinstance(x, str) else "-"),
            plan=piernas["motivos"].map(lambda m: "✅" if not m else "⚠ " + "; ".join(m)))
        st.dataframe(tabla[["pick", "mercado_txt", "partido", "liga", "hora", "cuota", "prob_modelo", "prob_casa",
                            "cuota_justa", "valor_pct", "plan", "fuente"]],
                     hide_index=True, width="stretch", column_config={
                         "pick": "Pick", "mercado_txt": "Mercado", "partido": "Partido", "liga": "Liga", "hora": "Hora",
                         "cuota": st.column_config.NumberColumn("Cuota", format="%.2f"),
                         "prob_modelo": st.column_config.NumberColumn("Prob. modelo", format="%.0f%%"),
                         "prob_casa": st.column_config.NumberColumn(
                             "Prob. de la casa", format="%.0f%%", help="Lo que implica la cuota (1 / cuota)."),
                         "cuota_justa": st.column_config.NumberColumn("Cuota justa", format="%.2f"),
                         "valor_pct": st.column_config.NumberColumn("Valor", format="%+.0f%%"),
                         "plan": st.column_config.Column("Plan", width="medium"),
                         "fuente": "Fuente"})
        for n, f in enumerate(piernas.itertuples(), 1):
            if f.recomendada:
                continue
            alt = f.alternativas
            st.markdown(f"**🔄 Selección {n} ({f.pick} · {f.partido}) — otras opciones del mismo partido**")
            if not isinstance(alt, pd.DataFrame) or alt.empty:
                st.caption("Ninguna opción de este partido llega a 65% en el modelo sin perder contra la cuota: "
                           "mejor sacarlo del boleto.")
                continue
            st.dataframe(alt, hide_index=True, width="stretch", column_config={
                "nivel": st.column_config.Column(
                    "Nivel", help="✅ Recomendada: ≥ 65% y paga al menos 3% más de lo que vale (regla de Tips). "
                                  "🟡 Margen justo: ≥ 65% y no pierde contra la cuota, pero la ventaja es chica."),
                "opcion": "Opción", "cuota": st.column_config.NumberColumn("Cuota BWIN", format="%.2f"),
                "prob_modelo": st.column_config.NumberColumn("Prob. modelo", format="%.0f%%"),
                "prob_casa": st.column_config.NumberColumn("Prob. de la casa", format="%.0f%%"),
                "valor_pct": st.column_config.NumberColumn("Valor", format="%+.0f%%")})
        sugerido = res.get("sugerido")
        if isinstance(sugerido, pd.DataFrame) and not sugerido.empty:
            cuota_s = float(pd.to_numeric(sugerido["cuota"]).prod())
            prob_s = float((pd.to_numeric(sugerido["prob_modelo"]) / 100).prod())
            st.success(
                f"🔁 **Boleto sugerido** (cambiando lo no recomendado por la opción más parecida): cuota "
                f"{cuota_s:.2f} · prob. según el modelo {prob_s:.0%} · cuota justa {1 / prob_s:.2f}\n\n"
                + "\n".join(f"- {'🔄 ' if r.cambio else ''}{r.opcion} — {r.partido} @ {r.cuota:.2f}"
                             for r in sugerido.itertuples()))
        st.caption("Las alternativas usan las cuotas de BWIN (365scores) como referencia: en tu casa pueden variar un "
                   "poco — confírmalas antes de apostar.")
        if res.get("sencillas_ok"):
            st.info("💡 Estas selecciones sí tienen valor y cumplen el plan — mejor jugarlas como **sencillas**: "
                    + ", ".join(res["sencillas_ok"]) + ".")
        elif not res["factible"]:
            st.info("💡 Ninguna selección tiene valor según el modelo. Recomendación: no apostar este boleto y revisar "
                    "los picks con 'Apostar' en 💡 Tips.")
        st.caption("Prob. del modelo: la predicción guardada del día (la misma de Jornada) o, si no hay, el modelo "
                   "calculado en el momento. El combinado multiplica las selecciones (supone que son independientes).")


def _render_my_bets(desde, hasta) -> None:
    """Cupones reales del usuario (historial de bwin) resueltos con 365scores."""
    ayuda(titulo="ℹ️ Cómo leer esto · pegar cupones", texto="Pega aquí tu historial de bwin tal como lo copias de 'Mis apuestas' (puede incluir cupones ya "
               "cargados: se actualizan, no se duplican). Cada selección se resuelve sola con el marcador y las "
               "estadísticas finales de 365scores y se compara con lo que decía el modelo. 🔒 Los cupones se "
               "guardan solo en este PC (data/tracking/my_bets.csv no se sube a GitHub: el repo es público).")
    _render_slip_check()
    with st.expander("➕ Pegar cupones de bwin", expanded=my_bets.load().empty):
        texto = st.text_area("Historial de bwin", height=200, key="mb_texto",
                             placeholder="TriplePerdida\n24 de oct de 2026 • 10:42 a. m.\nID del cupón: ...")
        c1, c2 = st.columns(2)
        if c1.button("💾 Guardar y resolver", key="mb_guardar", type="primary", disabled=not texto.strip()):
            nuevos, actualizados = my_bets.add_coupons(texto)
            with st.spinner("Buscando los resultados de cada selección en 365scores..."):
                resueltas = my_bets.resolve()
            if nuevos or actualizados:
                st.success(f"{nuevos} cupones nuevos, {actualizados} actualizados, {resueltas} selecciones resueltas.")
            else:
                st.warning("No se reconoció ningún cupón en el texto: cópialo tal como lo muestra bwin "
                           "(con 'ID del cupón', 'Cuotas' y 'Apuesta').")
        if c2.button("🔄 Resolver pendientes", key="mb_resolver"):
            with st.spinner("Buscando resultados..."):
                st.success(f"{my_bets.resolve()} selecciones resueltas.")

    df = my_bets.load()
    if df.empty:
        st.info("Todavía no hay cupones guardados.")
        return
    df["_dia"] = pd.to_datetime(df["placed_at"], utc=True, errors="coerce").dt.tz_convert(BOGOTA_TZ).dt.date
    df = df[(df["_dia"] >= desde) & (df["_dia"] <= hasta)]
    if df.empty:
        st.caption("Sin cupones en el rango de fechas elegido arriba.")
        return
    t = my_bets.tickets(df)
    cerrados = t[t["estado"].isin(["Ganada", "Perdida", "Cobro anticipado", "Nula"])]
    monto = pd.to_numeric(cerrados["monto"], errors="coerce")
    apostado = float(monto[cerrados["estado"] != "Nula"].sum())
    neto = float(pd.to_numeric(cerrados["ganancia"], errors="coerce").sum())
    con_monto = cerrados[cerrados["estado"] != "Nula"]
    ganados = int(con_monto["estado"].isin(["Ganada", "Cobro anticipado"]).sum())
    piernas = df[df["resultado"].isin(["acierto", "fallo"])]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Apostado", f"${apostado:,.0f}")
    k2.metric("Ganancia neta", f"${neto:,.0f}", f"{neto / apostado:+.0%}" if apostado else None)
    k3.metric("Cupones ganados", f"{ganados} de {len(con_monto)}")
    k4.metric("Acierto por selección", f"{(piernas['resultado'] == 'acierto').mean():.0%}" if len(piernas) else "-",
              f"{len(piernas)} selecciones", delta_color="off")

    # --- ¿Cumple el plan? ---
    st.markdown("**✅ ¿Tus cupones cumplen el plan?**")
    presupuesto_mb = st.number_input(
        "Presupuesto diario (COP)", min_value=5_000, value=my_bets.PLAN_DAILY_BUDGET, step=5_000,
        key="mb_presupuesto", help="Lo máximo para apostar en un día; los cupones que lo superan se marcan.")
    ayuda(titulo="ℹ️ Cómo leer esto · reglas del plan", texto=
        f"Reglas (sacadas de tu propio historial): máximo {my_bets.PLAN_MAX_LEGS} selecciones por cupón (mejor "
        f"sencillas) · máximo {my_bets.PLAN_MAX_DAILY_BETS} apuestas por día, cada una de no más de "
        f"1/{my_bets.PLAN_MAX_DAILY_BETS} del presupuesto · cada selección de 1X2 / empate no válido / doble "
        f"oportunidad / goles con el modelo ≥ {my_bets.PLAN_MIN_PROB:.0f}% (goles con la probabilidad recalibrada) y "
        f"sin darle más de {my_bets.PLAN_MAX_GAP:.0f} pts por encima de la casa · nada de 'Ambos marcan: Sí' · "
        "hándicap asiático solo +1 / +1.5 al no favorito en ligas aprobadas por Avanzada · corners y tarjetas solo "
        f"donde Reportes los marca como fortaleza de la liga (≥ +{my_bets.PLAN_MIN_STAT_STRENGTH:.0f} pts) · sin "
        "pasar el presupuesto del día.")
    plan = my_bets.plan_check(df, presupuesto_mb)
    con_plan = con_monto.merge(plan, on="coupon_id", how="left")
    resumen_plan = con_plan.assign(
        grupo=con_plan["cumple"].map({True: "✅ Cumple el plan", False: "⚠ No cumple"}),
        ganado=con_plan["estado"].isin(["Ganada", "Cobro anticipado"]),
        monto_n=pd.to_numeric(con_plan["monto"], errors="coerce"),
        ganancia_n=pd.to_numeric(con_plan["ganancia"], errors="coerce"),
    ).groupby("grupo").agg(cupones=("coupon_id", "size"), ganados=("ganado", "sum"), apostado=("monto_n", "sum"),
                           ganancia=("ganancia_n", "sum")).reset_index()
    resumen_plan["retorno_pct"] = 100 * resumen_plan["ganancia"] / resumen_plan["apostado"]
    st.dataframe(resumen_plan, hide_index=True, width="stretch", column_config={
        "grupo": "Cupones", "cupones": "Cantidad", "ganados": "Ganados",
        "apostado": st.column_config.NumberColumn("Apostado", format="$%d"),
        "ganancia": st.column_config.NumberColumn("Ganancia neta", format="$%d"),
        "retorno_pct": st.column_config.NumberColumn("Retorno", format="%+.0f%%"),
    })
    motivos = pd.Series([m.split(": ", 1)[-1] if m.startswith("selección") else m
                         for ms in plan["motivos"] for m in ms])
    if not motivos.empty:
        motivos = motivos.str.replace(r"modelo [0-9.]+% \(< .*", "selección con el modelo < 65%", regex=True)
        motivos = motivos.str.replace(r"supera el presupuesto del día.*", "supera el presupuesto del día", regex=True)
        motivos = motivos.str.replace(r"no es fortaleza en la liga.*", "no es fortaleza en la liga", regex=True)
        st.caption("Reglas que más rompes: " + " · ".join(f"{k} ({v})" for k, v in motivos.value_counts().head(5).items()))

    # --- Simulación con tus mismas piernas ---
    sim = my_bets.simulate(df)
    if not sim.empty:
        st.markdown("**🔁 ¿Y si las hubieras jugado distinto?** (tus mismas selecciones, $10.000 cada sencilla)")
        st.dataframe(sim, hide_index=True, width="stretch", column_config={
            "estrategia": "Estrategia", "apuestas": "Apuestas",
            "acierto_pct": st.column_config.NumberColumn("Acierto", format="%.0f%%"),
            "apostado": st.column_config.NumberColumn("Apostado", format="$%d"),
            "ganancia": st.column_config.NumberColumn("Ganancia neta", format="$%d"),
            "retorno_pct": st.column_config.NumberColumn("Retorno", format="%+.0f%%"),
        })
        ayuda(titulo="ℹ️ Cómo leer esto · simulación de tus cupones", texto="La cuota de cada selección se estima como la raíz de la cuota del cupón (bwin no la muestra por "
                   "separado): es aproximada. Las reglas del plan salieron de estos mismos cupones, así que el "
                   "resultado positivo hay que confirmarlo con las semanas siguientes — por eso conviene seguir "
                   "cargando el historial.")

    # --- Por tamaño de cupón ---
    st.markdown("**Por tamaño de cupón**")
    por_n = con_monto.assign(
        ganado=con_monto["estado"].isin(["Ganada", "Cobro anticipado"]),
        por_una=(con_monto["fallos"] == 1),
        monto_n=pd.to_numeric(con_monto["monto"], errors="coerce"),
        ganancia_n=pd.to_numeric(con_monto["ganancia"], errors="coerce"),
    ).groupby("n_piernas").agg(cupones=("coupon_id", "size"), ganados=("ganado", "sum"),
                               perdidos_por_una=("por_una", "sum"), apostado=("monto_n", "sum"),
                               ganancia=("ganancia_n", "sum")).reset_index()
    por_n["ganados_pct"] = 100 * por_n["ganados"] / por_n["cupones"]
    por_n["retorno_pct"] = 100 * por_n["ganancia"] / por_n["apostado"]
    st.dataframe(por_n, hide_index=True, width="stretch", column_config={
        "n_piernas": "Selecciones", "cupones": "Cupones", "ganados": "Ganados",
        "ganados_pct": st.column_config.NumberColumn("% ganados", format="%.0f%%"),
        "perdidos_por_una": st.column_config.NumberColumn(
            "Perdidos por 1 selección", help="Cupones que se perdieron con una sola selección fallada."),
        "apostado": st.column_config.NumberColumn("Apostado", format="$%d"),
        "ganancia": st.column_config.NumberColumn("Ganancia neta", format="$%d"),
        "retorno_pct": st.column_config.NumberColumn("Retorno", format="%+.0f%%"),
    })
    perdido_cobro = t[(t["estado"] == "Cobro anticipado") & (t["fallos"] == 0) & (t["pendientes"] == 0)]
    if not perdido_cobro.empty:
        dejado = float((pd.to_numeric(perdido_cobro["cuota"]) * pd.to_numeric(perdido_cobro["monto"])
                        - pd.to_numeric(perdido_cobro["pago"])).sum())
        st.caption(f"💸 Cobro anticipado: {len(perdido_cobro)} cupón(es) cobrados antes de tiempo terminaron con "
                   f"todas las selecciones acertadas — se dejaron ${dejado:,.0f} sobre la mesa.")

    # --- Por mercado (con lo que esperaba el modelo cuando hay predicción) ---
    st.markdown("**Acierto por mercado** (selecciones resueltas)")
    pm = piernas.assign(ok=piernas["resultado"] == "acierto",
                        prob=pd.to_numeric(piernas["prob_modelo"], errors="coerce"))
    tabla_m = pm.groupby("mercado").agg(predicciones=("ok", "size"), aciertos=("ok", "sum"),
                                        esperado_pct=("prob", "mean")).reset_index()
    tabla_m["acierto_pct"] = 100 * tabla_m["aciertos"] / tabla_m["predicciones"]
    if not tabla_m.empty:
        st.altair_chart(_bars_vs_expected(tabla_m, "mercado", "Mercado"), use_container_width=True)
        ayuda(titulo="ℹ️ Cómo leer esto · tu acierto por mercado", texto="Barra azul: tu acierto · marca naranja: la probabilidad media que el modelo les daba a esas "
                   "selecciones (solo 1X2, empate no válido, doble oportunidad, ambos marcan y goles 2.5; corners y "
                   "tarjetas no tienen marca).")
    # --- ¿Con o sin el modelo? ---
    pm["apoyo"] = pd.cut(pm["prob"], [-1, 50, 65, 101], labels=["Modelo < 50%", "Modelo 50-65%", "Modelo ≥ 65%"])
    apoyo = pm.dropna(subset=["prob"]).groupby("apoyo", observed=True).agg(
        piernas=("ok", "size"), aciertos=("ok", "sum")).reset_index()
    if not apoyo.empty:
        apoyo["acierto_pct"] = 100 * apoyo["aciertos"] / apoyo["piernas"]
        st.markdown("**¿Seguir al modelo ayuda?** Tus selecciones según la probabilidad que les daba el modelo")
        st.dataframe(apoyo, hide_index=True, width="stretch", column_config={
            "apoyo": "Lo que decía el modelo", "piernas": "Selecciones", "aciertos": "Aciertos",
            "acierto_pct": st.column_config.NumberColumn("Tu acierto", format="%.0f%%")})
    por_liga = pm.groupby("liga").agg(piernas=("ok", "size"), aciertos=("ok", "sum")).reset_index()
    if not por_liga.empty:
        por_liga["acierto_pct"] = 100 * por_liga["aciertos"] / por_liga["piernas"]
        with st.expander("Acierto por liga"):
            st.dataframe(por_liga.sort_values("piernas", ascending=False), hide_index=True, width="stretch",
                         column_config={"liga": "Liga", "piernas": "Selecciones", "aciertos": "Aciertos",
                                        "acierto_pct": st.column_config.NumberColumn("Acierto", format="%.0f%%")})

    # --- Cupones ---
    st.markdown(f"**Cupones** ({len(t)}) — ✔ acertada · ✘ fallada · ↺ devuelta · · pendiente")
    lineas = []
    for cid, g in df.sort_values(["placed_at", "pierna"], ascending=[False, True]).groupby("coupon_id", sort=False):
        piezas = []
        for r in g.itertuples():
            prob = f" · modelo {r.prob_modelo:.0f}%" if pd.notna(r.prob_modelo) else ""
            dato = f" ({r.dato})" if isinstance(r.dato, str) and r.dato else ""
            marcador = f" [{r.marcador}{dato}]" if isinstance(r.marcador, str) else ""
            piezas.append(f"{RESULTADO_ICONO.get(r.resultado, '·')} {r.mercado_bwin}: {r.pick_bwin} — "
                          f"{r.partido_bwin}{marcador}{prob}")
            porque = my_bets.explain_leg(r._asdict())
            if porque:
                piezas.append(f"   ↳ {porque}")
        fila = t[t["coupon_id"] == cid].iloc[0]
        chequeo = plan[plan["coupon_id"] == cid]
        plan_txt = "-" if chequeo.empty else ("✅" if chequeo.iloc[0]["cumple"]
                                              else "⚠ " + "\n⚠ ".join(chequeo.iloc[0]["motivos"]))
        lineas.append({"Cupón": f"{pd.Timestamp(fila['placed_at']).tz_convert(BOGOTA_TZ):%d-%b %H:%M}\n"
                                f"{fila['tipo']}\n{cid}",
                       "Selecciones": "\n".join(piezas), "Cuota": fila["cuota"], "Monto": fila["monto"],
                       "Estado": fila["estado"], "Ganancia": fila["ganancia"], "Plan": plan_txt})
    pesos = lambda v: f"${v:,.0f}" if pd.notna(v) else "-"  # noqa: E731
    st.table(pd.DataFrame(lineas).style.hide(axis="index")
             .format({"Cuota": lambda v: f"{v:.2f}" if pd.notna(v) else "-", "Monto": pesos, "Ganancia": pesos})
             .set_properties(subset=["Cupón"], **{"white-space": "pre-wrap", "min-width": "8em"})
             .set_properties(subset=["Selecciones"], **{"white-space": "pre-wrap", "min-width": "24em"})
             .set_properties(subset=["Cuota", "Monto", "Estado", "Ganancia"], **{"white-space": "nowrap"})
             .set_properties(subset=["Plan"], **{"white-space": "pre-wrap", "min-width": "14em", "font-size": "0.85em"}))


def _render_tips_report(boletos: pd.DataFrame, cerrados: pd.DataFrame, mostrar_planes: bool = True) -> None:
    if boletos.empty:
        st.info("Todavía no hay boletos guardados. Se guardan solos cada vez que la pestaña Tips arma el Plan "
                "del día, las combinadas del día o un tip en vivo (y el resultado se completa cuando terminan "
                "los partidos).")
        return
    por_plan = reports.tips_by_plan(boletos)
    if not por_plan.empty:
        st.markdown("**Resultado por plan**")
        st.dataframe(por_plan, hide_index=True, width="stretch", column_config={
            "plan": "Plan", "boletos": "Boletos resueltos", "ganados": "Ganados", "perdidos": "Perdidos",
            "ganados_pct": st.column_config.NumberColumn("% ganados", format="%.0f%%"),
            "apostado": st.column_config.NumberColumn("Apostado", format="$%d"),
            "ganancia": st.column_config.NumberColumn("Ganancia neta", format="$%d"),
            "roi_pct": st.column_config.NumberColumn("Retorno", format="%+.0f%%", help="Ganancia neta / apostado."),
        })
        diario = (cerrados.assign(ganancia=pd.to_numeric(cerrados["ganancia"], errors="coerce"))
                  .groupby("fecha", as_index=False)["ganancia"].sum())
        diario["fecha"] = pd.to_datetime(diario["fecha"])
        st.altair_chart(alt.Chart(diario).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("fecha:T", title=None), y=alt.Y("ganancia:Q", title="Ganancia neta ($)"),
            color=alt.condition("datum.ganancia >= 0", alt.value(COLOR_FUERTE), alt.value(COLOR_DEBIL)),
            tooltip=[alt.Tooltip("fecha:T", title="Día"), alt.Tooltip("ganancia:Q", title="Ganancia neta", format="$,.0f")],
        ).properties(height=220), use_container_width=True)
        st.caption("Ganancia neta por día de todos los boletos resueltos (con los montos sugeridos).")
    planes_disp = sorted(boletos["plan"].unique())
    plan_sel = (st.multiselect("Planes", planes_disp, default=planes_disp, key="rep_planes")
                if mostrar_planes and len(planes_disp) > 1 else planes_disp)
    vista = boletos[boletos["plan"].isin(plan_sel)].sort_values("fecha", ascending=False).head(80)
    st.markdown(f"**Boletos** ({len(vista)} más recientes) — ✔ acertado · ✘ fallado · ↺ devuelto · · pendiente")
    pesos = lambda v: f"${v:,.0f}" if pd.notna(v) else "-"  # noqa: E731
    # Índice único (el Styler no admite repetidos: varios boletos del mismo día).
    etiquetas, vistos = [], {}
    for f, pl, b in zip(vista["fecha"], vista["plan"], vista["boleto"]):
        base = f"{f} · {pl}" + (f" #{int(b)}" if pd.notna(b) else "")
        vistos[base] = vistos.get(base, 0) + 1
        etiquetas.append(base if vistos[base] == 1 else f"{base} ({vistos[base]})")
    st.table(
        vista[["tipo", "picks", "cuota", "monto", "resultado", "ganancia"]]
        .rename(columns={"tipo": "Tipo", "picks": "Picks", "cuota": "Cuota", "monto": "Monto",
                         "resultado": "Resultado", "ganancia": "Ganancia"})
        .set_axis(pd.Index(etiquetas, name="Boleto"), axis=0).style
        .format({"Cuota": lambda v: f"{v:.2f}" if pd.notna(v) else "-", "Monto": pesos, "Ganancia": pesos})
        .set_properties(subset=["Picks"], **{"white-space": "pre-wrap", "min-width": "18em"})
        .set_properties(subset=["Cuota", "Monto", "Ganancia"], **{"white-space": "nowrap"})
    )


@st.cache_data(ttl=900, show_spinner="Comparando los tips con la cuota de cierre...")
def load_closing_value(log_tips: pd.DataFrame) -> pd.DataFrame:
    from src import closing_value
    return closing_value.tips_value(log_tips)


def _render_closing_value(d: pd.DataFrame) -> None:
    """Valor contra el cierre de cada tip (src/closing_value.py)."""
    from src import closing_value as cv

    ayuda(titulo="ℹ️ Cómo leer esto · valor contra el cierre", texto=(
        "Compara la cuota de cada tip con el **precio justo** justo antes del partido: la cuota de cierre de BWIN sin "
        "el margen de la casa, que es la mejor estimación pública de la probabilidad real.\n\n"
        "- **Valor +2%:** tomaste el tip 2% más caro de lo que valía. A la larga ganarías cerca de eso, aunque "
        "algunos fallen.\n"
        "- **Valor -5%:** es lo que da apostar **al azar** en BWIN, porque ese es más o menos su margen.\n"
        "- **Por qué mirarlo antes que la ganancia:** con pocos tips la ganancia depende de la suerte; esta medida "
        "muestra mucho antes si la regla sirve.\n"
        "- Cada tip cuenta una vez, aunque salga en varios planes. No incluye tips en vivo."))
    if d.empty:
        st.info("No hay tips terminados en el filtro.")
        return
    r = cv.summary(d)
    if not r["n"]:
        st.info("Ninguno de los tips del filtro tiene cuota de cierre guardada.")
        return
    error = lambda v: f"± {100 * v:.1f} puntos" if v == v else None  # noqa: E731
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tips medidos", r["n"], f"{r['sin_cierre']} sin cuota de cierre" if r["sin_cierre"] else None, delta_color="off")
    m2.metric("Valor contra el cierre", f"{r['valor']:+.1%}", error(r["valor_ee"]), delta_color="off")
    m3.metric("A mejor precio que el justo", f"{r['ganan']:.0%}")
    m4.metric("Ganancia real", f"{r['roi']:+.1%}", error(r["roi_ee"]), delta_color="off",
              help="Apostando lo mismo a cada tip. El margen de error muestra cuánto depende todavía de la suerte.")
    if r["veredicto"] == "muestra":
        st.info(f"Todavía son pocos tips para concluir (mínimo {cv.MIN_TIPS}).")
    elif r["veredicto"] == "bueno":
        st.success("✅ Estos tips se están tomando a mejor precio que el justo: la regla tiene valor.")
    elif r["veredicto"] == "malo":
        st.error("⚠ Estos tips se están tomando a peor precio que el justo: con esta regla se pierde a la larga, "
                 "aunque haya rachas buenas.")
    else:
        st.warning("Todavía no se distingue de cero: ni ventaja ni desventaja clara.")

    semanas = cv.by(d.assign(semana=pd.to_datetime(d["fecha"]).dt.to_period("W-SUN").dt.start_time), "semana")
    if len(semanas) > 1:
        st.markdown("**Valor promedio por semana**")
        st.altair_chart(alt.Chart(semanas).mark_bar(cornerRadiusEnd=4, size=22).encode(
            x=alt.X("semana:T", title=None, axis=alt.Axis(format="%d/%m")),
            y=alt.Y("valor:Q", title="Valor contra el cierre", axis=alt.Axis(format="+.0%")),
            color=alt.condition("datum.valor >= 0", alt.value(COLOR_FUERTE), alt.value(COLOR_DEBIL)),
            tooltip=[alt.Tooltip("semana:T", title="Semana del", format="%d/%m/%Y"), alt.Tooltip("tips:Q", title="Tips"),
                     alt.Tooltip("valor:Q", title="Valor", format="+.1%")],
        ).properties(height=220), use_container_width=True)
    pct = lambda s, f="{:+.1%}": s.map(lambda v: f.format(v) if pd.notna(v) else "-")  # noqa: E731
    t = cv.by(d, "market").sort_values("tips", ascending=False)
    st.markdown("**Por mercado**")
    st.dataframe(pd.DataFrame({"Mercado": t["market"], "Tips": t["tips"], "Valor contra el cierre": pct(t["valor"]),
                               "A mejor precio que el justo": pct(t["ganan"], "{:.0%}"), "Ganancia real": pct(t["roi"])}),
                 hide_index=True, width="stretch")
    st.markdown("**Cada tip**")
    v = d.sort_values(["fecha", "home_team"], ascending=[False, True])
    st.dataframe(pd.DataFrame({
        "Fecha": v["fecha"], "Partido": v["home_team"] + " vs " + v["away_team"], "Mercado": v["market"], "Pick": v["pick"],
        "Cuota del tip": v["cuota"].map("{:.2f}".format), "Cuota de cierre": pct(v["cierre"], "{:.2f}"),
        "Cuota justa": pct(1 / v["prob_cierre"], "{:.2f}"), "Valor": pct(v["valor"]),
        "Resultado": v["leg_result"].map({"acierto": "✔ acertó", "fallo": "✘ falló", "devuelto": "↺ devuelto"})}),
        hide_index=True, width="stretch")
    st.caption("Cuota justa = la de cierre sin el margen de la casa. Valor = cuota del tip / cuota justa - 1.")


# Colores de estado (paleta de estados de la guía, siempre con ícono + texto).
COLOR_ACERTADO, COLOR_FALLADO, COLOR_PENDIENTE = "#0ca30c", "#d03b3b", "#5f5f5b"
DAY_MARKETS = ["1X2", "Doble oportunidad", "Goles 2.5", "Ambos anotan", "Corners", "Faltas", "Tarjetas"]


def _render_day_matches(log_pred: pd.DataFrame, log_tips: pd.DataFrame, ligas: list, equipos: list,
                        mercados: list, incluir_bt: bool, dia_defecto, tipo: str = reports.TIPO_MODELO) -> None:
    """Todos los partidos de un día, con el pick de cada mercado y si se ganó."""
    hoy = datetime.now(BOGOTA_TZ).date()
    c_dia, c_merc = st.columns([1, 2.5])
    dia = c_dia.date_input("Día", value=min(dia_defecto, hoy), max_value=hoy, key="rep_dia")
    log = log_pred
    if not incluir_bt and not log.empty:
        log = log[~log["source"].astype(str).str.startswith("backtest")]
    picks = reports.day_picks(log, log_tips, dia, tipo)
    if not picks.empty:
        picks = picks[picks["competition"].isin(ligas)]
        if equipos:
            picks = picks[picks["partido"].map(lambda t: any(e in t for e in equipos))]
        # Filtro de mercado propio de esta subpestaña (pedido del usuario): las
        # columnas del gráfico. Arranca con los mercados elegidos arriba; un
        # mercado que aparece por primera vez entra solo si está elegido arriba.
        largo = {"1X2": "Resultado (1X2)", "Goles 2.5": "Goles +/-2.5"}
        presentes = set(picks["mercado"])
        opciones = [m for m in DAY_MARKETS if m in presentes] + sorted(presentes - set(DAY_MARKETS))
        key, vistos_key = "rep_partidos_mercados", "rep_partidos_mercados__vistos"
        de_arriba = [m for m in opciones if largo.get(m, m) in mercados]
        if key in st.session_state:
            vistos = set(st.session_state.get(vistos_key, []))
            st.session_state[key] = ([m for m in st.session_state[key] if m in opciones]
                                     + [m for m in de_arriba if m not in vistos and m not in st.session_state[key]])
        st.session_state[vistos_key] = sorted(set(st.session_state.get(vistos_key, [])) | set(opciones))
        elegidos = c_merc.multiselect("Mercados", opciones, key=key,
                                      default=None if key in st.session_state else de_arriba)
        picks = picks[picks["mercado"].isin(elegidos)]
    if picks.empty:
        st.info("No hay predicciones registradas para ese día con los filtros elegidos."
                + ("" if tipo == reports.TIPO_MODELO else
                   f" Los boletos de Tips se guardan desde el 16-oct: revisa días posteriores o el tipo 'Modelo'."))
        return

    resueltos = picks[picks["estado"] != "Pendiente"]
    ganados = int((resueltos["estado"] == "Acertado").sum())
    st.markdown(f"**{picks['partido'].nunique()} partido(s) · {ganados} de {len(resueltos)} picks resueltos "
                f"acertados**" + (f" · {len(picks) - len(resueltos)} pendientes" if len(resueltos) < len(picks) else ""))

    icono = {"Acertado": "✔", "Fallado": "✘", "Pendiente": "·"}
    picks = picks.assign(
        etiqueta=[f"{icono[e]} {p}" + (f" · {pr:.0f}%" if pd.notna(pr) else "")
                  for e, p, pr in zip(picks["estado"], picks["pick"], picks["prob"])],
        orden=pd.to_datetime(picks["utc_date"], utc=True, errors="coerce"),
    )
    mercados = [m for m in DAY_MARKETS if m in set(picks["mercado"])]
    mercados += sorted(m for m in set(picks["mercado"]) if m not in mercados)
    partidos = picks.sort_values(["orden", "partido"])["partido"].drop_duplicates().tolist()
    base = alt.Chart(picks).encode(
        x=alt.X("mercado:N", sort=mercados, title=None, axis=alt.Axis(orient="top", labelAngle=0, labelLimit=140)),
        y=alt.Y("partido:N", sort=partidos, title=None, axis=alt.Axis(labelLimit=320)),
        tooltip=[alt.Tooltip("partido:N", title="Partido"), alt.Tooltip("mercado:N", title="Mercado"),
                 alt.Tooltip("pick:N", title="Pick"), alt.Tooltip("prob:Q", title="Probabilidad %", format=".0f"),
                 alt.Tooltip("estado:N", title="Estado")],
    )
    celdas = base.mark_rect(cornerRadius=4, stroke="#1a1a19", strokeWidth=2).encode(
        color=alt.Color("estado:N", title=None,
                        scale=alt.Scale(domain=["Acertado", "Fallado", "Pendiente"],
                                        range=[COLOR_ACERTADO, COLOR_FALLADO, COLOR_PENDIENTE]),
                        legend=alt.Legend(orient="top")))
    texto = base.mark_text(fontSize=11, color="#ffffff").encode(text="etiqueta:N")
    st.altair_chart((celdas + texto).properties(height=alt.Step(38)), use_container_width=True)
    ayuda(titulo="ℹ️ Cómo leer esto · tabla de picks", texto=("Cada celda es el pick del modelo para ese mercado" if tipo == reports.TIPO_MODELO
                else f"Cada celda es un pick que entró en boletos del plan '{tipo}' de Tips")
               + " (con su probabilidad): ✔ acertado · ✘ fallado · · pendiente. Doble oportunidad = la más "
               "probable entre 1X y X2. Corners/faltas/tarjetas: más o menos que la línea (se resuelven cuando "
               "hay estadísticas finales).")


with tab_reportes:
    st.title("📊 Reportes")
    ayuda(titulo="ℹ️ Cómo leer esto · reportes", texto=
        "Qué tan bien acertaron las predicciones del modelo y los boletos de Tips, por día, liga, equipo y "
        "mercado. 'Esperado' es la probabilidad que el modelo le daba a su pick: si el acierto real queda por "
        "encima, es una fortaleza; por debajo, una debilidad. Corners, faltas y tarjetas se comparan contra "
        "50% (su pick es más/menos que una línea puesta en el promedio)."
    )
    try:
        log_pred, log_tips = load_reports_data()
    except Exception as e:
        st.error(f"No se pudieron leer los historiales: {e}")
        log_pred, log_tips = pd.DataFrame(), pd.DataFrame()

    # Una sola barra de filtros para TODAS las subpestañas (antes ligas, equipos y
    # mercados se repetían dentro de varias subpestañas, cada una con su propia
    # selección). Dentro de cada subpestaña solo queda lo que es propio de ella.
    tipo = st.radio("Tipo de predicción", reports.TIPOS, horizontal=True, key="rep_tipo",
                    help="Modelo = todas las predicciones del modelo. Conservador/Equilibrado/Agresivo = picks de "
                         "los planes del día de Tips; Combinadas del día y En vivo = sus boletos. Una sola opción "
                         "a la vez: un mismo pick puede ser del modelo y de un boleto (se contaría dos veces).")
    f1, f1b, f4 = st.columns([1, 1, 1])
    incluir_bt = f4.toggle("Incluir backtests", value=True, key="rep_backtest",
                           help="Partidos ya jugados predichos después, solo con datos anteriores a cada uno "
                                "(sin trampa). Suman muestra; apágalo para ver solo lo predicho en su momento.")
    largo = reports.predictions_long(log_pred, include_backtest=incluir_bt)
    largo_tips = reports.tips_legs_long(log_tips)
    todo = pd.concat([largo, largo_tips], ignore_index=True) if not largo_tips.empty else largo

    if todo.empty:
        st.info("Todavía no hay predicciones resueltas para reportar.")
    else:
        fechas = pd.to_datetime(todo["fecha"]).dt.date
        hoy_rep = datetime.now(BOGOTA_TZ).date()
        inicio_def = max(fechas.min(), hoy_rep - pd.Timedelta(days=90))
        # Inicio y fin por separado (pedido del usuario); el fin nunca pasa de hoy.
        desde = f1.date_input("Fecha inicio", value=inicio_def, min_value=fechas.min(), max_value=hoy_rep,
                              key="rep_desde")
        hasta = f1b.date_input("Fecha fin", value=hoy_rep, min_value=fechas.min(), max_value=hoy_rep,
                               key="rep_hasta")
        if hasta < desde:
            st.warning("La fecha fin es anterior a la de inicio: se intercambian.")
            desde, hasta = hasta, desde
        datos = todo[(fechas >= desde) & (fechas <= hasta) & (todo["tipo"] == tipo)]

        g_liga, g_eq, g_merc = st.columns(3)
        ligas = _league_multiselect(g_liga, "Ligas", sorted(todo["competition"].dropna().unique()), "rep_ligas")
        datos = datos[datos["competition"].isin(ligas)]
        # Equipos: solo los de las ligas elegidas; vacío = todos.
        equipos_opc = sorted(set(datos["home_team"].dropna()) | set(datos["away_team"].dropna()))
        if "rep_equipos" in st.session_state:
            st.session_state["rep_equipos"] = [e for e in st.session_state["rep_equipos"] if e in equipos_opc]
        equipos = g_eq.multiselect("Equipos", equipos_opc, key="rep_equipos", placeholder="Todos")
        if equipos:
            datos = datos[datos["home_team"].isin(equipos) | datos["away_team"].isin(equipos)]
        mercados_disp = sorted(todo["mercado"].dropna().unique())
        if "rep_mercados" in st.session_state:  # mercados nuevos entran solos, como las ligas
            vistos = set(st.session_state.get("rep_mercados__vistos", []))
            st.session_state["rep_mercados"] = ([m for m in st.session_state["rep_mercados"] if m in mercados_disp]
                                                + [m for m in mercados_disp if m not in vistos])
        st.session_state["rep_mercados__vistos"] = mercados_disp
        mercados = g_merc.multiselect("Mercados", mercados_disp, key="rep_mercados",
                                      default=None if "rep_mercados" in st.session_state else mercados_disp)
        datos = datos[datos["mercado"].isin(mercados)]
        modelo = datos

        boletos = reports.tips_tickets(log_tips)
        if not boletos.empty:
            fb = pd.to_datetime(boletos["fecha"]).dt.date
            boletos = boletos[(fb >= desde) & (fb <= hasta)]
            if tipo != reports.TIPO_MODELO:
                boletos = boletos[boletos["plan"].map(reports.plan_tipo) == tipo]
            boletos = boletos[[any(l in ligas for l in str(ls).split(", ")) for ls in boletos["ligas"]]]
            if equipos:
                boletos = boletos[boletos["picks"].map(lambda t: any(e in t for e in equipos))]
        cerrados = boletos[boletos["resultado"].isin(["ganada", "perdida"])] if not boletos.empty else boletos

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Predicciones resueltas" if tipo == reports.TIPO_MODELO else f"Picks resueltos · {tipo}",
                  f"{len(modelo):,}")
        k2.metric("Acierto", f"{modelo['acierto'].mean():.0%}" if len(modelo) else "-",
                  f"esperado {modelo['esperado'].mean():.0%}" if len(modelo) else None, delta_color="off")
        k3.metric("Boletos de Tips resueltos", f"{len(cerrados)}",
                  f"{(cerrados['resultado'] == 'ganada').mean():.0%} ganados" if len(cerrados) else None,
                  delta_color="off")
        ganancia_tips = pd.to_numeric(cerrados["ganancia"], errors="coerce").sum() if len(cerrados) else 0
        k4.metric("Ganancia neta de Tips", f"${ganancia_tips:+,.0f}")

        t_partidos, t_dia, t_liga, t_equipo, t_mercado, t_fd, t_tips, t_valor, t_mias = st.tabs(
            ["Partidos del día", "Por día", "Por liga", "Por equipo", "Por mercado", "Fortalezas y debilidades",
             "Boletos de Tips", "Valor de los tips", "Mis apuestas"])

        with t_partidos:
            _render_day_matches(log_pred, log_tips, ligas, equipos, mercados, incluir_bt, hasta, tipo)

        with t_dia:
            tabla = reports.summarize(datos, ["fecha"])
            if tabla.empty:
                st.caption("Sin datos en el filtro.")
            else:
                tabla = tabla.sort_values("fecha")
                grafico = tabla.assign(fecha=pd.to_datetime(tabla["fecha"]))
                grafico["etiqueta_x"] = grafico["fecha"].dt.strftime("%Y-%m-%d")  # texto que ordena bien
                st.altair_chart(_bars_vs_expected(grafico, "fecha", "Día", horizontal=False), use_container_width=True)
                st.caption("Barras azules: % de acierto real · marca naranja: % esperado por el modelo.")
                _summary_table(tabla.sort_values("fecha", ascending=False), "fecha", "Día")
                dias_det = sorted(tabla["fecha"].unique(), reverse=True)
                dia_det = st.selectbox("Ver el detalle de predicciones del día", dias_det, key="rep_dia_detalle")
                _render_detail(datos[pd.to_datetime(datos["fecha"]).dt.date == dia_det], PICK_NOTE)

        with t_liga:
            tabla = reports.summarize(datos, ["competition"])
            if not tabla.empty:
                tabla["competition"] = tabla["competition"].map(lambda c: config.competition_name(c))
                st.altair_chart(_bars_vs_expected(tabla, "competition", "Liga"), use_container_width=True)
                _summary_table(tabla.sort_values("acierto_pct", ascending=False), "competition", "Liga")
                ligas_det = sorted(datos["competition"].dropna().unique())
                liga_det = st.selectbox("Ver el detalle de predicciones de la liga", ligas_det, key="rep_liga_detalle",
                                        format_func=lambda c: config.competition_name(c))
                _render_detail(datos[datos["competition"] == liga_det], PICK_NOTE)

        with t_equipo:
            tabla = reports.summarize(reports.by_team(datos), ["equipo"])
            if equipos and not tabla.empty:
                tabla = tabla[tabla["equipo"].isin(equipos)]  # by_team suma también a los rivales
            # Sin equipos elegidos arriba, el mínimo arranca en el máximo posible
            # (primero los de más muestra). Con equipos elegidos no hay mínimo: se
            # ven todos los elegidos (un slider guardado ocultaba alguno al cambiar
            # el mercado).
            min_n = 1 if equipos else _min_sample_slider(
                "Mínimo de predicciones por equipo",
                tabla["predicciones"] if not tabla.empty else pd.Series(dtype=int), 10 ** 6, "rep_min_equipo")
            tabla = tabla[tabla["predicciones"] >= min_n] if not tabla.empty else tabla
            if tabla.empty:
                st.caption("Ningún equipo llega a ese mínimo en el filtro.")
            else:
                tabla = tabla.sort_values("diferencia", ascending=False)
                # Un solo gráfico divergente; con muchos equipos, los MAX_TEAMS_CHART
                # de diferencia más marcada.
                grafico = tabla.reindex(tabla["diferencia"].abs().sort_values(ascending=False).index)
                grafico = grafico.head(MAX_TEAMS_CHART).sort_values("diferencia", ascending=False)
                st.markdown("**Acierto real − esperado por equipo** (puntos porcentuales)")
                st.altair_chart(_diverging_bars(grafico, "equipo", "Equipo"), use_container_width=True)
                ayuda(titulo="ℹ️ Cómo leer esto · fortaleza por equipo", texto="Azul a la derecha: con ese equipo el modelo acierta más de lo que esperaba (fortaleza). "
                           "Rojo a la izquierda: acierta menos (debilidad)."
                           + (f" Se muestran los {MAX_TEAMS_CHART} con la diferencia más marcada de {len(tabla)}; "
                              "la tabla de abajo tiene todos." if len(tabla) > MAX_TEAMS_CHART else ""))
                _summary_table(tabla, "equipo", "Equipo")
                st.caption(PICK_NOTE + " Cada predicción cuenta para los dos equipos del partido.")
                opciones = (([e for e in equipos if e in set(tabla["equipo"])]) if equipos else
                            grafico["equipo"].tolist() + [e for e in tabla["equipo"] if e not in set(grafico["equipo"])])
                elegido = st.selectbox("Ver el detalle de predicciones de", opciones, key="rep_equipo_detalle")
                _render_detail(datos[(datos["home_team"] == elegido) | (datos["away_team"] == elegido)])

        with t_mercado:
            tabla = reports.summarize(datos, ["mercado"])
            if not tabla.empty:
                st.altair_chart(_bars_vs_expected(tabla, "mercado", "Mercado"), use_container_width=True)
                _summary_table(tabla.sort_values("acierto_pct", ascending=False), "mercado", "Mercado")
                st.caption(PICK_NOTE)
                merc_det = st.selectbox("Ver el detalle de predicciones del mercado",
                                        tabla.sort_values("acierto_pct", ascending=False)["mercado"].tolist(),
                                        key="rep_mercado_detalle")
                _render_detail(datos[datos["mercado"] == merc_det])

        with t_fd:
            _render_strengths_map(datos)

        with t_tips:
            _render_tips_report(boletos, cerrados, mostrar_planes=tipo == reports.TIPO_MODELO)

        with t_valor:
            valor = load_closing_value(log_tips)
            if not valor.empty:
                fv = pd.to_datetime(valor["fecha"]).dt.date
                valor = valor[(fv >= desde) & (fv <= hasta) & valor["competition"].isin(ligas)
                              & valor["market"].map(lambda m: reports.TIPS_MARKET_NAMES.get(m, m)).isin(mercados)]
                if tipo != reports.TIPO_MODELO:
                    valor = valor[valor["planes"].map(lambda ps: tipo in {reports.plan_tipo(x) for x in ps}).astype(bool)]
                if equipos:
                    valor = valor[valor["home_team"].isin(equipos) | valor["away_team"].isin(equipos)]
            _render_closing_value(valor)

        with t_mias:
            _render_my_bets(desde, hasta)

# ---------------------------------------------------------------------------
# Vista "Avanzada (mercados especiales)" — src/special_markets.py
# ---------------------------------------------------------------------------

VEREDICTO_ICONO = {"Candidato": "✅ Candidato", "Prometedor": "🟡 Prometedor", "Alto pero obvio": "⚪ Alto pero obvio",
                   "Descartado": "✘ Descartado", "Muestra chica": "… Muestra chica", "Sin picks": "· Sin picks"}
VEREDICTO_AYUDA = (
    "✅ Candidato: acierta ≥75% con margen (piso del intervalo ≥75%) y el modelo le suma ≥5 puntos a la "
    "frecuencia normal del mercado. 🟡 Prometedor: ≥75% pero con poca muestra o poca mejora. ⚪ Alto pero "
    "obvio: ≥75% solo porque el mercado casi siempre sale — paga muy poco y el modelo no aporta. "
    "✘ Descartado: los picks del modelo aciertan menos de 75%. … Muestra chica: menos de 30 picks, todavía no se "
    "puede juzgar.")
TIPS_UMBRAL_AYUDA = (
    "En Tips entran los mercados ✅/🟡 con el modelo ≥75%. Excepción: "
    + ", ".join(sorted(special_markets.LOWER_PROB_MARKETS))
    + " entran desde 65%, porque en el backtest el modelo cumple lo que promete también entre 65% y 75% "
    "(estable en 2025 y 2026). En todos los casos la liga tiene que acertar ≥75% con esos picks y la cuota "
    "tiene que dejar valor ≥3%.")


@st.cache_data(ttl=3600, show_spinner="Cargando el análisis de mercados especiales...")
def load_special_backtest(_mtime: float) -> pd.DataFrame:
    return special_markets.load_backtest()


@st.cache_data(ttl=3600, show_spinner=False)
def load_scorers(_mtime: float) -> pd.DataFrame:
    """Goleadores: partidos con gol / partidos del equipo (365 no da
    alineaciones en lo guardado: el % es sobre los partidos del EQUIPO)."""
    from src import events365
    ev, games = events365.load_events(), events365.load_games()
    if ev.empty or games.empty:
        return pd.DataFrame()
    goles = ev[(ev["type"] == "Goal") & (ev["subtype"] != "Own Goal")].dropna(subset=["player", "side"])
    goles = goles.merge(games[["game_id", "competition", "home_team", "away_team"]], on="game_id")
    goles["equipo"] = goles.apply(lambda r: r["home_team"] if r["side"] == "home" else r["away_team"], axis=1)
    largo = pd.concat([games[["game_id", "competition", "home_team"]].rename(columns={"home_team": "equipo"}),
                       games[["game_id", "competition", "away_team"]].rename(columns={"away_team": "equipo"})])
    partidos_eq = largo.groupby(["competition", "equipo"])["game_id"].nunique().rename("partidos_equipo")
    t = (goles.groupby(["competition", "equipo", "player"])
         .agg(goles=("game_id", "size"), partidos_con_gol=("game_id", "nunique"),
              penales=("subtype", lambda s: int((s == "Penalty").sum())))
         .reset_index().join(partidos_eq, on=["competition", "equipo"]))
    t["anota_pct"] = 100 * t["partidos_con_gol"] / t["partidos_equipo"]
    return t.sort_values("anota_pct", ascending=False)


@st.cache_data(ttl=6 * 3600, show_spinner="Resumiendo el análisis de mercados especiales...")
def _special_views(mtime: float, ligas: tuple, familias: tuple, umbral: float):
    """(resumen, por liga, patrones por equipo) del backtest filtrado: se guardan
    por filtro, así un clic en otra pestaña no los recalcula (~35 s antes)."""
    bt = load_special_backtest(mtime)
    datos = bt[bt["competition"].isin(ligas) & bt["familia"].isin(familias)]
    return (_special_summary(datos, umbral), _special_summary(datos, umbral, ["competition"]),
            special_markets.team_patterns(datos, umbral, min_picks=1))


def _special_summary(bt: pd.DataFrame, umbral: float, by: list[str] | None = None) -> pd.DataFrame:
    s = special_markets.summarize(bt, umbral, by)
    if s.empty:
        return s
    s["mejora"] = s["acierto_pct"] - s["base_pct"]
    s["veredicto"] = s.apply(special_markets.verdict, axis=1)
    return s


SPECIAL_COLUMNS = {
    "familia": "Familia", "mercado": "Mercado",
    "veredicto": st.column_config.Column("Veredicto", help=VEREDICTO_AYUDA),
    "picks": st.column_config.NumberColumn("Picks", help="Partidos en que el modelo daba al menos el umbral."),
    "acierto_pct": st.column_config.NumberColumn("Acierto", format="%.0f%%", help="De los picks (sin contar devueltos)."),
    "esperado_pct": st.column_config.NumberColumn("Esperado", format="%.0f%%", help="Lo que el modelo esperaba."),
    "base_pct": st.column_config.NumberColumn("Normal", format="%.0f%%",
                                             help="Con qué frecuencia sale el mercado en TODOS los partidos."),
    "mejora": st.column_config.NumberColumn("Aporte del modelo", format="%+.0f pts",
                                           help="Acierto de los picks − frecuencia normal."),
    "piso_pct": st.column_config.NumberColumn("Piso", format="%.0f%%",
                                             help="Acierto mínimo creíble (90% de confianza) con esa muestra."),
    "cuota_justa": st.column_config.NumberColumn("Cuota justa", format="%.2f",
                                                help="Cuota mínima para no perder plata con ese acierto."),
    "con_cuota": st.column_config.NumberColumn("Con cuota BWIN", help="Picks con la cuota de BWIN guardada."),
    "cuota_bwin": st.column_config.NumberColumn("Cuota BWIN", format="%.2f", help="Promedio de lo que pagaba BWIN."),
    "roi_pct": st.column_config.NumberColumn("Retorno BWIN", format="%+.0f%%",
                                            help="Ganancia por apuesta con la cuota real de BWIN (muestra chica "
                                                 "hasta que se acumulen semanas)."),
    "devueltos": st.column_config.NumberColumn("Devueltos", help="Hándicap entero / empate no válido: se devuelve."),
}


def _render_special_detail(picks: pd.DataFrame) -> None:
    if picks.empty:
        st.caption("Sin picks para ese detalle.")
        return
    d = picks.sort_values("utc_date", ascending=False).copy()
    d["Día"] = d["utc_date"].map(lambda x: to_bogota(x).strftime("%Y-%m-%d") if to_bogota(x) else str(x)[:10])
    d["Liga"] = d["competition"].map(lambda c: config.competition_name(c))
    d["Partido"] = d["home_team"] + " vs " + d["away_team"]
    d["Resultado"] = d["gano"].map(lambda g: "✔ acertado" if g == 1 else ("✘ fallado" if g == 0 else "↺ devuelto"))
    st.dataframe(d[["Día", "Partido", "marcador", "Resultado", "prob", "cuota", "mercado", "Liga"]],
                 hide_index=True, width="stretch", column_config={
                     "marcador": "Marcador", "mercado": "Mercado",
                     "prob": st.column_config.NumberColumn("Prob. del modelo", format="%.2f"),
                     "cuota": st.column_config.NumberColumn("Cuota BWIN", format="%.2f",
                                                            help="Solo partidos de los últimos días (365 borra "
                                                                 "las cuotas especiales a los ~10 días)."),
                 })


def render_advanced_tab() -> None:
    st.title("🧪 Avanzada — mercados especiales")
    ayuda(titulo="ℹ️ Cómo leer esto · mercados especiales", texto=
        "Hándicap asiático y de 3 vías, empate no válido, mercados por tiempo, goles por equipo, valla invicta, "
        "primer gol, penal, tarjeta roja, tiros al arco, fueras de juego y goleadores. Cada partido se predijo "
        "solo con los partidos anteriores (sin trampa) y se compara contra lo que pasó.")
    with st.expander("¿Por qué un 90% de acierto no siempre sirve?"):
        st.markdown(
            "- **Acierto alto ≠ buena apuesta.** 'Más de 0.5 goles' sale en 92% de los partidos y paga ~1.07: "
            "acertar mucho y ganar poco es lo mismo que no apostar.\n"
            "- Lo que importa es el **aporte del modelo**: cuánto sube el acierto de sus picks frente a la "
            "frecuencia normal del mercado, y si **BWIN paga más que la cuota justa** (la mínima para no perder).\n"
            "- El **piso** es el acierto mínimo creíble con esa muestra: con 20 picks, un 85% puede ser 70% real.\n"
            "- Las cuotas especiales de BWIN se guardan desde oct-2026 (365 las borra a los ~10 días): el "
            "'Retorno BWIN' tiene poca muestra al principio y se vuelve confiable con las semanas.\n"
            f"- **Qué pasa a Tips:** {TIPS_UMBRAL_AYUDA}")
    with st.expander("📖 Qué significa cada mercado"):
        st.markdown("**Favorito** = el equipo al que el modelo le da más goles esperados en ESE partido (puede ser "
                    "el local o el visitante); **no favorito** = el otro. **Devuelto** = no se gana ni se pierde: "
                    "la casa regresa lo apostado.")
        familia_de = {}
        for fam, merc, *_ in special_markets.goal_market_probs(special_markets.Match(1.5, 1.0)):
            familia_de[merc] = fam
        for merc in ("Tarjeta roja en el partido", "Sin tarjeta roja", "Penal en el partido", "Sin penal"):
            familia_de[merc] = "Eventos"
        grupos: dict[str, list[str]] = {}
        for m, t in special_markets.MARKET_HELP.items():
            grupos.setdefault(familia_de.get(m, "Otros"), []).append(f"- **{m}**: {t}")
        grupos["Estadísticas"] = [f"- **{n}: más/menos de X**: {t}" for n, t in special_markets.STAT_HELP.items()]
        orden = ["Hándicap asiático", "Hándicap 3 vías", "Goles por equipo", "Valla invicta", "Total de goles",
                 "Por tiempo", "Primer gol", "Eventos", "Estadísticas"]
        cols_ley = st.columns(2)
        for n, fam in enumerate([f for f in orden if f in grupos] + [f for f in grupos if f not in orden]):
            cols_ley[n % 2].markdown(f"**{fam}**\n" + "\n".join(grupos[fam]))
    with st.expander("⚖️ Cómo se resuelve un hándicap asiático (tabla)"):
        st.markdown(
            "Al equipo que apostaste se le **suma** (o resta) la línea al marcador final y se mira quién gana "
            "con ese ajuste. Ejemplo: **Santa Fe +0.5** y el partido termina Cúcuta 1-0 Santa Fe → Santa Fe "
            "perdió por 1; con el +0.5 queda −0.5 → **perdida**. Con +0.5 solo se gana si tu equipo gana o "
            "empata (es igual a la doble oportunidad). Las líneas de cuarto (.25 / .75) parten la plata en dos "
            "apuestas: una a la línea de abajo y otra a la de arriba, por eso pueden salir *medio ganadas* o "
            "*medio perdidas*.")
        margenes = {"Gana por 2+": 2, "Gana por 1": 1, "Empata": 0, "Pierde por 1": -1, "Pierde por 2": -2}
        icono = {1.0: "✔ gana", 0.5: "½ gana", 0.0: "↺ devuelve", -0.5: "½ pierde", -1.0: "✘ pierde"}
        tabla = pd.DataFrame([
            {"Línea de tu equipo": f"{l:+g}" if l else "0 (empate no válido)"}
            | {k: icono[special_markets.ah_settle(v, l)] for k, v in margenes.items()}
            for l in (2.5, 1.5, 1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75, -1.0, -1.5)])
        st.dataframe(tabla, hide_index=True, width="stretch")
        st.caption("Tu equipo es el que aparece en el pick (no importa si es local o visitante). "
                   "En Reportes → Mis apuestas cada selección trae su explicación con el marcador real.")
    archivo = special_markets.BACKTEST_PATH
    bt = load_special_backtest(archivo.stat().st_mtime if archivo.exists() else 0.0)
    if bt.empty:
        st.info("Todavía no está el análisis. Se genera con `python -m src.special_markets` (la captura "
                "automática lo actualiza una vez por día).")
        return

    f1, f2, f3 = st.columns([1.4, 1.4, 1])
    ligas = _league_multiselect(f1, "Ligas", sorted(bt["competition"].dropna().unique()), "av_ligas")
    familias_disp = sorted(bt["familia"].unique())
    familias = f2.multiselect("Familias de mercado", familias_disp, default=familias_disp, key="av_familias")
    umbral = f3.slider("Probabilidad mínima del modelo", 0.60, 0.90, 0.75, 0.05, key="av_umbral",
                       help="Un pick es un partido en que el modelo le daba al mercado al menos esta probabilidad.")
    datos = bt[bt["competition"].isin(ligas) & bt["familia"].isin(familias)]
    if datos.empty:
        st.caption("Sin datos en el filtro.")
        return
    resumen, por_liga_cache, patrones_cache = _special_views(
        archivo.stat().st_mtime if archivo.exists() else 0.0, tuple(ligas), tuple(familias), float(umbral))

    t_rank, t_liga, t_equipo, t_goleadores, t_proximos = st.tabs(
        ["Ranking de mercados", "Por liga", "Por equipo", "Goleadores", "Próximos partidos"])

    with t_rank:
        cand = resumen[resumen["veredicto"].isin(["Candidato", "Prometedor"])]
        k1, k2, k3 = st.columns(3)
        k1.metric("Mercados analizados", resumen["mercado"].nunique())
        k2.metric("Candidatos", int((resumen["veredicto"] == "Candidato").sum()))
        k3.metric("Prometedores", int((resumen["veredicto"] == "Prometedor").sum()))
        orden = {"Candidato": 0, "Prometedor": 1, "Alto pero obvio": 2, "Descartado": 3, "Muestra chica": 4,
                 "Sin picks": 5}
        tabla = resumen.assign(_o=resumen["veredicto"].map(orden)).sort_values(["_o", "mejora"],
                                                                                 ascending=[True, False])
        tabla["veredicto"] = tabla["veredicto"].map(VEREDICTO_ICONO)
        tabla["que_es"] = tabla["mercado"].map(special_markets.market_help)
        st.dataframe(tabla[list(SPECIAL_COLUMNS) + ["que_es"]], hide_index=True, width="stretch",
                     column_config={**SPECIAL_COLUMNS, "que_es": st.column_config.Column("Qué significa", width="large")})
        graf = resumen[resumen["picks"] >= 30].dropna(subset=["acierto_pct"])
        if not graf.empty:
            st.markdown("**Acierto de los picks vs frecuencia normal del mercado**")
            orden_y = graf.sort_values("mejora", ascending=False)["mercado"].tolist()
            tip = [alt.Tooltip("mercado:N", title="Mercado"), alt.Tooltip("picks:Q", title="Picks"),
                   alt.Tooltip("acierto_pct:Q", title="Acierto de los picks %", format=".0f"),
                   alt.Tooltip("base_pct:Q", title="Frecuencia normal %", format=".0f"),
                   alt.Tooltip("mejora:Q", title="Aporte del modelo (pts)", format="+.0f")]
            base_g = alt.Chart(graf)
            barras = base_g.mark_bar(color=COLOR_FUERTE, cornerRadiusEnd=4, height=14).encode(
                y=alt.Y("mercado:N", sort=orden_y, title=None, axis=alt.Axis(labelLimit=280)),
                x=alt.X("acierto_pct:Q", title="% de acierto", scale=alt.Scale(domain=[0, 100])), tooltip=tip)
            marca = base_g.mark_tick(color=COLOR_NEUTRO, thickness=3, size=20).encode(
                y=alt.Y("mercado:N", sort=orden_y), x="base_pct:Q", tooltip=tip)
            regla = alt.Chart(pd.DataFrame({"x": [umbral * 100]})).mark_rule(color="#e8a33a", strokeDash=[4, 3]
                                                                            ).encode(x="x:Q")
            st.altair_chart((barras + marca + regla).properties(height=alt.Step(30)), use_container_width=True)
            ayuda(titulo="ℹ️ Cómo leer esto · acierto por mercado especial", texto="Barra azul: acierto de los picks del modelo · marca gris: con qué frecuencia sale el mercado "
                       "en todos los partidos · línea naranja: el umbral. Arriba, los mercados donde el modelo más aporta. "
                       "Solo mercados con 30 picks o más.")
        if not cand.empty:
            merc = st.selectbox("Ver los picks de", cand.sort_values("mejora", ascending=False)["mercado"].tolist(),
                                key="av_rank_det")
            st.caption("ℹ️ " + special_markets.market_help(merc))
            _render_special_detail(datos[(datos["mercado"] == merc) & (datos["prob"] >= umbral)])

    with t_liga:
        por_liga = por_liga_cache
        por_liga = por_liga[por_liga["picks"] > 0].dropna(subset=["acierto_pct"])
        # Por defecto, solo candidatos y prometedores (con todos, la tabla queda muy ancha).
        mercados_liga = [m for m in cand.sort_values("mejora", ascending=False)["mercado"]
                         if m in set(por_liga["mercado"])][:8]
        elegidos = st.multiselect("Mercados del mapa", sorted(por_liga["mercado"].unique()), default=mercados_liga,
                                  key="av_liga_mercados")
        min_picks = st.slider("Mínimo de picks por celda", 1, 40, 10, key="av_liga_min")
        mapa = por_liga[por_liga["mercado"].isin(elegidos) & (por_liga["picks"] >= min_picks)].copy()
        if mapa.empty:
            st.caption("Ninguna combinación llega a ese mínimo.")
        else:
            mapa["liga"] = mapa["competition"].map(lambda c: config.competition_name(c))
            mapa["etiqueta"] = [f"{a:.0f}% · {n}" for a, n in zip(mapa["acierto_pct"], mapa["picks"])]
            filas_l = sorted(mapa["liga"].unique())
            cols_m = [m for m in elegidos if m in set(mapa["mercado"])]
            texto = mapa.pivot(index="liga", columns="mercado", values="etiqueta").reindex(
                index=filas_l, columns=cols_m).fillna("")
            dif = mapa.pivot(index="liga", columns="mercado", values="acierto_pct").reindex(
                index=filas_l, columns=cols_m) - umbral * 100
            texto.index.name = "Liga"
            colores = dif.apply(lambda c: c.map(lambda v: _diverging_cell_css(v, 15.0)))
            evento = st.dataframe(texto.style.apply(lambda _: colores, axis=None), width="stretch",
                                  key="av_mapa_sel", on_select="rerun", selection_mode="single-cell",
                                  height=min(35 * (len(texto) + 1) + 3, 520),
                                  column_config={"_index": st.column_config.Column("Liga", width=170),
                                                 **{m: st.column_config.Column(m, width=95) for m in texto.columns}})
            st.caption(f"Cada celda: acierto de los picks · cantidad. Azul = por encima de {umbral:.0%}; rojo = por "
                       "debajo. **Haz clic en una celda** para ver sus partidos.")
            marcadas = list(getattr(getattr(evento, "selection", None), "cells", None) or [])
            if marcadas:
                fila_pos, mercado_clic = marcadas[0]
                liga_clic = filas_l[int(fila_pos)]
                code = mapa.loc[mapa["liga"] == liga_clic, "competition"].iloc[0]
                st.markdown(f"**{liga_clic} · {mercado_clic}**")
                st.caption("ℹ️ " + special_markets.market_help(mercado_clic))
                _render_special_detail(datos[(datos["competition"] == code) & (datos["mercado"] == mercado_clic)
                                             & (datos["prob"] >= umbral)])

    with t_equipo:
        patrones = patrones_cache
        if patrones.empty:
            st.caption("Sin picks en el filtro.")
        else:
            c1, c2, c3 = st.columns([1.5, 1, 1])
            merc_eq = c1.multiselect("Mercados", sorted(patrones["mercado"].unique()),
                                     default=[m for m in cand["mercado"]] if not cand.empty else None,
                                     key="av_eq_mercados", placeholder="Todos")
            min_eq = c2.slider("Mínimo de picks", 4, 30, 8, key="av_eq_min")
            solo_consistentes = c3.toggle("Solo consistentes", value=True, key="av_eq_consist",
                                          help="≥75% en la primera Y en la segunda mitad de sus partidos: un "
                                               "patrón que se sostiene en el tiempo, no una racha.")
            p = patrones[patrones["picks"] >= min_eq]
            if merc_eq:
                p = p[p["mercado"].isin(merc_eq)]
            if solo_consistentes:
                p = p[(p["primera_mitad_pct"] >= umbral * 100) & (p["segunda_mitad_pct"] >= umbral * 100)]
            p = p.sort_values(["piso_pct", "picks"], ascending=False)
            p["competition"] = p["competition"].map(lambda c: config.competition_name(c))
            columnas_eq = ["equipo", "mercado", "picks", "acierto_pct", "primera_mitad_pct", "segunda_mitad_pct",
                           "piso_pct", "esperado_pct", "competition", "familia"]
            st.dataframe(p[columnas_eq], hide_index=True, width="stretch", column_config={
                "competition": "Liga", "equipo": "Equipo", "familia": "Familia", "mercado": "Mercado",
                "picks": "Picks", "acierto_pct": st.column_config.NumberColumn("Acierto", format="%.0f%%"),
                "esperado_pct": st.column_config.NumberColumn("Esperado", format="%.0f%%"),
                "primera_mitad_pct": st.column_config.NumberColumn("1ª mitad", format="%.0f%%",
                                                                  help="Sus picks más viejos."),
                "segunda_mitad_pct": st.column_config.NumberColumn("2ª mitad", format="%.0f%%",
                                                                  help="Sus picks más recientes: la prueba."),
                "piso_pct": st.column_config.NumberColumn("Piso", format="%.0f%%"),
            })
            ayuda(titulo="ℹ️ Cómo leer esto · patrones por equipo", texto="El equipo puede ser el favorito o el no favorito del pick (ej. 'No favorito +1.5' cuenta "
                       "para el equipo chico). Con muchos equipos × mercados, algunos patrones salen por azar: "
                       "por eso el filtro de consistencia y el piso.")
            if not p.empty:
                opciones = [f"{e} · {m}" for e, m in zip(p["equipo"], p["mercado"])]
                elegido = st.selectbox("Ver los partidos de", opciones, key="av_eq_det")
                e, m = elegido.split(" · ", 1)
                st.caption("ℹ️ " + special_markets.market_help(m))
                _render_special_detail(datos[((datos["favorito"] == e) | (datos["no_favorito"] == e))
                                             & (datos["mercado"] == m) & (datos["prob"] >= umbral)])

    with t_goleadores:
        archivo_ev = config.ROOT_DIR / "data" / "tracking" / "events_365" / "events.csv"
        gol = load_scorers(archivo_ev.stat().st_mtime if archivo_ev.exists() else 0.0)
        if gol.empty:
            st.caption("Todavía no hay eventos descargados.")
        else:
            g1, g2 = st.columns([1, 1])
            gol = gol[gol["competition"].isin(ligas)]
            equipos_g = g1.multiselect("Equipos", sorted(gol["equipo"].unique()), key="av_gol_equipos",
                                       placeholder="Todos")
            min_goles = g2.slider("Mínimo de goles", 1, 20, 5, key="av_gol_min")
            v = gol[gol["goles"] >= min_goles]
            if equipos_g:
                v = v[v["equipo"].isin(equipos_g)]
            v = v.assign(competition=v["competition"].map(lambda c: config.competition_name(c)))
            st.dataframe(v.head(200), hide_index=True, width="stretch", column_config={
                "competition": "Liga", "equipo": "Equipo", "player": "Jugador", "goles": "Goles",
                "partidos_con_gol": "Partidos con gol", "penales": "De penal",
                "partidos_equipo": "Partidos del equipo",
                "anota_pct": st.column_config.NumberColumn("Anota en", format="%.0f%%",
                                                          help="Partidos con gol / partidos del EQUIPO."),
            })
            ayuda(titulo="ℹ️ Cómo leer esto · goleadores", texto="'Anota en' = en qué % de los partidos de su equipo marcó (temporada actual y anterior). Sin "
                       "alineaciones no se sabe cuántos jugó: si se perdió partidos, su % real es mayor. Ni los "
                       "mejores pasan de ~60%: 'goles de jugador' no llega a 75% en ningún caso; sirve para "
                       "comparar contra la cuota de 'anota en cualquier momento'.")

    with t_proximos:
        _render_special_upcoming(cand, resumen, umbral)


def _render_special_upcoming(cand: pd.DataFrame, resumen: pd.DataFrame, umbral: float) -> None:
    if cand.empty:
        st.caption("Con el filtro actual no hay mercados candidatos o prometedores.")
        return
    c1, c2 = st.columns([1, 2])
    fecha = c1.date_input("Día", value=datetime.now(BOGOTA_TZ).date(), key="av_fecha")
    if not st.session_state.get("av_prox_on"):
        if c2.button("🔎 Buscar picks del día", key="av_prox_btn"):
            st.session_state["av_prox_on"] = True
        else:
            st.caption("Usa las mismas predicciones que Tips (la primera vez tarda 1-3 minutos).")
            return
    dia = load_day_predictions(fecha.isoformat())
    dia = dia[dia["competition"].isin(config.COMPETITIONS)] if not dia.empty else dia
    share_path = special_markets.SHARE_PATH
    share = pd.read_csv(share_path, index_col=0).iloc[:, 0].to_dict() if share_path.exists() else {}
    picks = special_markets.upcoming_picks(dia, cand["mercado"].tolist(), share, umbral) if not dia.empty else dia
    if picks is None or picks.empty:
        st.info("Ese día no hay partidos con picks en los mercados candidatos.")
        return
    # Probabilidad corregida: el modelo es sobreconfiado en algunos mercados;
    # se le resta lo que en el backtest prometió de más (acierto − esperado).
    ajuste = (resumen.set_index("mercado")["acierto_pct"] - resumen.set_index("mercado")["esperado_pct"]) / 100
    picks["prob_ajustada"] = (picks["prob"] + picks["mercado"].map(ajuste).fillna(0)).clip(0.01, 0.99)
    picks["veredicto"] = picks["mercado"].map(cand.set_index("mercado")["veredicto"]).map(VEREDICTO_ICONO)
    cuotas = []
    for r in picks.itertuples(index=False):
        lineas = load_bwin_special_lines(r.competition, r.home_team, r.away_team, r.utc_date)
        precio = special_markets.bwin_price(r.mercado, r.fav_local, lineas) if lineas is not None else None
        cuotas.append(precio[0] if precio else None)
    picks["cuota"] = cuotas
    picks["valor"] = 100 * (picks["prob_ajustada"] * picks["cuota"] - 1)
    picks["Hora"] = picks["utc_date"].map(lambda x: to_bogota(x).strftime("%H:%M") if to_bogota(x) else "")
    picks["Partido"] = picks["home_team"] + " vs " + picks["away_team"]
    picks["Liga"] = picks["competition"].map(lambda c: config.competition_name(c))
    picks = picks.sort_values(["valor", "prob_ajustada"], ascending=False, na_position="last")
    picks["que_es"] = picks["mercado"].map(special_markets.market_help)
    st.dataframe(picks[["Hora", "Liga", "Partido", "favorito", "mercado", "veredicto", "prob", "prob_ajustada",
                        "cuota", "valor", "que_es"]], hide_index=True, width="stretch", column_config={
        "que_es": st.column_config.Column("Qué significa", width="large"),
        "favorito": "Favorito", "mercado": "Mercado", "veredicto": "Mercado es",
        "prob": st.column_config.NumberColumn("Prob. modelo", format="%.2f"),
        "prob_ajustada": st.column_config.NumberColumn("Prob. corregida", format="%.2f",
                                                       help="Corrige lo que el modelo prometió de más en ese "
                                                            "mercado en el backtest."),
        "cuota": st.column_config.NumberColumn("Cuota BWIN", format="%.2f",
                                               help="Vacía = BWIN no ofrece ese mercado/línea para el partido."),
        "valor": st.column_config.NumberColumn("Valor", format="%+.0f%%",
                                               help="Prob. corregida × cuota − 1. Positivo = paga más de lo que "
                                                    "vale; negativo = no conviene aunque acierte seguido."),
    })
    st.caption("Experimental: estos mercados no entran todavía en el Plan del día de Tips. Un valor positivo con "
               "una cuota de 1.20 sigue fallando 1 de cada 5 veces; apuesta montos chicos.")


# ============================== PESTAÑA: CUOTAS ==============================
# Patrones por cuota previa (dic-2026, pedido del usuario): football-data.co.uk,
# 5 grandes ligas desde 2021/22 (src/odds_patterns.py; la tarea semanal los actualiza).

@st.cache_data(ttl=6 * 3600, show_spinner="Cargando cuotas históricas...")
def load_odds_history() -> pd.DataFrame:
    from src import odds_patterns
    return odds_patterns.load()


def _rango_cuota(iv) -> str:
    """Intervalo (1.3, 1.5] -> '1,30–1,50' (la última franja: '2,50 o más')."""
    if iv.right >= 10:
        return f"{iv.left:.2f} o más".replace(".", ",")
    return f"{iv.left:.2f}–{iv.right:.2f}".replace(".", ",")


def _tabla_diferencia(t: pd.DataFrame, col: str = "diferencia_pts", tope: float = 10.0):
    """Colorea la diferencia real − cuota: azul = pasa más de lo que dice la cuota."""
    return t.style.apply(lambda s: [_diverging_cell_css(v, tope) for v in s], subset=[col]) \
        .format(precision=1, na_rep="-")


def render_odds_tab() -> None:
    from src import odds_patterns as op

    st.title("📈 Patrones por cuota")
    ayuda(titulo="ℹ️ Cómo leer esto · patrones por cuota", texto=(
        "Partidos de las 5 grandes ligas (football-data.co.uk) con la **cuota promedio del mercado ANTES del "
        "partido** y lo que pasó. **Cuota promete** = probabilidad que da la cuota sin el margen de la casa. "
        "**Diferencia** = real − promete, en puntos: 🔵 pasa más de lo que dice la cuota, 🔴 menos. "
        "**Retorno** = ganancia por cada $100 apostados a la cuota promedio (la casa cobra su margen: lo "
        "normal es −2% a −8%). Con 100 partidos, una diferencia de ±8 puntos todavía puede ser azar; con "
        "1.000, ±3. Ambos marcan, corners, tarjetas y tiros al arco no tienen cuota en estos archivos: se "
        "muestran según la cuota del favorito. Se actualiza solo cada lunes."))
    try:
        df = load_odds_history()
    except Exception as e:
        st.warning(f"No se pudieron leer las cuotas históricas: {e}")
        return
    if df.empty:
        st.info("Todavía no hay cuotas históricas en data/external/football_data.")
        return
    c1, c2, c3 = st.columns([2, 2, 1])
    ligas = c1.multiselect("Ligas", sorted(df.liga.unique()), default=sorted(df.liga.unique()), key="cu_ligas")
    temporadas = sorted(df.temporada.unique())
    etiqueta = lambda t: f"20{t[:2]}/{t[2:]}"  # noqa: E731
    elegidas = c2.multiselect("Temporadas", temporadas, default=temporadas, format_func=etiqueta, key="cu_temp")
    solo_grandes = c3.toggle("Solo grandes", key="cu_grandes",
                             help="Bayern, Leverkusen, Arsenal, Real Madrid, Barcelona, City, United, Liverpool, "
                                  "Inter, Juventus, Atlético, PSG y Milan como favoritos.")
    d = df[df.liga.isin(ligas) & df.temporada.isin(elegidas)]
    if solo_grandes:
        d = d[d.fav.isin(op.GRANDES)]
    st.caption(f"{len(d):,} partidos".replace(",", "."))
    if d.empty:
        return

    st.subheader("Según la cuota del favorito")
    t = op.por_favorito(d).reset_index().rename(columns={"b": "Cuota del favorito"})
    t["Cuota del favorito"] = t["Cuota del favorito"].map(_rango_cuota)
    t["diferencia_pts"] = t["gana"] - t["cuota_promete"]
    t = t.rename(columns={"partidos": "Partidos", "cuota_promete": "Cuota promete %", "gana": "Gana %",
                          "empata": "Empata %", "pierde": "Pierde %", "rival_marca": "Rival marca %",
                          "ambos_marcan": "Ambos marcan %", "mas_2_5": "Más de 2.5 %", "corners": "Corners (total partido)",
                          "tarjetas": "Tarjetas (total partido)", "al_arco": "Tiros al arco (total partido)",
                          "al_arco_rival": "Tiros al arco (solo rival)",
                          "diferencia_pts": "Diferencia (gana)"})
    st.dataframe(_tabla_diferencia(t, "Diferencia (gana)"), hide_index=True, width="stretch")

    st.subheader("Grandes como favoritos, por equipo")
    minimo = st.slider("Cuota mínima del grande", 1.10, 2.50, 1.50, 0.05, key="cu_min")
    g = op.grandes_por_equipo(d, minimo).reset_index().rename(columns={
        "equipo": "Equipo", "partidos": "Partidos", "cuota_media": "Cuota media", "cuota_promete": "Cuota promete %",
        "gana": "Gana %", "empata": "Empata %", "pierde": "Pierde %", "rival_marca": "Rival marca %",
        "retorno": "Retorno %", "diferencia_pts": "Diferencia (gana)"})
    if g.empty:
        st.caption("Ningún grande tiene 8+ partidos con esa cuota en la selección.")
    else:
        st.dataframe(_tabla_diferencia(g, "Diferencia (gana)"), hide_index=True, width="stretch")

    st.subheader("Cuota vs. realidad: goles 2.5 y hándicap del no favorito")
    pr = op.precios(d).reset_index().rename(columns={
        "b": "Rango de cuota", "mercado": "Mercado", "partidos": "Partidos", "cuota_promete": "Cuota promete %",
        "real": "Real %", "diferencia_pts": "Diferencia", "retorno_%": "Retorno %"})
    if pr.empty:
        st.caption("Muy pocos partidos en la selección (se piden 50+ por rango).")
    else:
        pr["Rango de cuota"] = pr["Rango de cuota"].map(_rango_cuota)
        mercados = list(dict.fromkeys(pr["Mercado"]))
        ver = st.multiselect("Mercados", mercados, default=mercados[:2], key="cu_merc")
        st.dataframe(_tabla_diferencia(pr[pr["Mercado"].isin(ver)], "Diferencia"), hide_index=True,
                     width="stretch")


with tab_cuotas:
    render_odds_tab()


# ======================= PESTAÑA: ANALIZADOR DE CUOTAS =======================
# Dic-2026 (pedido del usuario): una apuesta principal + contraofertas del mismo
# partido y la probabilidad de cada escenario (src/bet_analyzer.py).

@st.cache_data(ttl=300, show_spinner="Buscando los partidos del día...")
def load_analyzer_matches(fecha_iso: str) -> list[dict]:
    from src import bet_analyzer
    return bet_analyzer.matches_of_day(fecha_iso)


@st.cache_data(ttl=120, show_spinner="Trayendo las cuotas de BWIN...")
def load_analyzer_lines(game_id: int) -> tuple:
    """(cuotas de BWIN, (matriz, goles local, goles visitante) | None)."""
    from src import bet_analyzer
    lineas = bet_analyzer.lines(game_id)
    return lineas, bet_analyzer.implied_matrix(lineas)


_MODOS_PAGO = {"Cuota": "Cuota", "Pago total": "Pago total (COP)", "Ganancia": "Ganancia (COP)"}


def _fila_apuesta(nombre: str, clave: str, ba, cat: dict, matriz, lineas: pd.DataFrame, modo: str,
                  por_defecto: list[str], monto_defecto: int):
    """Casillas de una apuesta (mercados, monto, cuota o pago). Devuelve Bet o None."""
    c1, c2, c3 = st.columns([3, 1, 1.2])
    # Valores iniciales por session_state (no default=/value=): "Cargar esta jugada" los cambia.
    st.session_state.setdefault(f"{clave}_m", [m for m in por_defecto if m in cat])
    st.session_state.setdefault(f"{clave}_s", monto_defecto)
    elegidos = c1.multiselect(nombre, list(cat), key=f"{clave}_m",
                              help="Si eliges varios mercados, la apuesta gana solo cuando se cumplen TODOS.",
                              placeholder="Elige uno o varios mercados")
    monto = c2.number_input("Apuestas (COP)", min_value=100, step=500, key=f"{clave}_s")
    if not elegidos:
        c3.empty()
        return None
    mascara = ba.combined_mask(cat, elegidos)
    push = ba.combined_push(cat, elegidos)
    devuelve_p = float(matriz[push].sum()) if push is not None else 0.0
    prob = float(matriz[mascara].sum())
    if prob <= 0:
        st.warning(f"{nombre}: esos mercados no se pueden cumplir a la vez en ningún marcador.")
        return None
    cuota_ini, origen = ba.suggested_odds(cat, elegidos, matriz, lineas)
    # La clave lleva los mercados: al cambiarlos, la casilla vuelve a la cuota de esa selección.
    clave_q = f"{clave}_q_{modo}_{'|'.join(elegidos)}"
    if modo == "Cuota":
        cuota = c3.number_input(_MODOS_PAGO[modo], min_value=1.01, value=float(cuota_ini), step=0.05, key=clave_q)
        original = cuota_ini
    else:
        devuelve = 0 if modo == "Pago total" else 1  # la ganancia no incluye lo apostado
        ini = max(int(round(monto * (cuota_ini - devuelve))), 1)
        plata = c3.number_input(_MODOS_PAGO[modo], min_value=1, value=ini, step=500, key=f"{clave_q}_{monto}")
        cuota, original = plata / monto + devuelve, ini / monto + devuelve
    if cuota <= 1:
        st.warning(f"{nombre}: el pago total tiene que ser mayor que lo apostado.")
        return None
    valor = prob * cuota + devuelve_p - 1
    nota = ""
    if abs(cuota - original) < 1e-6:
        nota = " · cuota de BWIN" if origen == "BWIN" else " · ⚠ cuota **estimada**: escribe la de tu casa"
    if push is not None and len(elegidos) > 1:
        nota += " · si empatan, algunas casas siguen con las demás a menor cuota; aquí se cuenta como devuelta"
    st.caption(f"Probabilidad **{prob:.1%}**" + (f" · te devuelven **{devuelve_p:.1%}**" if push is not None else "")
               + f" · cuota justa **{(1 - devuelve_p) / prob:.2f}** · tu cuota **{cuota:.2f}**{nota} · en "
               f"promedio {'ganas' if valor >= 0 else 'pierdes'} \\${abs(valor) * 100:.0f} por cada \\$100")
    return ba.Bet(nombre, mascara, float(cuota), float(monto), push)


GANANCIAS_MIN = [10, 20, 30, 50, 75, 100, 150, 200]  # % de lo apostado


@st.cache_data(ttl=600, show_spinner=False)
def load_recommended_play(game_id: int, home: str, away: str, total: int, ganancia: int, n: int):
    """Jugada con menos riesgo del partido (bet_analyzer.Play) o None."""
    from src import bet_analyzer as ba
    lineas, implicita = load_analyzer_lines(game_id)
    if implicita is None:
        return None
    return ba.recommend(implicita[0], ba.markets(home, away), lineas, total, ganancia / 100, n)


@st.cache_data(ttl=600, show_spinner=False)
def load_day_lines(ids: tuple) -> dict:
    """{game_id: (cuotas, matriz implícita | None)} de todos los partidos del día."""
    from src import bet_analyzer as ba
    return {g: (l, ba.implied_matrix(l)) for g, l in ba.lines_many(list(ids)).items()}


@st.cache_data(ttl=600, show_spinner="Analizando los partidos del día...")
def load_day_plays(partidos: tuple, total: int, ganancia: int, n: int) -> list:
    """[(game_id, Play | None)] con la jugada de menos riesgo de cada partido."""
    from src import bet_analyzer as ba
    datos, salida = load_day_lines(tuple(p[0] for p in partidos)), []
    for gid, home, away in partidos:
        lineas, implicita = datos[gid]
        salida.append((gid, ba.recommend(implicita[0], ba.markets(home, away), lineas, total, ganancia / 100, n)
                       if implicita else None))
    return salida


def _usar_jugada(gid: int, etiquetas: list[str], montos: list[float]) -> None:
    """Carga la jugada recomendada en las casillas (corre antes de redibujarlas).
    Sin contraoferta que convenga, su casilla queda vacía; sin jugada, todas."""
    n = max(len(etiquetas) - 1, 1)
    st.session_state["an_n"] = n
    for i in range(n + 1):
        hay = i < len(etiquetas)
        st.session_state[f"an_{gid}_{i}_m"] = [etiquetas[i]] if hay else []
        st.session_state[f"an_{gid}_{i}_s"] = max(int(montos[i]), 100) if hay else 1000
    st.session_state["an_auto"] = (gid, _casillas_jugada(gid))


def _casillas_jugada(gid: int) -> tuple:
    """Lo que hay ahora en las casillas de "Arma tu jugada"."""
    n = int(st.session_state.get("an_n", 1))
    return tuple((tuple(st.session_state.get(f"an_{gid}_{i}_m") or ()), st.session_state.get(f"an_{gid}_{i}_s"))
                 for i in range(n + 1))


def _preseleccionar(gid: int, jugada) -> None:
    """Deja puesta la jugada recomendada al abrir el partido y la actualiza si cambia
    (plata, ganancia mínima, cuotas), salvo que el usuario ya haya tocado las casillas."""
    previo = st.session_state.get("an_auto")
    if previo and previo[0] == gid and previo[1] != _casillas_jugada(gid):
        return
    _usar_jugada(gid, jugada.labels if jugada else [], jugada.stakes if jugada else [])


def _jugada_recomendada(p: dict, gid: int, partidos: list[dict]) -> None:
    """La oferta + contraoferta de menos riesgo del partido y los mejores del día."""
    st.subheader("🎯 Jugada recomendada")
    c1, c2, c3 = st.columns([1, 2, 1])
    plata = c1.number_input("Plata a repartir (COP)", min_value=1000, value=6000, step=1000, key="an_plata")
    gmin = c2.select_slider("Ganancia mínima si aciertas", GANANCIAS_MIN, value=30, format_func=lambda v: f"{v}%",
                            key="an_gmin", help="Sobre lo apostado: 30% de $6,000 = ganar al menos $1,800. Mientras "
                                                "más bajo, menos marcadores en rojo... y menos plata por acierto.")
    n_contra = c3.selectbox("Contraofertas", [1, 2, 3], key="an_nrec",
                            help="Hasta cuántas usar. En la simulación, pasar de una a dos casi no subió la "
                                 "probabilidad de ganar.")
    n = int(n_contra) + 1
    jugada = load_recommended_play(gid, p["home"], p["away"], int(plata), int(gmin), n)
    _preseleccionar(gid, jugada)
    if jugada is None:
        st.info("Con las cuotas actuales de BWIN ninguna jugada de este partido deja esa ganancia mínima.")
    else:
        st.dataframe(pd.DataFrame({
            "": ["Principal"] + ["Contraoferta"] * (len(jugada.labels) - 1), "Apuesta": jugada.labels,
            "Cuota BWIN": [f"{q:.2f}" for q in jugada.odds], "Apostar": [_pesos(s) for s in jugada.stakes]}),
            hide_index=True, width="stretch")
        if len(jugada.labels) == 1:
            st.caption("Aquí conviene ponerlo todo en la principal: ninguna contraoferta deja menos marcadores en rojo "
                       "sin bajar demasiado la probabilidad de ganar.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Terminas ganando", f"{jugada.win_prob:.1%}")
        m2.metric("Ganas al menos", _pesos(jugada.net))
        m3.metric("Marcadores en rojo", f"{jugada.red_scores} de 49",
                  help=f"De los 49 del mapa (0 a 6 goles por equipo). Entre todos suman "
                       f"{1 - jugada.win_prob:.1%} de probabilidad.")
        m4.metric("Resultado promedio", _pesos(jugada.average))
        st.button("⬇️ Volver a cargar esta jugada abajo", key=f"an_usar_{gid}", on_click=_usar_jugada,
                  args=(gid, jugada.labels, jugada.stakes), help="Ya viene puesta al abrir el partido. Úsalo para recuperarla si cambiaste las casillas.")

    with st.expander("⚖️ Menos riesgo o más ganancia: la mejor jugada de este partido para cada nivel"):
        filas = []
        for g in GANANCIAS_MIN:
            j = load_recommended_play(gid, p["home"], p["away"], int(plata), g, n)
            if j:
                filas.append({"Ganancia mínima": f"{g}%", "Terminas ganando": f"{j.win_prob:.1%}",
                              "Ganas al menos": _pesos(j.net), "En rojo": f"{j.red_scores} de 49",
                              "Resultado promedio": _pesos(j.average), "Jugada": " + ".join(j.labels)})
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")

    st.markdown("**🏆 Partidos del día con más probabilidad de ganar con este método**")
    dia = format_bogota(p["utc_date"]).split(" · ")[0]
    if not st.session_state.get(f"an_dia_{dia}"):
        if not st.button(f"Buscar en los {len(partidos)} partidos del {dia}", key=f"an_buscar_{dia}"):
            return
        st.session_state[f"an_dia_{dia}"] = True
    jugadas = load_day_plays(tuple((q["game_id"], q["home"], q["away"]) for q in partidos), int(plata), int(gmin), n)
    por_id, filas = {q["game_id"]: q for q in partidos}, []
    for g, j in jugadas:
        if j is None:
            continue
        q = por_id[g]
        textos = [f"{e} @{c:.2f} · {_pesos(s)}" for e, c, s in zip(j.labels, j.odds, j.stakes)]
        filas.append({"_p": j.win_prob, "Partido": f"{q['home']} vs {q['away']}",
                      "Hora": format_bogota(q["utc_date"]).split(" · ")[-1], "Terminas ganando": f"{j.win_prob:.1%}",
                      "En rojo": f"{j.red_scores} de 49", "Principal": textos[0], "Contraoferta": " | ".join(textos[1:]) or "Sin contraoferta",
                      "Ganas al menos": _pesos(j.net), "Promedio": _pesos(j.average)})
    sin = len(partidos) - len(filas)
    if filas:
        t = pd.DataFrame(filas).sort_values("_p", ascending=False).drop(columns="_p")
        st.dataframe(t, hide_index=True, width="stretch")
        st.caption("Ordenados por probabilidad de terminar ganando. La diferencia entre partidos suele ser chica: a igual "
                   "probabilidad, prefiere el de mejor promedio (última columna, desliza a la derecha).")
    if sin:
        st.caption(f"{sin} partido(s) sin cuotas suficientes en BWIN o sin ninguna jugada que deje esa ganancia.")


AYUDA_PRUEBA = """Eliges dos apuestas del mismo partido y escribes las cuotas de tu casa. La plata se reparte sola para que \
ganes lo mismo con cualquiera de las dos.

- **Aciertas:** la probabilidad de ganar alguna, según las cuotas de BWIN sin el margen de la casa.
- **Necesitas acertar:** lo mínimo para no perder plata a la larga con esas cuotas. Si es más alto que "Aciertas", la jugada \
pierde aunque gane seguido.
- **Marcadores por fuera:** en esos pierdes lo apostado.

**La idea de más de 1.5 goles + el 1-0 del favorito ya se midió** en 2.000 partidos de 2026 (más de 1.5 entre 1,15 y 1,30, cuotas \
reales de Rushbet y BWIN): ganó 87 de cada 100, pero necesitaba 94. **Perdió $7 por cada $100 apostados.** Cubrir más marcadores \
pierde más: el marcador exacto es el mercado donde la casa cobra más margen."""


def _prueba_contraoferta(p: dict, gid: int, matriz, cat: dict, lineas: pd.DataFrame) -> None:
    """Dos cuotas escritas a mano: cuánto poner en cada una, qué queda por fuera y si alcanza
    (pedido del usuario, dic-2026)."""
    from src import bet_analyzer as ba

    st.subheader("🧪 Prueba de contraoferta")
    plata = st.number_input("Plata total (COP)", min_value=1000, value=7200, step=100, key=f"pc_{gid}_plata")
    opciones, elegidas, cuotas = list(cat), [], []
    for i, (nombre, inicial) in enumerate((("Oferta", "Más de 1.5 goles"), ("Contraoferta", ba.favorite_score(matriz)))):
        c1, c2 = st.columns([3, 1])
        e = c1.selectbox(nombre, opciones, index=opciones.index(inicial), key=f"pc_{gid}_{i}")
        q, origen = ba.suggested_odds(cat, [e], matriz, lineas)
        # La key lleva el mercado: al cambiarlo, la cuota vuelve a la sugerida.
        cuotas.append(float(c2.number_input("Cuota", min_value=1.01, value=float(q), step=0.05, format="%.2f",
                                            key=f"pc_{gid}_{i}_{e}_q",
                                            help="Escribe la de tu casa. La que aparece es "
                                                 + ("la de BWIN." if origen == "BWIN" else "una estimación: BWIN no la publica."))))
        if origen != "BWIN" and abs(cuotas[-1] - q) < 0.005:
            st.caption(f"⚠ {e}: BWIN no publica esta cuota y {q:.2f} es una estimación. Escribe la de tu casa.")
        elegidas.append(e)
    if elegidas[0] == elegidas[1]:
        st.info("Elige dos apuestas distintas.")
        return
    r = ba.cover_test(matriz, cat, elegidas, cuotas, float(plata))
    puesto = sum(r.stakes)
    filas = [{"": n, "Apuesta": e, "Cuota": f"{q:.2f}", "Apostar": _pesos(s), "Cobras": _pesos(s * q),
              "Ganancia esperada": _pesos(s * q - puesto)}
             for n, e, q, s in zip(("Oferta", "Contraoferta"), elegidas, cuotas, r.stakes)]
    if not r.uncovered.empty and r.net > 0:
        filas.append({"": "Si falla", "Apuesta": "Marcadores por fuera", "Cuota": "-", "Apostar": "-", "Cobras": "-",
                      "Ganancia esperada": _pesos(float(r.uncovered["neto"].min()))})
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch", column_config={
        "Ganancia esperada": st.column_config.TextColumn(
            help="Lo que te queda si sale solo esa apuesta: lo que cobras menos lo apostado en las dos. Cambia con la plata total. "
                 "No es el promedio a la larga: ese es \"Resultado promedio\".")})
    if r.net <= 0:
        st.error(_md(f"**Pierdes plata aunque aciertes** ({_pesos(r.net)} en el mejor caso): con estas cuotas, ganar una no "
                     "alcanza a cubrir lo apostado en las dos."))
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ganas al menos", _pesos(r.net))
    m1.caption(f"{r.net / plata:+.1%} de lo apostado")
    m2.metric("Aciertas", f"{r.win_prob:.1%}")
    m3.metric("Necesitas acertar", f"{r.need_prob:.1%}", help="Para no perder plata a la larga con estas cuotas.")
    m4.metric("Resultado promedio", _pesos(r.average))
    m4.caption(f"{r.average / plata:+.1%} de lo apostado")
    if r.average < 0:
        st.warning(_md(f"**No alcanza.** Aciertas {r.win_prob:.0%} de las veces y necesitas {r.need_prob:.0%}: en promedio pierdes "
                   f"{_pesos(-r.average)} por jugada. Un fallo se lleva la ganancia de unas "
                   f"{-float(r.uncovered['neto'].min()) / r.net:.0f} jugadas acertadas."))
    else:
        st.success(f"**Con estas cuotas sí alcanza:** aciertas {r.win_prob:.0%} y necesitas {r.need_prob:.0%}. Es raro que pase: revisa "
                   "que las cuotas estén bien escritas y sigan vigentes.")
    if not r.uncovered.empty:
        st.markdown(f"**Marcadores por fuera: {r.uncovered['prob'].sum():.1%} de probabilidad**")
        ver, resto = r.uncovered.head(6), r.uncovered.iloc[6:]
        filas = [{"Marcador": f"{p['home']} {x.local} - {x.visita} {p['away']}", "Probabilidad": f"{x.prob:.1%}",
                  "Sale 1 de cada": f"{1 / x.prob:.0f}", "Pierdes": _pesos(-x.neto), "% de lo apostado": f"{x.neto / plata:.0%}"}
                 for x in ver.itertuples()]
        if resto["prob"].sum() >= 0.0005:
            peor = float(resto["neto"].min())
            filas.append({"Marcador": f"Otros {len(resto)} marcadores", "Probabilidad": f"{resto['prob'].sum():.1%}",
                          "Sale 1 de cada": f"{1 / resto['prob'].sum():.0f}", "Pierdes": f"hasta {_pesos(-peor)}",
                          "% de lo apostado": f"{peor / plata:.0%}"})
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
    ayuda(titulo="ℹ️ Cómo leer esto · prueba de contraoferta", texto=_md(AYUDA_PRUEBA))


def _mapa_marcadores(matriz, esc: pd.DataFrame, home: str, away: str, hasta: int = 6):
    """Cuadrícula local x visitante: probabilidad y si ese marcador deja plata."""
    e = esc[(esc["local"] <= hasta) & (esc["visita"] <= hasta)]
    tope = e["prob"].max()
    texto, css = {}, {}
    for r in e.itertuples(index=False):
        if r.neto > 0:
            icono, color = "✓", COLOR_FUERTE
        elif r.ganadas == 0 and r.devueltas == 0:
            icono, color = "✗", COLOR_DEBIL
        elif abs(r.neto) < 0.01:
            icono, color = "↩", COLOR_NEUTRO
        else:
            icono, color = "~", COLOR_NEUTRO
        fondo = _hex_mix("#2a2a2a", color, 0.3 + 0.7 * (r.prob / tope) ** 0.5)
        texto.setdefault(r.visita, {})[r.local] = f"{icono} {r.prob:.1%}"
        css.setdefault(r.visita, {})[r.local] = f"background-color: {fondo}; color: #ffffff; text-align: center"
    orden = range(hasta + 1)
    nombres = ([f"{home} {i}" for i in orden], [f"{away} {j}" for j in orden])
    t = pd.DataFrame(texto).reindex(index=orden, columns=orden)
    s = pd.DataFrame(css).reindex(index=orden, columns=orden)
    t.index, t.columns = nombres
    s.index, s.columns = nombres
    return t.style.apply(lambda _: s, axis=None)


def _texto_simulacion(cal: dict) -> str:
    """Cifras de la última calibración semanal para la ayuda del analizador."""
    sim = cal.get("simulacion") or {}
    j, uno = (sim.get("jugada") or {}).get("30%"), sim.get("exacto_1_1")
    texto = ""
    if uno:
        texto += (f"- **El marcador exacto es caro:** en {uno['partidos']} partidos, apostar siempre al 1-1 devolvió "
                  f"{uno['retorno']:+.0%}. Una contraoferta baja la probabilidad de perderlo todo, pero casi siempre "
                  "empeora el resultado promedio.\n")
    if j:
        texto += (f"- **Simulación de la jugada recomendada** en {j['partidos']} partidos ya jugados (una contraoferta, "
                  f"ganancia mínima 30%): prometía ganar el {j['promete']:.0%} de las veces y ganó el {j['acerto']:.0%}, "
                  f"con {j['rojos']:.0f} marcadores en rojo de 49 en promedio. Retorno: {j['retorno']:+.0%}. Cada fallo "
                  "se lleva todo lo apostado: **baja el riesgo de cada jugada, no le gana a la casa.**\n")
    return texto


def _estado_calibracion(cal: dict) -> None:
    """Parámetros vigentes del analizador, de dónde salen y si siguen acertando."""
    if not cal:
        st.caption("Sin calibración semanal guardada: se usan los valores base.")
        return
    prob, sim, p = cal.get("probabilidad") or {}, cal.get("simulacion") or {}, cal["params"]
    with st.expander(f"⚙️ Calibración semanal · {format_bogota(cal['generado']).split(' · ')[0]}"):
        st.caption(f"Se recalcula cada lunes con {prob.get('partidos', 0):,} partidos terminados (cuotas históricas de la "
                   "vista Cuotas y cuotas de BWIN). Los ajustes de probabilidad solo reemplazan a los valores base si "
                   f"mejoran en partidos que no se usaron para calcularlos. Esta semana: **{prob.get('motivo', '-')}**.")
        st.dataframe(pd.DataFrame([
            {"Parámetro": "Goles esperados", "Vigente": f"{p['goles'] - 1:+.1%}", "Base": "+0.0%",
             "Qué cambia": "Sube o baja los goles que dan las cuotas"},
            {"Parámetro": "Distancia favorito - rival", "Vigente": f"{p['ventaja'] - 1:+.1%}", "Base": "+0.0%",
             "Qué cambia": "Negativo: el favorito rinde menos de lo que se deduce de su cuota"},
            {"Parámetro": "Marcadores bajos (rho)", "Vigente": f"{p['rho']:.3f}", "Base": "-0.100",
             "Qué cambia": "Más negativo: más 0-0 y 1-1, menos 1-0 y 0-1"},
            {"Parámetro": "Probabilidad que se cede por menos rojos", "Vigente": f"{100 * p['red_tol']:g} puntos",
             "Base": "3 puntos", "Qué cambia": "Cuánto pesa dejar menos marcadores en rojo"},
        ]), hide_index=True, width="stretch")
        filas = [{"Ganancia mínima": g, "Partidos": j["partidos"], "Promete": f"{j['promete']:.1%}",
                  "Acertó": f"{j['acerto']:.1%}", "En rojo (de 49)": j["rojos"], "Retorno": f"{j['retorno']:+.1%}",
                  "Estado": "✓ dentro de lo normal" if abs(j["acerto"] - j["promete"]) <= 2 * j["error_estandar"]
                  else "⚠ se desvía"} for g, j in (sim.get("jugada") or {}).items()]
        if filas:
            st.markdown("**Lo que prometió y lo que acertó la jugada recomendada**")
            st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")


@st.fragment  # cambiar una casilla de acá no vuelve a ejecutar las otras pestañas
@st.cache_data(ttl=30, show_spinner=False)
def load_hedge_matches(fecha_iso: str) -> list:
    from src import hedge_calculator as hc
    return hc.matches_now(fecha_iso)


@st.cache_data(ttl=30, show_spinner=False)
def load_hedge_lines(game_id: int) -> pd.DataFrame:
    from src import bet_analyzer as ba
    return ba.lines(game_id)


@st.cache_data(ttl=6 * 3600, show_spinner="Comparando con los partidos capturados en vivo...")
def load_hedge_proposals(cuotas: tuple, meta: float) -> pd.DataFrame:
    from src import hedge_calculator as hc
    return hc.proposals(dict(cuotas), meta)


@st.cache_data(ttl=6 * 3600, show_spinner="Simulando tu oferta en partidos parecidos...")
def load_hedge_selection(claves: tuple, cuotas: tuple, montos: tuple, meta: float) -> dict | None:
    from src import hedge_calculator as hc
    return hc.selection_stats(list(claves), list(cuotas), list(montos), meta)


# Mercados que se ofrecen para la contraoferta y para escribir la cuota de otra casa
# (lista fija: así lo escrito no se pierde cuando BWIN cambia lo que publica).
def _hedge_cover_labels(home: str, away: str) -> list[str]:
    base = [f"Gana {home}", "Empate", f"Gana {away}", f"{home} o empate (1X)", f"{away} o empate (X2)",
            "Cualquiera gana (12)", f"Empate no válido: {home}", f"Empate no válido: {away}",
            "Ambos marcan: sí", "Ambos marcan: no"]
    for l in (0.5, 1.5, 2.5, 3.5, 4.5):
        base += [f"Más de {l:g} goles", f"Menos de {l:g} goles"]
    return base


def render_hedge_calculator() -> None:
    from src import bet_analyzer as ba
    from src import hedge_calculator as hc

    ayuda(titulo="ℹ️ Cómo leer esto · calculadora de cobertura", texto=(
        "1. Elige el partido (por jugar o **en vivo**).\n"
        "2. **Opciones propuestas:** cada mercado del partido con lo que pasó en los partidos capturados en vivo "
        "cuya cuota al inicio se parecía a la de ahora, con la regla *cubrir apenas la contraoferta asegure la meta; "
        "si nunca pasa, dejarla correr*.\n"
        "3. Elige una o varias opciones (tu **oferta**), escribe la cuota que tomaste y el monto.\n"
        "4. **Contraoferta ahora:** cuánto poner en cada mercado para que, salga lo que salga, la peor salida deje "
        "la mayor ganancia posible. En vivo se actualiza sola cada minuto.\n\n"
        "- **Cuota de otra casa:** si Rushbet, BetPlay u otra paga más por un mercado, escríbela: la contraoferta "
        "usa la mejor. Así es como la contraoferta puede tener valor.\n"
        "- **Honestidad del backtest (641 partidos, BWIN):** ninguna regla gana plata en total con una sola casa. "
        "Las que más aciertan terminan en ganancia 80-90% de las veces, pero el resto se pierde completo y el "
        "resultado total queda entre -3% y -10%. Cubrir sirve para asegurar cuando el partido va a tu favor, no "
        "es ganancia gratis.\n"
        "- Todo se liquida con el marcador de los **90 minutos**."))

    c_dia, c_partido = st.columns([1, 3])
    hoy = datetime.now(BOGOTA_TZ).date()
    # Si hoy ya no queda nada por jugar ni en vivo, abre en mañana.
    defecto = hoy if load_hedge_matches(hoy.isoformat()) else (pd.Timestamp(hoy) + pd.Timedelta(days=1)).date()
    dia = c_dia.date_input("Día", value=defecto, key="hc_fecha")
    partidos = load_hedge_matches(dia.isoformat())
    if not partidos:
        st.info("No hay partidos por jugar ni en vivo ese día en las ligas y copas del proyecto.")
        return
    por_id = {p["game_id"]: p for p in partidos}

    def _nombre(i):
        p = por_id[i]
        estado = (f"🔴 {p['minute']:.0f}' {p['home_score']}-{p['away_score']}" if p["live"] and p.get("minute")
                  else "🔴 En vivo" if p["live"] else format_bogota(p["utc_date"]))
        return f"{p['home']} vs {p['away']} · {config.competition_name(p['competition'])} · {estado}"

    gid = c_partido.selectbox("Partido", list(por_id), key=f"hc_partido_{dia.isoformat()}", format_func=_nombre)
    p = por_id[gid]
    home, away = p["home"], p["away"]
    lineas = load_hedge_lines(gid)
    cat = ba.markets(home, away)
    precios = ba._price_table(lineas)
    ahora = {k: (precios.get(cat[hc.label(k, home, away)].bwin) if cat[hc.label(k, home, away)].bwin else None)
             for k, _ in hc.OPCIONES}
    if not any(ahora.values()):
        st.info("BWIN todavía no publica cuotas de este partido.")
        return
    # Lista y no casilla numérica: st.number_input no admite el símbolo % en el formato.
    metas = [x / 2 for x in range(21)] + [float(x) for x in range(15, 55, 5)]
    meta = st.selectbox("Cubrir cuando la contraoferta asegure al menos (% de lo apostado en la oferta)",
                        metas, index=metas.index(2.0), format_func=lambda v: f"{v:g}%", key="hc_meta") / 100
    st.caption(f"**{100 * meta:g}%**: por cada \\$10,000 de tu oferta, cubrir cuando puedas asegurar al menos "
               f"**{_md(_pesos(meta * 10000))}**.")

    # 1) Propuestas
    st.markdown("#### Opciones propuestas para este partido")
    if p["live"]:
        st.caption("El partido ya empezó: estas cifras son para una oferta hecha al inicio, con las cuotas de BWIN "
                   "de ahora como referencia. Si ya apostaste, elige abajo lo que tienes y escribe la cuota que tomaste.")
    pr = load_hedge_proposals(tuple(sorted((k, float(v)) for k, v in ahora.items() if v)), meta)
    if pr.empty:
        st.info("Todavía no hay partidos capturados en vivo para comparar.")
        return
    st.dataframe(pd.DataFrame({
        "Opción": pr["clave"].map(lambda k: hc.label(k, home, away)),
        "Cuota BWIN": pr["cuota"].map("{:.2f}".format),
        "Termina en ganancia": pr["pct_ganancia"].map("{:.0f}%".format),
        "Te devuelven": pr["pct_devuelta"].map("{:.0f}%".format),
        "Resultado total": pr["roi"].map("{:+.1f}%".format),
        "Se pudo cubrir": pr["pct_cubierta"].map("{:.0f}%".format),
        "Minuto típico": pr["minuto"].map(lambda v: f"{v:.0f}'" if v == v and v is not None else "-"),
        "Ganancia asegurada típica": pr["asegurado"].map(lambda v: f"{v:.0f}%" if v == v and v is not None else "-"),
        "La contraoferta debe pagar": pr["cuota_min"].map(lambda v: f"≥ {v:.2f}" if v == v and v is not None else "-"),
    }), hide_index=True, use_container_width=True)
    st.caption(f"Cada fila: los {int(pr['n'].iloc[0])} partidos capturados en vivo con la cuota de inicio más parecida. "
               "**Termina en ganancia** = cubrió con ganancia o, sin cubrir, la oferta ganó. **Resultado total** = "
               "ganancia o pérdida sobre todo lo apostado (negativo = la casa gana a la larga). **Te devuelven** = "
               "empate sin cubrir en *empate no válido* (su cuota histórica se reconstruye con el 1X2). **La contraoferta "
               "debe pagar** = cuota que necesita la apuesta contraria (o 1/Σ si son dos) para asegurar la meta.")

    # 2) Selección
    etiquetas = {hc.label(k, home, away): k for k, _ in hc.OPCIONES if ahora.get(k)}
    defecto = [hc.label(pr["clave"].iloc[0], home, away)]
    sel = st.multiselect("Tu oferta: una o varias opciones (se combinan sobre el mismo partido)", list(etiquetas),
                         default=[d for d in defecto if d in etiquetas], key=f"hc_sel_{gid}")
    if not sel:
        st.info("Elige al menos una opción para empezar el análisis.")
        return
    base = pd.DataFrame({"Opción": sel, "Cuota tomada": [float(ahora[etiquetas[s]]) for s in sel],
                         "Monto": [float(round(100000 / len(sel), -3))] * len(sel)})
    ed = st.data_editor(base, hide_index=True, disabled=["Opción"], key=f"hc_ed_{gid}_{'|'.join(sel)}",
                        column_config={"Cuota tomada": st.column_config.NumberColumn(min_value=1.01, format="%.2f"),
                                       "Monto": st.column_config.NumberColumn(min_value=0.0, step=1000.0, format="$%.0f")})
    ed = ed.dropna()
    ed = ed[(ed["Cuota tomada"] > 1) & (ed["Monto"] > 0)]
    if ed.empty:
        st.info("Escribe una cuota mayor que 1 y un monto para cada opción.")
        return
    claves = [etiquetas[o] for o in ed["Opción"]]
    cuotas, montos = [float(x) for x in ed["Cuota tomada"]], [float(x) for x in ed["Monto"]]
    total = sum(montos)

    # 3) Análisis: historial de la selección
    st.markdown("#### Cómo le fue a esta oferta en partidos parecidos")
    s = load_hedge_selection(tuple(claves), tuple(round(c, 2) for c in cuotas), tuple(round(m, -2) for m in montos), meta)
    if s:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Termina en ganancia", f"{s['pct_ganancia']:.0f}%")
        m2.metric("Resultado total", f"{s['roi']:+.1f}%", help="Ganancia o pérdida sobre todo lo apostado (oferta + contraoferta).")
        m3.metric("Se pudo cubrir", f"{s['pct_cubierta']:.0f}%")
        m4.metric("Minuto típico de la cobertura", f"{s['minuto']:.0f}'" if s["minuto"] is not None else "-")
        st.caption(f"Simulado en los {s['n']} partidos con las cuotas de inicio más parecidas, con la contraoferta "
                   f"óptima en cada foto de 5 minutos y la meta de {meta:.1%}. Cuando no se pudo cubrir y la oferta "
                   "perdió, se perdió todo lo apostado.")

    # 4) Contraoferta ahora (en vivo se refresca sola)
    labels_cub = _hedge_cover_labels(home, away)
    with st.expander("✍️ Cuotas de otra casa para la contraoferta (opcional)"):
        st.caption("Escribe la cuota de Rushbet, BetPlay u otra casa donde pague más que BWIN. Se usa la mejor de las dos.")
        otras = st.data_editor(pd.DataFrame({"Mercado": labels_cub, "Otra casa": [float("nan")] * len(labels_cub)}),
                               hide_index=True, disabled=["Mercado"], key=f"hc_otras_{gid}",
                               column_config={"Otra casa": st.column_config.NumberColumn(min_value=1.01, format="%.2f")})
    otra = {m: float(q) for m, q in zip(otras["Mercado"], pd.to_numeric(otras["Otra casa"], errors="coerce"))
            if q == q and q > 1}
    entradas = [(cat[o].grid, q, m) for o, q, m in zip(ed["Opción"], cuotas, montos)]

    def _contraoferta():
        partido = next((x for x in load_hedge_matches(dia.isoformat()) if x["game_id"] == gid), p)
        h0, a0 = (int(partido["home_score"]), int(partido["away_score"])) if partido["live"] else (0, 0)
        lin = load_hedge_lines(gid)
        pt = ba._price_table(lin)
        opciones, origen = [], {}
        for etq in labels_cub:
            mk = cat.get(etq)
            if mk is None:
                continue
            qb = pt.get(mk.bwin) if mk.bwin else None
            qo = otra.get(etq)
            mejor = max([x for x in (qb, qo) if x] or [0])
            if mejor > 1:
                opciones.append((etq, mk.grid, mejor))
                origen[etq] = ("Otra casa" if qo and (not qb or qo > qb) else "BWIN", qb)
        st.markdown("#### Contraoferta ahora" + (f" · 🔴 {partido['minute']:.0f}' {h0}-{a0}"
                                                 if partido["live"] and partido.get("minute") else ""))
        sb = hc.sure_bet(opciones, h0, a0)
        if sb:
            st.success(f"💰 Hay una apuesta segura sin necesidad de oferta: las cuotas se cruzan y dejan "
                       f"{sb['ganancia']:.1%} de lo apostado. Reparto: " + ", ".join(
                           f"{k} {v:.0%} ({origen[k][0]})" for k, v in sb["montos"].items()))
        r = hc.best_cover(entradas, opciones, h0, a0)
        if r["montos"] and r["garantia"] >= meta * total:
            st.success(f"✅ **Cubre ahora:** salga lo que salga ganas al menos {_md(_pesos(r['garantia']))} "
                       f"({r['garantia'] / total:.1%} de la oferta).")
        elif r["montos"]:
            st.warning(f"⏳ **Todavía no:** con la mejor contraoferta de ahora, el peor caso queda en "
                       f"{_md(_pesos(r['garantia']))} (sin cubrir: {_md(_pesos(r['sin_cubrir']))}). La regla espera a que asegure "
                       f"{meta:.1%}.")
        else:
            st.info(f"Ninguna contraoferta mejora el peor caso ahora (sin cubrir: {_md(_pesos(r['sin_cubrir']))}).")
        if r["montos"]:
            st.dataframe(pd.DataFrame({
                "Mercado": list(r["montos"]),
                "Cuota": [f"{dict((o[0], o[2]) for o in opciones)[k]:.2f}" for k in r["montos"]],
                "Casa": [origen[k][0] for k in r["montos"]],
                "Apostar": [_pesos(round(v, -3)) for v in r["montos"].values()],
            }), hide_index=True, use_container_width=True)
        if len(claves) == 1 and hc.min_cover_odds(claves[0], cuotas[0], meta):
            st.caption(f"Con una sola oferta, la contraria tiene que pagar **≥ {hc.min_cover_odds(claves[0], cuotas[0], meta):.2f}** "
                       f"(o 1/Σ si son dos apuestas) para asegurar {meta:.1%}.")
        # Escenarios: probabilidad de cada marcador final todavía posible
        matriz = hc.live_matrix(lin, h0, a0) if (h0, a0) != (0, 0) or partido["live"] else None
        if matriz is None:
            imp = ba.implied_matrix(lin) if not lin.empty else None
            matriz = imp[0] if imp else None
        cub = [(dict((o[0], o[1]) for o in opciones)[k], dict((o[0], o[2]) for o in opciones)[k], v)
               for k, v in r["montos"].items()]
        nombres = list(ed["Opción"]) + list(r["montos"])
        todas = entradas + cub
        grupos = {}
        for h in range(ba.N):
            for a in range(ba.N):
                if h < h0 or a < a0:
                    continue
                pr_ = float(matriz[h, a]) if matriz is not None else None
                ganan = " + ".join(n + (" (devuelta)" if mk[h, a] == ba.VOID else "")
                                   for n, (mk, _, _) in zip(nombres, todas) if mk[h, a]) or "Ninguna"
                g = grupos.setdefault(ganan, {"prob": 0.0, "sin": hc.outcome_net(entradas, [], h, a),
                                              "con": hc.outcome_net(entradas, cub, h, a)})
                g["prob"] += pr_ or 0.0
        esc = pd.DataFrame([{"Ganan": k, **v} for k, v in grupos.items()]).sort_values("prob", ascending=False)
        esc = esc[esc["prob"] > 0.001] if matriz is not None else esc
        st.dataframe(pd.DataFrame({
            "Ganan": esc["Ganan"],
            "Probabilidad": esc["prob"].map("{:.1%}".format) if matriz is not None else "-",
            "Sin contraoferta": esc["sin"].map(_pesos),
            "Con la contraoferta": esc["con"].map(_pesos),
        }), hide_index=True, use_container_width=True)
        st.caption("Probabilidad de cada salida según las cuotas de BWIN de este momento (en vivo, con los goles que "
                   "faltan desde el marcador actual). Montos redondeados a $1.000: la ganancia real puede variar unos pesos.")

    st.fragment(_contraoferta, run_every=60 if p["live"] else None)()


def render_bet_analyzer_tab() -> None:
    st.title("🧮 Analizador de cuotas")
    vista = st.segmented_control("Vista", ["🎯 Oferta y contraoferta", "🛡️ Calculadora de cobertura"],
                                 default="🎯 Oferta y contraoferta", key="an_vista", label_visibility="collapsed")
    if vista == "🛡️ Calculadora de cobertura":
        render_hedge_calculator()
    else:
        _render_analyzer_main()


def _render_analyzer_main() -> None:
    from src import bet_analyzer as ba

    cal = ba.calibration()

    ayuda(titulo="ℹ️ Cómo leer esto · analizador de cuotas", texto=(
        "Elige un partido, arma tu **apuesta principal** y una o varias **contraofertas** del mismo partido. La "
        "ventana calcula la probabilidad de cada marcador y te dice en cuáles ganas, en cuáles no, y cuánta plata "
        "queda.\n\n"
        "- **De dónde sale la probabilidad:** de los goles esperados que explican las cuotas de BWIN (1X2, goles y "
        "ambos marcan), quitando el margen de la casa y con los ajustes de la calibración de cada lunes.\n"
        "- **Cuota justa:** la que no le daría ventaja a nadie. Si la tuya es menor, en promedio pierdes.\n"
        "- **Varios mercados en una apuesta:** gana solo si se cumplen todos. BWIN no publica esa cuota combinada: "
        "aparece una estimada y hay que escribir la de tu casa.\n"
        "- **Empate no válido:** si empatan te devuelven lo apostado (↩ en el mapa). La jugada recomendada no lo usa.\n"
        "- **Jugada recomendada:** entre los demás mercados con cuota de BWIN, busca la principal y la contraoferta que "
        f"dejan menos marcadores en rojo, cediendo como mucho {100 * ba.params()['red_tol']:g} puntos de probabilidad "
        "frente a la más segura, y reparte la plata para ganar parecido salga la que salga.\n"
        + _texto_simulacion(cal) +
        "- Todo se liquida con el marcador de los **90 minutos**."))
    _estado_calibracion(cal)

    c_dia, c_partido = st.columns([1, 3])
    dia = c_dia.date_input("Día", value=datetime.now(BOGOTA_TZ).date(), key="an_fecha")
    partidos = load_analyzer_matches(dia.isoformat())
    if not partidos:
        st.info("No hay partidos por jugar ese día en las ligas y copas del proyecto.")
        return
    por_id = {p["game_id"]: p for p in partidos}
    gid = c_partido.selectbox(
        "Partido", list(por_id), key=f"an_partido_{dia.isoformat()}",
        format_func=lambda i: f"{por_id[i]['home']} vs {por_id[i]['away']} · "
                              f"{config.competition_name(por_id[i]['competition'])} · "
                              f"{format_bogota(por_id[i]['utc_date'])}")
    p = por_id[gid]
    lineas, implicita = load_analyzer_lines(gid)
    if implicita is None:
        st.info("BWIN todavía no publica las cuotas de resultado y goles de este partido: sin ellas no se puede "
                "calcular la probabilidad de cada marcador.")
        return
    matriz, hx, ax = implicita
    cat = ba.markets(p["home"], p["away"])
    st.caption(f"Goles esperados según las cuotas: {p['home']} **{hx:.2f}** · {p['away']} **{ax:.2f}**")

    _jugada_recomendada(p, gid, partidos)
    _prueba_contraoferta(p, gid, matriz, cat, lineas)

    st.subheader("Arma tu jugada")
    c_modo, c_n = st.columns([3, 1])
    modo = c_modo.radio("Escribir", list(_MODOS_PAGO), horizontal=True, key="an_modo",
                        help="Pago total = todo lo que recibes si gana (incluye lo apostado). "
                             "Ganancia = lo que recibes menos lo apostado.")
    st.session_state.setdefault("an_n", 1)
    n_contra = c_n.number_input("Contraofertas", min_value=0, max_value=5, step=1, key="an_n")
    apuestas = [_fila_apuesta("Principal", f"an_{gid}_0", ba, cat, matriz, lineas, modo,
                              [], 5000)]
    for i in range(1, int(n_contra) + 1):
        apuestas.append(_fila_apuesta("Contraoferta" if n_contra == 1 else f"Contraoferta {i}", f"an_{gid}_{i}", ba,
                                      cat, matriz, lineas, modo,
                                      [], 1000))
    if apuestas[0] is None:
        st.info("Elige los mercados de la apuesta principal para ver los escenarios.")
        return
    bets = [b for b in apuestas if b is not None]
    esc = ba.scenarios(matriz, bets)
    r = ba.summary(esc)
    total = sum(b.stake for b in bets)

    st.subheader("Qué puede pasar")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pierdes todo", f"{r['pierde_todo']:.1%}", help="Probabilidad de que no gane ninguna de tus apuestas.")
    m2.metric("Terminas ganando plata", f"{r['gana_plata']:.1%}")
    m3.metric("Total apostado", _pesos(total))
    m4.metric("Resultado promedio", _pesos(r["promedio"]),
              help="Lo que quedaría en promedio por cada vez que haces este mismo juego de apuestas.")
    t = ba.by_outcome(esc)
    st.dataframe(pd.DataFrame({
        "Qué apuesta gana": t["ganan"], "Probabilidad": t["prob"].map("{:.1%}".format),
        "Te queda (neto)": t["neto"].map(_pesos)}), hide_index=True, width="stretch")
    if r["devuelven"] > 0:
        st.caption(f"↩ En {r['devuelven']:.1%} de los casos no gana ninguna, pero te devuelven lo del empate no válido.")
    if r["gana_alguna_pero_pierde"] > 0:
        st.caption(f"⚠ En {r['gana_alguna_pero_pierde']:.1%} de los casos ganas una apuesta pero igual pierdes plata: "
                   "lo que paga no cubre el total apostado.")

    if len(bets) > 1:
        solo = ba.summary(ba.scenarios(matriz, bets[:1]))
        st.markdown("**¿Sirve la contraoferta?**")
        st.dataframe(pd.DataFrame([
            {"Jugada": nombre, "Pierdes todo": f"{x['pierde_todo']:.1%}", "Si pierdes todo": _pesos(-s),
             "Terminas ganando": f"{x['gana_plata']:.1%}", "Resultado promedio": _pesos(x["promedio"])}
            for nombre, x, s in (("Solo la principal", solo, bets[0].stake),
                                 ("Con contraoferta" if len(bets) == 2 else "Con contraofertas", r, total))]),
            hide_index=True, width="stretch")

    st.subheader("Marcadores donde pierdes todo")
    pierde = esc[ba.loses_all(esc)]
    if pierde.empty:
        st.success("Con estas apuestas siempre gana al menos una o te devuelven plata.")
    else:
        ver, resto = pierde.head(12), pierde.iloc[12:]
        filas = [{"Marcador": f"{p['home']} {x.local} - {x.visita} {p['away']}", "Probabilidad": f"{x.prob:.1%}",
                  "Sale 1 de cada": f"{1 / x.prob:.0f}", "Pierdes": _pesos(x.neto)} for x in ver.itertuples()]
        if not resto.empty and resto["prob"].sum() >= 0.0005:
            filas.append({"Marcador": f"Otros {len(resto)} marcadores", "Probabilidad": f"{resto['prob'].sum():.1%}",
                          "Sale 1 de cada": f"{1 / resto['prob'].sum():.0f}", "Pierdes": _pesos(resto["neto"].iloc[0])})
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")

    st.markdown("**Mapa de marcadores**")
    st.dataframe(_mapa_marcadores(matriz, esc, p["home"], p["away"]), width="stretch")
    fuera = float(esc.loc[(esc["local"] > 6) | (esc["visita"] > 6), "prob"].sum())
    st.caption("✓ ganas plata · ✗ pierdes todo · ~ recuperas una parte · ↩ quedas en cero (devuelta). Más intenso = más probable."
               + (f" Marcadores con 7+ goles de un equipo: {fuera:.1%}." if fuera >= 0.0005 else ""))

    cubrir = ba.cover_options(matriz, bets, cat, lineas)
    if not cubrir.empty:
        st.subheader("¿Qué otro marcador cubrir?")
        st.dataframe(pd.DataFrame({
            "Marcador": cubrir["marcador"], "Probabilidad": cubrir["prob"].map("{:.1%}".format),
            "Cuota BWIN": cubrir["cuota"].map("{:.2f}".format), "Cuota justa": cubrir["cuota_justa"].map("{:.2f}".format),
            "Apostar para quedar en cero": cubrir["monto"].map(_pesos),
            "Pierdes todo bajaría a": cubrir["pierde_todo"].map("{:.1%}".format),
            "Efecto en el promedio": cubrir["costo"].map(_pesos)}), hide_index=True, width="stretch")
        st.caption("Cada fila es una contraoferta más, por separado: cuánto apostarle para no perder plata si sale ese "
                   "marcador, y cuánto cambia tu resultado promedio por agregarla.")


with tab_analizador:
    render_bet_analyzer_tab()


with tab_avanzada:
    render_advanced_tab()
