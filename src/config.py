"""Configuración central del pipeline: credenciales y códigos de competición."""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# La consola de Windows suele quedar en cp1252, que no puede imprimir acentos ni
# símbolos como "⚠" y hace crashear los prints. Forzamos UTF-8 en stdout/stderr.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

FOOTBALL_DATA_API_KEY = os.getenv("FOOTBALL_DATA_API_KEY", "")
FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Códigos de competición de football-data.org para las 5 grandes ligas + Champions.
# "EL" (Europa League) es la excepción: football-data.org no la incluye en su
# plan gratis (verificado contra su API y su tabla de cobertura — hace falta su
# plan de €49/mes), así que corre sobre Goal API en vez de football-data.org.
# Ver src/europa_league.py: ahí vive TODO lo específico de esa fuente, aislado
# a propósito para que un problema con ella nunca afecte a las otras 6.
COMPETITIONS = {
    "PL": "Premier League",
    "PD": "LaLiga",
    "SA": "Serie A",
    "BL1": "Bundesliga",
    "FL1": "Ligue 1",
    "PPL": "Primeira Liga (Portugal)",  # dic-2026: antes solo liga de apoyo
    "CL": "Champions League",
    "EL": "Europa League",
    "ECL": "Conference League",
    "COL": "Liga BetPlay (Colombia)",
    "CBP": "Copa BetPlay (Colombia)",
    "NT": "Selecciones (Nations League)",
}

# Copas nacionales (dic-2026): solo en Tips, con su propio modelo por categoría
# (src/cup_model.py). No van en COMPETITIONS: no tienen jornadas que seguir.
DOMESTIC_CUPS = {
    "CDR": "Copa del Rey",
    "FAC": "FA Cup",
    "EFL": "EFL Cup",
    "CIT": "Coppa Italia",
    "DFB": "DFB-Pokal",
    "CDF": "Coupe de France",
    "SCE": "Supercopa de España",
    "CSH": "Community Shield",
    "SCI": "Supercoppa Italiana",
    "DFS": "DFL-Supercup",
    "TDC": "Trophée des Champions",
}


# Ligas que solo usa el plan de banca (dic-2026, pedido del usuario): comparan casas, sin modelo
# propio, y se consultan los días con pocos partidos de las ligas principales (value_feed.day_leagues).
PLAN_LEAGUES = {
    "ELC": "Championship (Inglaterra)", "EL1": "League One (Inglaterra)", "EL2": "League Two (Inglaterra)", "BEL": "Bélgica", "SCO": "Escocia",
    "SB": "Serie B (Italia)", "TUR": "Turquía", "ARG": "Argentina", "BRA": "Brasil", "CHI": "Chile",
    "ECU": "Ecuador", "PER": "Perú", "URU": "Uruguay", "BOL": "Bolivia", "SUE": "Suecia", "NOR": "Noruega",
    "FIN": "Finlandia", "IRL": "Irlanda", "POL": "Polonia", "CRO": "Croacia", "RUM": "Rumania",
    "KOR": "Corea del Sur", "JP2": "Japón 2",
    "EGY": "Egipto", "SAU": "Arabia Saudita (Saudi Pro League)",
}


def competition_name(code: str) -> str:
    return COMPETITIONS.get(code) or DOMESTIC_CUPS.get(code) or PLAN_LEAGUES.get(code) or code

# Competiciones que NO vienen de football-data.org (ver comentario arriba).
# "NT" (selecciones) tampoco: football-data.org solo tiene Mundial/Eurocopa, y
# nada de eso corre fuera de esos torneos — ver src/national_teams.py.
# "ECL" (Conference League): mismo caso que la Europa League (oct-2026).
# "COL" (Liga BetPlay): tampoco está en football-data.org; corre sobre 365scores
# (src/colombia.py). El nombre del conjunto quedó de cuando todas las fuentes
# externas eran Goal API: hoy significa "no viene de football-data.org".
# "CBP" (Copa BetPlay): también 365scores (src/copa_betplay.py).
GOAL_API_COMPETITIONS = {"EL", "ECL", "NT", "COL", "CBP"}

# Competiciones que se predicen con la fuerza de OTRA (sin modelo propio): la
# Copa BetPlay tiene muy pocos partidos por equipo (eliminatorias, rotación),
# así que usa la fuerza de los equipos en la Liga BetPlay (pedido del usuario,
# nov-2026). Equipos de Primera B no tienen fuerza en la liga: no se predicen.
STRENGTH_FROM = {"CBP": "COL"}


def strength_code(code: str) -> str:
    """Competición de la que salen las fuerzas de equipo para predecir `code`."""
    return STRENGTH_FROM.get(code, code)

# Qué módulo aislado resuelve cada competición fuera de football-data.org. Los
# puntos de integración (app.py, resolve_predictions.py, fetch_football_data.py)
# despachan por acá en vez de tener el nombre del módulo repetido/hardcodeado
# en cada uno — agregar una fuente nueva es sumar una entrada acá.
def goal_api_module(code: str):
    if code == "EL":
        from . import europa_league
        return europa_league
    if code == "ECL":
        from . import conference_league
        return conference_league
    if code == "COL":
        from . import colombia
        return colombia
    if code == "CBP":
        from . import copa_betplay
        return copa_betplay
    if code == "NT":
        from . import national_teams
        return national_teams
    raise KeyError(f"'{code}' no es una competición de Goal API conocida.")

# Ligas "de apoyo": NO se muestran ni se predicen en el dashboard; solo aportan
# la fuerza doméstica de equipos de Europa League que no juegan en las 5
# grandes (AZ, NEC, Benfica...) — ver cross_competition_strength.py. Están en el
# plan gratis de football-data.org. Se guardan versionadas en git (no en
# data/processed/, que no se versiona y se pierde en cada reinicio de
# Streamlit Cloud) — ver support_leagues.py.
# La Primeira Liga (PPL) salió de acá en dic-2026: ahora es liga completa.
SUPPORT_LEAGUES = {"DED": "Eredivisie"}
SUPPORT_LEAGUES_DIR = ROOT_DIR / "data" / "tracking" / "support_leagues"
# Temporadas ya cerradas, versionadas: no se vuelven a pedir nunca (season_store.py).
CLOSED_SEASONS_DIR = ROOT_DIR / "data" / "tracking" / "closed_seasons"


def matches_path(code: str, season: int) -> Path:
    """CSV de partidos de una competición/temporada: data/processed/ si existe;
    si no, la temporada cerrada versionada; si no, la copia de las ligas de
    apoyo (si existe)."""
    procesado = PROCESSED_DIR / f"matches_{code}_{season}.csv"
    if procesado.exists():
        return procesado
    for carpeta in (CLOSED_SEASONS_DIR, SUPPORT_LEAGUES_DIR):
        versionado = carpeta / f"matches_{code}_{season}.csv"
        if versionado.exists():
            return versionado
    return procesado


# Competiciones tipo copa donde, si un equipo no tiene NINGÚN partido propio
# todavía (rotación normal del torneo), se usa su fuerza calculada en su liga
# doméstica como respaldo en vez de omitir el partido — ver
# src/cross_competition_strength.py. Distinto a GOAL_API_COMPETITIONS a
# propósito: hoy coinciden en "EL", pero son dos decisiones independientes
# (de dónde vienen los partidos vs. qué hacer si falta la fuerza de un equipo).
CUP_STYLE_COMPETITIONS = {"EL", "ECL"}

# Total de tarjetas como lo cuentan Rushbet, BetPlay, BWIN y Pinnacle (dic-2026): amarilla 1, roja 2 y máximo
# 3 por jugador. Las fuentes no suman la segunda amarilla de un expulsado, así que doble amarilla = 1 + 2 = 3.
STAT_WEIGHT = {"tarjetas_rojas": 2}


def card_total(yellow, red):
    """Tarjetas como las cuenta la casa. Sirve para números y columnas."""
    return yellow + STAT_WEIGHT["tarjetas_rojas"] * red


# Plan gratuito de football-data.org: 10 peticiones/minuto.
REQUESTS_PER_MINUTE = 10
