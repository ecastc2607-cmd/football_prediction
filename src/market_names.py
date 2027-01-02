"""
Nombres de mercados en inglés, más cortos, en todas las vistas (pedido del
usuario, ene-2027): Ambos anotan = BTTS, Tarjetas = Cards, Más de 2.5 = +2.5, Más corners = +Corners...

Solo cambia lo que se MUESTRA. Los nombres en español son claves de tips_log,
predictions_log, los backtests y los filtros: por eso se traduce al dibujar
(`install` envuelve las funciones de Streamlit) y no en los datos. Las opciones
elegidas, las celdas editadas y las columnas seleccionadas vuelven con su nombre original.

En los textos corridos solo se traduce el nombre del mercado ("Tarjetas",
"ambos marcan"); la palabra suelta en minúscula ("sus tarjetas") sigue en español.
"""
from __future__ import annotations

import copy
import functools
import re

import pandas as pd

RAW = "\u200b"  # un texto que empieza así no se traduce (el glosario)

# nombre: (en español, qué tiene que pasar o cómo se lee)
DICTIONARY = {
    "1X2": ("Resultado", "1 = gana el local · X = empate · 2 = gana el visitante"),
    "DC": ("Doble oportunidad (double chance)", "Cubre dos resultados. 1X = local o empate · X2 = visitante o empate · 12 = gana cualquiera"),
    "DNB": ("Empate no válido (draw no bet)", "Tu equipo debe ganar; si empatan, te devuelven lo apostado"),
    "AH": ("Hándicap asiático", "Getafe +1: si pierde por 1, te devuelven; si empata o gana, aciertas"),
    "Goals": ("Total de goles", "+2.5 = tres goles o más entre los dos · -2.5 = dos o menos"),
    "BTTS": ("Ambos anotan (both teams to score)", "Los dos equipos hacen al menos un gol"),
    "CS": ("Valla invicta (clean sheet)", "El equipo no recibe goles"),
    "Corners": ("Tiros de esquina", "+9.5 = diez o más entre los dos"),
    "Cards": ("Tarjetas", "-4.5 = cuatro o menos entre los dos; la roja cuenta 2"),
    "Fouls": ("Faltas", "Faltas cometidas entre los dos"),
    "Offsides": ("Fueras de juego", "En la columna Fuerza sale como Offs"),
    "SoT": ("Tiros al arco (shots on target)", "Solo los que van a puerta: gol o atajada del arquero"),
    "Shots": ("Disparos totales", "Todos: al arco, desviados y bloqueados"),
    "+Cards, +Corners, +SoT...": ("Quién tiene más", "El equipo que saca más que el otro; no es el total"),
    "3-way HC": ("Hándicap de 3 vías", "Como el hándicap, pero el empate pierde: no devuelven"),
    "Win": ("Partidos ganados", "En las columnas resumidas: % de partidos ganados"),
    "Spec": ("Especial de Avanzada", "El mercado especial más probable del partido"),
}

GLOSSARY = RAW + "\n\n| Nombre | En español | Cómo se lee |\n|---|---|---|\n" + "\n".join(
    f"| **{k}** | {a} | {b} |" for k, (a, b) in DICTIONARY.items()) + """

**Signos:** **+2.5** = más de 2.5 · **-2.5** = menos de 2.5. En **AH** el signo va junto al equipo y es ventaja, no cantidad. \
En la columna Fuerza: ▲ fortaleza · ▼ debilidad · = parejo."""


def header_help(nombre: str) -> str | None:
    """Explicación de un encabezado ("Cards (+3.5)", "+SoT", "BTTS %") para el mouse; None si no es un mercado."""
    base = re.sub(r" \(.*\)$| %$", "", nombre)
    if base.startswith("+") and base[1:2].isalpha():
        que = DICTIONARY.get(base[1:].capitalize() if base[1:] != "SoT" else "SoT")
        return f"{que[0]}: qué equipo tendrá más que el otro." if que else None
    if re.fullmatch(r"[+-]\d+\.\d+", base):
        return f"{'Más' if base[0] == '+' else 'Menos'} de {base[1:]} goles."
    que = DICTIONARY.get(base)
    return f"{que[0]}. {que[1]}." if que else None


# Celda, opción o título que es SOLO el nombre del mercado.
_ENTERO = {"Resultado (1X2)": "1X2", "Goles": "Goals", "Goles (Over/Under 2.5)": "Goals +/-2.5", "Total de goles": "Total goals", "Goles por equipo": "Team goals",
           "T. amarillas": "Yellow cards", "T. rojas": "Red cards"}
_MERCADO = {**_ENTERO, "Resultado": "1X2"}  # "Resultado" a secas también es ganó/perdió: solo en columnas de mercado

_LINEA = r"(?=\d+[.,]\d)"
_NOMBRES = [  # en cualquier texto; el orden importa (lo más largo primero)
    (r"\b[Aa]mbos (?:equipos )?(?:anotan|marcan|marcaron)\b", "BTTS"),
    (r"\bResultado \(1X2\)", "1X2"),
    (r"\b[Dd]oble oportunidad\b", "DC"),
    (r"\b[Ee]mpate no válido\b", "DNB"),
    (r"\b[Hh]ándicap asiático\b", "AH"), (r"\bHA (?=[+-]?\d)", "AH "),
    (r"\bHándicap (?:de )?3 vías\b", "3-way HC"),
    (r"\bNO deja valla invicta\b", "sin CS"), (r"\b[Dd]eja (?:la )?valla invicta\b", "CS"), (r"\b[Vv]alla invicta\b", "CS"),
    (r"\bMás tarjetas\b", "+Cards"), (r"\bMás corners\b", "+Corners"), (r"\bMás faltas\b", "+Fouls"),
    (r"\bMás fueras de juego\b", "+Offsides"), (r"\bMás tiros al arco\b", "+SoT"),
    (r"\b[Tt]iros al arco\b|\b[Rr]emates (?:al arco|a puerta)\b", "SoT"),
    (r"\b[Dd]isparos totales\b|\b[Rr]emates totales\b", "Shots"),
    (r"\b[Ff]ueras de juego\b", "Offsides"),
    (r"\b[Tt]iros de esquina\b|\b[Ss]aques de [Ee]squina\b", "Corners"), (r"\bCórners\b", "Corners"), (r"\bcórners\b", "corners"),
    (r"\b[Cc]orners, faltas y tarjetas\b", "Corners, fouls y cards"), (r"\bcorners/faltas/tarjetas\b", "corners/fouls/cards"),
    (r"\bCorners/faltas/tarjetas\b", "Corners/fouls/cards"), (r"\bcorners/tarjetas\b", "corners/cards"),
    (r"\bTarjetas\b", "Cards"), (r"\bFaltas\b", "Fouls"),
    (r"\bOver/Under ", "+/-"), (r"\bOver " + _LINEA, "+"),
    # "Favorito más de 1.5" son goles; "Favorito +1.5" sería hándicap.
    (r"\b((?:No f|F)avorito|[12]T) más de (\d+\.\d+)(?! goles)", r"\1 +\2 goals"),
    (r"\b((?:No f|F)avorito|[12]T) menos de (\d+\.\d+)(?! goles)", r"\1 -\2 goals"),
    (r"(?:\bMás|(?<=: )más) de " + _LINEA, "+"), (r"(?:\bMenos|(?<=: )menos) de " + _LINEA, "-"),
    (r"\bMás de (?=\d+ (?:goles|c[oó]rners|tarjetas)\b)", "+"), (r"\bMenos de (?=\d+ (?:goles|c[oó]rners|tarjetas)\b)", "-"),
    (r"(?<=[+-]\d\.\d) goles\b|(?<=[+-]\d) goles\b", " goals"),
    (r"([+-]\d+(?:\.\d+)?) tarjetas\b", r"\1 cards"), (r"([+-]\d+(?:\.\d+)?) faltas\b", r"\1 fouls"),
    (r"\bGoles(?= (?:\+/-)?\d+\.\d| \(otra línea\)|:)", "Goals"),
]
# Celdas, encabezados y opciones: además, las palabras en minúscula.
_CELDAS = [(r"\bmás de " + _LINEA, "+"), (r"\bmenos de " + _LINEA, "-"),
           (r"(?<=\d\.\d) goles\b|(?<=\d\.\d\d) goles\b", " goals"), (r"\btarjetas\b", "cards"), (r"\bfaltas\b", "fouls")]
_TEXTO_RE = [(re.compile(a), b) for a, b in _NOMBRES]
_CELDA_RE = _TEXTO_RE + [(re.compile(a), b) for a, b in _CELDAS]


@functools.lru_cache(maxsize=20000)
def _cambia(texto: str, celda: bool) -> str:
    if texto.startswith(RAW):
        return texto
    if texto in _ENTERO:
        return _ENTERO[texto]
    for patron, nuevo in (_CELDA_RE if celda else _TEXTO_RE):
        texto = patron.sub(nuevo, texto)
    if not celda:  # en negrita van los nombres: "**1T más de 0.5**"
        texto = re.sub(r"\*\*[^*\n]{1,60}\*\*", lambda m: _cambia(m.group(), True), texto)
    return texto


def text(x):
    """Texto corrido: solo los nombres de mercado."""
    return _cambia(str(x), False) if isinstance(x, str) else x


def cell(x):
    """Celda, encabezado u opción de una lista."""
    return _cambia(str(x), True) if isinstance(x, str) else x


def market(x):
    """Celda de una columna de mercado: ahí "Resultado" es el 1X2."""
    return _MERCADO.get(x, cell(x)) if isinstance(x, str) else x


def _es_mercado(col) -> bool:
    return isinstance(col, str) and col.lower() in ("mercado", "market", "mercado_txt", "categoria")


def frame(d: pd.DataFrame, indice: bool = True) -> pd.DataFrame:
    """Copia con las celdas de texto traducidas; los nombres de las columnas no cambian."""
    d = d.copy()
    for i, col in enumerate(d.columns):
        s = d.iloc[:, i]
        if not (pd.api.types.is_object_dtype(s.dtype) or pd.api.types.is_string_dtype(s.dtype)):
            continue
        nuevo = s.map(market if _es_mercado(col) else cell)
        if not nuevo.equals(s):
            d.isetitem(i, nuevo)
    if indice and not isinstance(d.index, pd.MultiIndex) and d.index.dtype == object:
        d.index = d.index.map(cell)
    return d


def _tabla(datos):
    if isinstance(datos, pd.DataFrame):
        return frame(datos)
    if isinstance(datos, pd.io.formats.style.Styler):
        estilo = copy.copy(datos)  # los colores se calculan por etiqueta: el índice queda igual
        estilo.data = frame(datos.data, indice=False)
        return estilo
    return datos


def _config(datos, config: dict | None) -> dict | None:
    """Títulos de columna traducidos como etiqueta: la selección sigue devolviendo el nombre original."""
    d = getattr(datos, "data", datos)
    salida = dict(config or {})
    for k, v in salida.items():
        if isinstance(v, str):
            salida[k] = cell(v)
        elif isinstance(v, dict):
            salida[k] = {**v, **({"label": cell(v["label"])} if v.get("label") else {}),
                         **({"help": text(v["help"])} if v.get("help") else {})}
    if isinstance(d, pd.DataFrame) and d.columns.nlevels == 1:
        for c in d.columns:
            v = salida.get(c, {})
            if not isinstance(c, str) or not isinstance(v, dict):
                continue
            extra = {} if v.get("label") or cell(c) == c else {"label": cell(c)}
            if not v.get("help") and header_help(cell(c)):
                extra["help"] = RAW + header_help(cell(c))
            if extra:
                salida[c] = {**v, **extra}
    return salida or config


def _grafico(chart):
    """Copia del gráfico con datos, orden, dominios y títulos traducidos."""
    import altair as alt

    def campo(v):
        if isinstance(v, str):
            return market(v)
        return [campo(x) for x in v] if isinstance(v, (list, tuple)) else v

    def recorre(x):
        if isinstance(x, pd.DataFrame):
            return
        if isinstance(x, alt.SchemaBase):
            for k, v in list(x._kwds.items()):
                if k == "data" and isinstance(v, pd.DataFrame):
                    x._kwds[k] = frame(v, indice=False)
                elif k in ("sort", "domain") and isinstance(v, (list, tuple)):
                    x._kwds[k] = campo(v)
                elif k == "title" and isinstance(v, str):
                    x._kwds[k] = cell(v)
                else:
                    recorre(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                recorre(v)
        elif isinstance(x, dict):
            for v in x.values():
                recorre(v)

    nuevo = chart.copy(deep=True)
    recorre(nuevo)
    return nuevo


_TEXTOS = ("markdown", "caption", "title", "header", "subheader", "text", "info", "warning", "error", "success",
           "expander", "button", "download_button", "link_button", "checkbox", "toggle", "popover",
           "number_input", "text_input", "text_area", "slider", "date_input", "file_uploader")
_OPCIONES = ("selectbox", "multiselect", "radio", "segmented_control", "pills", "select_slider")
_ARGS_TEXTO = ("label", "body", "help", "placeholder", "caption")


def _envuelve(nombre: str, original):
    @functools.wraps(original)
    def nuevo(self, *args, **kw):
        for k in _ARGS_TEXTO:
            if isinstance(kw.get(k), str):
                kw[k] = text(kw[k])
        if nombre == "metric":
            args = tuple(cell(a) for a in args)
            kw = {k: cell(v) if k in ("label", "value", "delta") else v for k, v in kw.items()}
        elif nombre == "tabs":
            args = ([cell(t) for t in args[0]], *args[1:]) if args else args
        elif args and isinstance(args[0], str):
            args = (text(args[0]), *args[1:])
        if nombre in _OPCIONES:
            fmt = kw.get("format_func", str)
            kw["format_func"] = lambda o: cell(fmt(o))
        elif nombre in ("dataframe", "data_editor") and args:
            datos = args[0]
            kw["column_config"] = _config(datos, kw.get("column_config"))
            visto = _tabla(datos)
            salida = original(self, visto, *args[1:], **kw)
            if nombre == "data_editor" and isinstance(salida, pd.DataFrame) and len(salida) == len(datos.index):
                datos, visto = getattr(datos, "data", datos), getattr(visto, "data", visto)
                salida = salida.copy()
                salida.index = datos.index
                for c in datos.columns:  # lo que no se editó vuelve con su nombre original
                    igual = [a == b for a, b in zip(salida[c], visto[c])]
                    if isinstance(datos[c].iloc[0] if len(datos) else None, str):
                        salida[c] = [o if ig else s for o, s, ig in zip(datos[c], salida[c], igual)]
            return salida
        elif nombre == "table" and args:
            args = (_tabla(args[0]), *args[1:])
        elif nombre == "altair_chart" and args:
            args = (_grafico(args[0]), *args[1:])
        return original(self, *args, **kw)

    nuevo._market_names = original
    return nuevo


def install(st) -> None:
    """Envuelve las funciones de Streamlit que dibujan. Se puede llamar en cada ejecución: no se acumula."""
    from streamlit.delta_generator import DeltaGenerator

    for nombre in (*_TEXTOS, *_OPCIONES, "metric", "tabs", "dataframe", "data_editor", "table", "altair_chart"):
        actual = getattr(DeltaGenerator, nombre, None)
        if actual is None or hasattr(actual, "_market_names"):
            continue
        setattr(DeltaGenerator, nombre, _envuelve(nombre, actual))
        setattr(st, nombre, getattr(st._main, nombre))
