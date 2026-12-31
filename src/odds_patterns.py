"""
Patrones por cuota PREVIA al partido (dic-2026, pedido del usuario).

Fuente: CSV de football-data.co.uk (5 grandes ligas, 2021/22 en adelante) en
data/external/football_data/. Desde Colombia el sitio no carga (bloqueo por
DNS): se bajaron las copias del Internet Archive (web.archive.org), que son
los archivos originales.

Cuotas usadas: promedio del mercado ANTES del partido (Avg*, no las de cierre).
Solo hay cuotas de 1X2, goles 2.5 y hándicap asiático; ambos marcan, corners,
tarjetas y tiros al arco se miran según la cuota del favorito (no tienen cuota
propia en estos archivos).

Uso:
    python -m src.odds_patterns               # análisis en pantalla
    python -m src.odds_patterns --actualizar  # baja la temporada en curso y guarda el reporte

La tarea semanal (capture.yml, los lunes) corre --actualizar: refresca los CSV
de la temporada en curso (y de la anterior, por si se cerró) y escribe
data/tracking/odds_patterns_report.txt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import contextlib
import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone

from . import config

DATA_DIR = config.ROOT_DIR / "data" / "external" / "football_data"
REPORT_PATH = config.ROOT_DIR / "data" / "tracking" / "odds_patterns_report.txt"
URL = "https://www.football-data.co.uk/mmz4281/{temporada}/{liga}.csv"
LIGAS = {"E0": "Premier", "SP1": "LaLiga", "I1": "Serie A", "D1": "Bundesliga", "F1": "Ligue 1"}
GRANDES = {  # nombres de football-data.co.uk
    "Bayern Munich": "Bayern", "Leverkusen": "Leverkusen", "Arsenal": "Arsenal", "Real Madrid": "Real Madrid",
    "Man City": "Man City", "Man United": "Man United", "Liverpool": "Liverpool", "Inter": "Inter",
    "Juventus": "Juventus", "Ath Madrid": "Atlético", "Paris SG": "PSG", "Milan": "Milan", "Barcelona": "Barcelona",
}


def load() -> pd.DataFrame:
    filas = []
    for f in sorted(DATA_DIR.glob("*.csv")):
        liga, temporada = f.stem.split("_")
        d = pd.read_csv(f, encoding="latin-1", on_bad_lines="skip")
        d["liga"], d["temporada"] = LIGAS.get(liga, liga), temporada
        filas.append(d)
    df = pd.concat(filas, ignore_index=True).dropna(subset=["FTHG", "FTAG", "AvgH", "AvgD", "AvgA"])
    num = ["FTHG", "FTAG", "AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5", "AHh", "AvgAHH", "AvgAHA",
           "HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR"]
    df = df.assign(**{c: pd.to_numeric(df.get(c), errors="coerce") for c in num}).copy()
    local_fav = df["AvgH"] <= df["AvgA"]
    df["fav"] = np.where(local_fav, df["HomeTeam"], df["AwayTeam"])
    df["fav_local"] = local_fav
    df["c_fav"] = np.where(local_fav, df["AvgH"], df["AvgA"])
    margen = 1 / df["AvgH"] + 1 / df["AvgD"] + 1 / df["AvgA"]
    df["p_fav"] = (1 / df["c_fav"]) / margen
    df["gf"] = np.where(local_fav, df["FTHG"], df["FTAG"])
    df["gc"] = np.where(local_fav, df["FTAG"], df["FTHG"])
    df["goles"] = df["FTHG"] + df["FTAG"]
    df["corners"] = df["HC"] + df["AC"]
    df["tarjetas"] = config.card_total(df["HY"] + df["AY"], df["HR"].fillna(0) + df["AR"].fillna(0))
    df["al_arco"] = df["HST"] + df["AST"]
    df["al_arco_rival"] = np.where(local_fav, df["AST"], df["HST"])
    return df


def _ah_pago(margen: float, linea: float) -> float:
    """Resultado por unidad apostada en hándicap asiático, sin la cuota:
    +1 gana, +0.5 medio gana, 0 devuelve, -0.5 medio pierde, -1 pierde.
    Las líneas de cuarto (0.25, 0.75…) son media apuesta a cada línea vecina."""
    if abs((linea * 4) % 2) == 1:  # cuarto
        return (_ah_pago(margen, linea - 0.25) + _ah_pago(margen, linea + 0.25)) / 2
    return float(np.sign(margen + linea))


def _precio(nombre: str, cuota, gano, cuota_contra, cortes, pago=None) -> pd.DataFrame:
    """`gano` 1/0 (o fracción en hándicap); `pago`: resultado del hándicap
    (+1…-1) para calcular el retorno exacto con medias y devoluciones."""
    x = pd.DataFrame({"c": cuota, "cc": cuota_contra, "y": gano,
                      "pago": pago if pago is not None else np.where(np.asarray(gano) > 0, 1.0, -1.0)}).dropna()
    x["justa"] = (1 / x.c) / (1 / x.c + 1 / x.cc)
    x["b"] = pd.cut(x.c, list(cortes))
    t = x.groupby("b", observed=True).agg(partidos=("y", "size"), cuota_promete=("justa", "mean"), real=("y", "mean"))
    t["diferencia_pts"] = 100 * (t.real - t.cuota_promete)
    ganancia = np.where(x.pago > 0, x.pago * (x.c - 1), x.pago)
    t["retorno_%"] = pd.Series(100 * ganancia, index=x.index).groupby(x.b, observed=True).mean()
    t[["cuota_promete", "real"]] *= 100
    t.insert(0, "mercado", nombre)
    return t[t.partidos >= 50].round(1)


def por_favorito(df: pd.DataFrame, cortes=(1, 1.3, 1.5, 1.7, 2.0, 2.5, 10)) -> pd.DataFrame:
    x = df.assign(b=pd.cut(df["c_fav"], list(cortes)))
    t = x.groupby("b", observed=True).agg(
        partidos=("gf", "size"), cuota_promete=("p_fav", "mean"),
        gana=("gf", lambda s: (s > x.loc[s.index, "gc"]).mean()),
        empata=("gf", lambda s: (s == x.loc[s.index, "gc"]).mean()),
        pierde=("gf", lambda s: (s < x.loc[s.index, "gc"]).mean()),
        rival_marca=("gc", lambda s: (s > 0).mean()),
        ambos_marcan=("gc", lambda s: ((s > 0) & (x.loc[s.index, "gf"] > 0)).mean()),
        mas_2_5=("goles", lambda s: (s > 2.5).mean()),
        corners=("corners", "mean"), tarjetas=("tarjetas", "mean"), al_arco=("al_arco", "mean"),
        al_arco_rival=("al_arco_rival", "mean"))
    for c in ("cuota_promete", "gana", "empata", "pierde", "rival_marca", "ambos_marcan", "mas_2_5"):
        t[c] *= 100
    return t.round(1)


def grandes_por_equipo(df: pd.DataFrame, min_cuota: float = 1.5, min_partidos: int = 8) -> pd.DataFrame:
    """Cada grande como favorito con cuota >= `min_cuota`: lo que prometía la
    cuota contra lo que pasó."""
    alta = df[df.fav.isin(GRANDES) & (df.c_fav >= min_cuota)]
    if alta.empty:
        return pd.DataFrame()
    gana = alta.gf > alta.gc
    t = pd.DataFrame({"equipo": alta.fav.map(GRANDES), "c": alta.c_fav, "p": alta.p_fav, "gana": gana,
                      "empata": alta.gf == alta.gc, "pierde": alta.gf < alta.gc, "rival_marca": alta.gc > 0,
                      "retorno": np.where(gana, alta.c_fav - 1, -1)}).groupby("equipo").agg(
        partidos=("c", "size"), cuota_media=("c", "mean"), cuota_promete=("p", "mean"), gana=("gana", "mean"),
        empata=("empata", "mean"), pierde=("pierde", "mean"), rival_marca=("rival_marca", "mean"),
        retorno=("retorno", "mean"))
    for c in ("cuota_promete", "gana", "empata", "pierde", "rival_marca", "retorno"):
        t[c] *= 100
    t["diferencia_pts"] = t.gana - t.cuota_promete
    return t[t.partidos >= min_partidos].sort_values("diferencia_pts", ascending=False).round(1)


def precios(df: pd.DataFrame) -> pd.DataFrame:
    partes = [
        _precio("Más de 2.5 goles", df["Avg>2.5"], (df.goles > 2.5).astype(float), df["Avg<2.5"],
                (1, 1.4, 1.6, 1.8, 2.0, 2.3, 2.7, 20)),
        _precio("Menos de 2.5 goles", df["Avg<2.5"], (df.goles < 2.5).astype(float), df["Avg>2.5"],
                (1, 1.4, 1.6, 1.8, 2.0, 2.3, 2.7, 20)),
    ]
    # Hándicap asiático del NO favorito (AHh es la línea del local).
    linea_nf = np.where(df.fav_local, -df.AHh, df.AHh)  # línea que recibe el no favorito
    c_nf = np.where(df.fav_local, df.AvgAHA, df.AvgAHH)
    c_f = np.where(df.fav_local, df.AvgAHH, df.AvgAHA)
    dif_nf = np.where(df.fav_local, df.FTAG - df.FTHG, df.FTHG - df.FTAG)
    ah = pd.DataFrame({"linea": linea_nf, "dif": dif_nf, "c": c_nf, "cc": c_f}).dropna()
    ah["pago"] = [_ah_pago(d, l) for d, l in zip(ah.dif, ah.linea)]
    # "real": probabilidad equivalente sin devoluciones (medio ganado cuenta medio).
    ah["y"] = (ah.pago + 1) / 2
    for linea, z in ah.groupby("linea"):
        if linea > 0 and len(z) >= 150:
            partes.append(_precio(f"No favorito +{linea:g} (hándicap)", z.c, z.y, z.cc,
                                  (1, 1.8, 1.9, 2.0, 2.1, 20), pago=z.pago))
    return pd.concat(partes)


def _temporadas_recientes(hoy: datetime | None = None) -> list[str]:
    """Temporada en curso y la anterior en formato '2627' (arrancan en julio)."""
    hoy = hoy or datetime.now(timezone.utc)
    ini = hoy.year if hoy.month >= 7 else hoy.year - 1
    return [f"{(ini - 1) % 100:02d}{ini % 100:02d}", f"{ini % 100:02d}{(ini + 1) % 100:02d}"]


def _bajar(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=60).read()


def _es_csv(b: bytes) -> bool:
    return b[:3] == b"Div" or b"FTHG" in b[:400]


def update(temporadas: list[str] | None = None) -> dict[str, str]:
    """Baja los CSV de `temporadas`: directo del sitio y, si no responde (desde
    Colombia está bloqueado), la copia más reciente del Internet Archive. Solo
    reemplaza un archivo si el nuevo tiene al menos las mismas filas."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    estado = {}
    for temporada in temporadas or _temporadas_recientes():
        for liga in LIGAS:
            url, destino, datos = URL.format(temporada=temporada, liga=liga), DATA_DIR / f"{liga}_{temporada}.csv", None
            for fuente in ("sitio", "archivo"):
                try:
                    if fuente == "sitio":
                        b = _bajar(url)
                    else:
                        time.sleep(3)  # el Internet Archive limita las consultas seguidas
                        cdx = json.loads(_bajar("http://web.archive.org/cdx/search/cdx?url=" + url.split("://", 1)[1]
                                                + "&output=json&filter=statuscode:200&limit=-1"))
                        if len(cdx) < 2:
                            continue
                        time.sleep(3)
                        b = _bajar(f"http://web.archive.org/web/{cdx[-1][1]}id_/{url}")
                    if _es_csv(b):
                        datos = (b, fuente)
                        break
                except Exception:
                    continue
            if not datos:
                estado[destino.name] = "sin respuesta"
                continue
            filas = lambda x: x.count(b"\n")  # noqa: E731
            if destino.exists() and filas(datos[0]) < filas(destino.read_bytes()):
                estado[destino.name] = "más viejo que el guardado: se deja el actual"
                continue
            destino.write_bytes(datos[0])
            estado[destino.name] = f"actualizado ({datos[1]}, {filas(datos[0]) - 1} partidos)"
    return estado


def save_report() -> None:
    """Corre el análisis y lo guarda en REPORT_PATH (para la tarea semanal)."""
    salida = io.StringIO()
    with contextlib.redirect_stdout(salida):
        main()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(f"Generado {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC\n\n" + salida.getvalue(),
                           encoding="utf-8")


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    df = load()
    print(f"{len(df)} partidos ({df.temporada.min()}-{df.temporada.max()}), 5 grandes ligas\n")
    print("== Según la cuota del FAVORITO (todas las ligas)")
    print(por_favorito(df).to_string())
    g = df[df.fav.isin(GRANDES)]
    print(f"\n== Solo los GRANDES como favoritos ({len(g)} partidos)")
    print(por_favorito(g).to_string())
    print("\n== GRANDES con cuota 1.50 o más, por equipo")
    print(grandes_por_equipo(df).to_string())
    print("\n== Cuota vs. realidad (goles 2.5 y hándicap del no favorito)")
    print(precios(df).to_string())


if __name__ == "__main__":
    if "--actualizar" in sys.argv:
        for archivo, est in update().items():
            print(archivo, est)
        save_report()
        print("Reporte:", REPORT_PATH)
    else:
        main()
