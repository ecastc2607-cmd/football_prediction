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
    python -m src.odds_patterns
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

DATA_DIR = config.ROOT_DIR / "data" / "external" / "football_data"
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
    df["tarjetas"] = df["HY"] + df["AY"] + df["HR"].fillna(0) + df["AR"].fillna(0)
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
    alta = g[g.c_fav >= 1.5]
    t = alta.groupby(alta.fav.map(GRANDES)).agg(
        partidos=("gf", "size"), cuota_media=("c_fav", "mean"), cuota_promete=("p_fav", "mean"),
        gana=("gf", lambda s: (s > alta.loc[s.index, "gc"]).mean()),
        rival_marca=("gc", lambda s: (s > 0).mean()))
    t[["cuota_promete", "gana", "rival_marca"]] *= 100
    t["diferencia_pts"] = t.gana - t.cuota_promete
    print(t[t.partidos >= 8].sort_values("diferencia_pts").round(1).to_string())
    print("\n== Cuota vs. realidad (goles 2.5 y hándicap del no favorito)")
    print(precios(df).to_string())


if __name__ == "__main__":
    main()
