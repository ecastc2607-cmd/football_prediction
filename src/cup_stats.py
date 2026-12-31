"""
Estadísticas (corners, tiros, tarjetas, faltas, fueras de juego, paradas) en
partidos de copa nacional (dic-2026, pedido del usuario). Datos: estadísticas
de 365scores por partido (src/domestic_cups.py, stats_{id}.csv).

Mismo esquema que los goles de copa (src/cup_model.py), una regresión Poisson
por estadística y lado:

    log(esperado del local) = c[copa] + h + k1·log(produce_local) + k2·log(concede_visita)
                              + A[cat_local] − D[cat_visita]

`produce` / `concede` son los factores del equipo en SU liga (primera o
segunda, 12 meses previos, encogidos hacia 1 con 15 partidos fantasma, como
totals_model.py); un equipo de tercera o menos vale 1 y su categoría lo
corrige (A3/D3). La dispersión (binomial negativa) se estima de los residuos.

Partidos con prórroga: fuera del ajuste y de la prueba (las casas liquidan
las estadísticas a los 90' y 365 da el total del partido).

Evaluación: ajuste con temporadas < 2026/27, prueba con 2026/27, contra la
frecuencia del mismo cruce de categorías (sin modelo); un mercado queda
habilitado en Tips solo si sus picks (>= 65%) acertaron al menos lo que
prometían en la prueba.

Uso:
    python -m src.cup_stats            # evaluación
    python -m src.cup_stats --guardar  # ajuste con todo + mercados habilitados
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import nbinom, poisson

from . import config
from . import cup_model as cm
from . import domestic_cups as dc

PRIOR_GAMES = 15
MIN_PROB = 0.65
PARAMS_PATH = dc.DATA_DIR / "cup_stats_params.json"
CUP_CODES = [c for c in dc.CUPS if c not in dc.SUPERCUP_OF]  # las supercopas usan la copa de su país

# clave -> (nombre en Tips, columnas de 365 que se suman, líneas del total, líneas por equipo)
STATS = {
    "cor": ("Corners", ["corners"], [6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5], []),
    "sot": ("Tiros al arco", ["remates_a_puerta"], [6.5, 7.5, 8.5, 9.5, 10.5], [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]),
    "sho": ("Remates totales", ["remates_totales"], [20.5, 22.5, 24.5, 26.5, 28.5], []),
    "tar": ("Tarjetas", ["tarjetas_amarillas", "tarjetas_rojas"], [2.5, 3.5, 4.5, 5.5, 6.5], []),
    "fal": ("Faltas", ["faltas"], [19.5, 21.5, 23.5, 25.5], [9.5, 10.5, 11.5, 12.5, 13.5]),
    "off": ("Fueras de juego", ["fueras_de_juego"], [2.5, 3.5, 4.5], []),
    "ata": ("Paradas", ["atajadas"], [4.5, 5.5, 6.5, 7.5], [1.5, 2.5, 3.5, 4.5]),
}
SIDE_NAMES = {"home": "del local", "away": "del visitante"}


# --- Datos ------------------------------------------------------------------------

def _stat(df: pd.DataFrame, key: str, lado: str) -> pd.Series:
    cols = [f"{c}_{lado}" for c in STATS[key][1]]
    pesos = [config.STAT_WEIGHT.get(c, 1) for c in STATS[key][1]]  # la roja cuenta 2
    return (df[cols] * pesos).sum(axis=1, min_count=len(cols))


@lru_cache(maxsize=None)
def _games_stats(comp_id: int) -> pd.DataFrame:
    g = dc.load(comp_id)
    g["fecha"] = pd.to_datetime(g["fecha"], utc=True, errors="coerce")
    s = dc.load_stats(comp_id)
    d = g.merge(s, on="game_id", how="inner")
    return d[d["corners_home"].notna()]


@lru_cache(maxsize=None)
def team_factors(comp_id: int, mes: str, key: str) -> tuple[dict, float]:
    """{team_id: (produce, concede)} en su liga, 12 meses antes de `mes`; y el promedio por equipo."""
    fin = pd.Timestamp(mes + "-01", tz="UTC")
    d = _games_stats(comp_id)
    d = d[(d.fecha < fin) & (d.fecha >= fin - pd.DateOffset(months=cm.MESES_FORMA))]
    h, a = _stat(d, key, "home"), _stat(d, key, "away")
    ok = h.notna() & a.notna()
    d, h, a = d[ok], h[ok], a[ok]
    if len(d) < 60:
        return {}, np.nan
    prom = float(pd.concat([h, a]).mean())
    filas = pd.concat([pd.DataFrame({"t": d.home_id.values, "p": h.values, "c": a.values}),
                       pd.DataFrame({"t": d.away_id.values, "p": a.values, "c": h.values})])
    t = filas.groupby("t").agg(n=("p", "size"), p=("p", "sum"), c=("c", "sum"))
    prod = ((t.p + PRIOR_GAMES * prom) / (t.n + PRIOR_GAMES)) / prom
    conc = ((t.c + PRIOR_GAMES * prom) / (t.n + PRIOR_GAMES)) / prom
    return {int(i): (float(prod[i]), float(conc[i])) for i in t.index}, prom


def _with_factors(base: pd.DataFrame, key: str) -> pd.DataFrame:
    """Agrega produce/concede de cada equipo (1 si no tiene liga con datos)."""
    out = base.copy()
    for lado in ("h", "a"):
        p, c = [], []
        for r in base.itertuples(index=False):
            comp = getattr(r, f"liga_{lado}")
            f = team_factors(int(comp), r.mes, key)[0] if comp == comp and comp else {}
            pc = f.get(int(getattr(r, f"id_{lado}")), (1.0, 1.0))
            p.append(pc[0]); c.append(pc[1])
        out[f"prod_{lado}"], out[f"conc_{lado}"] = p, c
    return out


@lru_cache(maxsize=1)
def cup_base() -> pd.DataFrame:
    """Partidos de copa con estadísticas (sin prórroga), categoría y liga de cada equipo."""
    nivel = cm.tiers()
    filas = []
    for code, (cid, nombre, liga) in dc.CUPS.items():
        if code in dc.SUPERCUP_OF:
            continue
        d = _games_stats(cid)
        d = d[d.estado.astype(str).isin(["Ended", "FT"])].copy()
        for key in STATS:
            d[f"{key}_h"], d[f"{key}_a"] = _stat(d, key, "home"), _stat(d, key, "away")
        primera, segunda = dc.LEAGUE_TIERS[liga]
        for r in d.itertuples(index=False):
            fila = {"copa": code, "fecha": r.fecha, "temporada": int(r.temporada), "mes": r.fecha.strftime("%Y-%m"),
                    "home": r.home, "away": r.away, "id_h": int(r.home_id), "id_a": int(r.away_id)}
            for lado, team in (("h", r.home_id), ("a", r.away_id)):
                t = nivel.get((int(team), int(r.temporada)), 3)
                fila[f"cat_{lado}"] = t
                fila[f"liga_{lado}"] = primera if t == 1 else segunda if t == 2 else None
            for key in STATS:
                fila[f"{key}_h"], fila[f"{key}_a"] = getattr(r, f"{key}_h"), getattr(r, f"{key}_a")
            filas.append(fila)
    df = pd.DataFrame(filas)
    return df[(df.cat_h <= 2) | (df.cat_a <= 2)].reset_index(drop=True)


# --- Modelo -------------------------------------------------------------------------

def _design(d: pd.DataFrame, lado: str):
    """Variables de un lado ('h' = local, 'a' = visitante)."""
    otro = "a" if lado == "h" else "h"
    copa = np.array([CUP_CODES.index(dc.SUPERCUP_OF.get(c, c)) for c in d.copa])
    local = float(lado == "h") * (1 - (d["neutral"].values if "neutral" in d else 0))
    return (copa, local, np.log(d[f"prod_{lado}"].values), np.log(d[f"conc_{otro}"].values),
            d[f"cat_{lado}"].values, d[f"cat_{otro}"].values)


def _rate(p, X):
    copa, es_local, lp, lc, cat_own, cat_opp = X
    c, h, k1, k2, a2, d2, a3, d3 = p[:6], p[6], p[7], p[8], p[9], p[10], p[11], p[12]
    A = np.select([cat_own == 2, cat_own == 3], [a2, a3], 0.0)
    D = np.select([cat_opp == 2, cat_opp == 3], [d2, d3], 0.0)
    return np.exp(c[copa] + h * es_local + k1 * lp + k2 * lc + A - D)


def fit(train: pd.DataFrame, key: str) -> dict | None:
    d = train.dropna(subset=[f"{key}_h", f"{key}_a"])
    if len(d) < 80:
        return None
    Xh, Xa = _design(d, "h"), _design(d, "a")
    yh, ya = d[f"{key}_h"].values, d[f"{key}_a"].values

    def nll(p):
        lh, la = _rate(p, Xh), _rate(p, Xa)
        return (lh - yh * np.log(lh)).sum() + (la - ya * np.log(la)).sum()

    m = np.log(max(np.r_[yh, ya].mean(), 0.3))
    r = minimize(nll, np.r_[np.full(6, m), 0.1, 0.8, 0.8, 0.0, 0.0, 0.0, 0.0], method="L-BFGS-B")
    p = r.x
    lh, la = _rate(p, Xh), _rate(p, Xa)
    tot, mu = yh + ya, lh + la

    def k_of(y, m):
        exceso = ((y - m) ** 2 - m).sum()
        return float((m ** 2).sum() / exceso) if exceso > 0 else float("inf")

    return {"p": p.tolist(), "k_tot": k_of(tot, mu), "k_h": k_of(yh, lh), "k_a": k_of(ya, la)}


def _p_over(mu, line, k):
    mu = np.asarray(mu, dtype=float)
    if not np.isfinite(k):
        return 1 - poisson.cdf(np.floor(line), mu)
    return 1 - nbinom.cdf(np.floor(line), k, k / (k + mu))


def expected(model: dict, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    p = np.array(model["p"])
    return _rate(p, _design(d, "h")), _rate(p, _design(d, "a"))


# --- Evaluación ---------------------------------------------------------------------

def _mercados(key: str):
    """(mercado, lado del partido 'tot'/'home'/'away', línea)."""
    nombre, _, lineas, lineas_eq = STATS[key]
    out = [(f"{nombre}: {{}} de {l:g}", "tot", l) for l in lineas]
    out += [(f"{nombre} {SIDE_NAMES[s]}: {{}} de {l:g}", s, l) for s in ("home", "away") for l in lineas_eq]
    return out


def evaluate(corte: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(resumen por estadística, picks >= 65% en la prueba por mercado)."""
    base = cup_base()
    resumen, picks = [], []
    for key in STATS:
        df = _with_factors(base, key).dropna(subset=[f"{key}_h", f"{key}_a"])
        train, test = df[df.temporada < corte], df[df.temporada >= corte]
        model = fit(train, key)
        if model is None or len(test) < 30:
            continue
        lh, la = expected(model, test)
        y = {"tot": (test[f"{key}_h"] + test[f"{key}_a"]).values, "home": test[f"{key}_h"].values,
             "away": test[f"{key}_a"].values}
        mu = {"tot": lh + la, "home": lh, "away": la}
        k = {"tot": model["k_tot"], "home": model["k_h"], "away": model["k_a"]}
        # Sin modelo: la frecuencia del mismo cruce de categorías en el ajuste.
        ytr = {"tot": train[f"{key}_h"] + train[f"{key}_a"], "home": train[f"{key}_h"], "away": train[f"{key}_a"]}
        bm_m, bm_b = [], []
        for merc, lado, linea in _mercados(key):
            p = _p_over(mu[lado], linea, k[lado])
            p = 0.5 + 0.9 * (p - 0.5)  # misma contracción que totals_model
            real = (y[lado] > linea).astype(float)
            frec = train.assign(o=(ytr[lado] > linea).astype(float)).groupby(["cat_h", "cat_a"]).o.mean()
            pb = test.join(frec, on=["cat_h", "cat_a"])["o"].fillna((ytr[lado] > linea).mean()).values
            bm_m.append(((p - real) ** 2).mean()); bm_b.append(((pb - real) ** 2).mean())
            for lado_pick, pp, acierta in (("más", p, real), ("menos", 1 - p, 1 - real)):
                sel = pp >= MIN_PROB
                if sel.sum():
                    picks.append({"stat": key, "mercado": merc.format(lado_pick), "picks": int(sel.sum()),
                                  "prometido": pp[sel].mean(), "real": acierta[sel].mean()})
        resumen.append({"estadística": STATS[key][0], "partidos_ajuste": len(train), "partidos_prueba": len(test),
                        "promedio_real": y["tot"].mean(), "promedio_modelo": mu["tot"].mean(),
                        "brier_modelo": np.mean(bm_m), "brier_sin_modelo": np.mean(bm_b),
                        "k1_forma": model["p"][7], "k2_rival": model["p"][8]})
    return pd.DataFrame(resumen), pd.DataFrame(picks)


def allowed_markets(picks: pd.DataFrame, min_picks: int = 20) -> list[str]:
    """Mercados cuyos picks (>= 65%) en la prueba acertaron al menos lo prometido."""
    if picks.empty:
        return []
    ok = picks[(picks.picks >= min_picks) & (picks.real >= picks.prometido)]
    return sorted(ok.mercado)


# --- Para Tips ----------------------------------------------------------------------

def save_params() -> dict:
    resumen, picks = evaluate()
    base = cup_base()
    modelos = {}
    for key in STATS:
        m = fit(_with_factors(base, key), key)
        if m:
            modelos[key] = m
    datos = {"modelos": modelos, "mercados": allowed_markets(picks), "partidos": len(base),
             "ajustado": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
    PARAMS_PATH.write_text(json.dumps(datos, indent=1), encoding="utf-8")
    return datos


@lru_cache(maxsize=1)
def load_params() -> dict:
    return json.loads(PARAMS_PATH.read_text(encoding="utf-8")) if PARAMS_PATH.exists() else {}


def match_picks(row: dict | pd.Series, min_prob: float = MIN_PROB) -> list[tuple]:
    """Picks de estadísticas de un partido de copa del día (fila de
    cup_model.day_predictions): [(mercado, nombre, lado, línea, prob, esperado, equipo|None)]."""
    datos = load_params()
    permitidos = set(datos.get("mercados", []))
    if not permitidos:
        return []
    mes = pd.Timestamp(row["utc_date"]).strftime("%Y-%m")
    base = pd.DataFrame([{"copa": row["competition"], "mes": mes, "cat_h": int(row["cat_h"]),
                          "cat_a": int(row["cat_a"]), "id_h": int(row["home_id"]), "id_a": int(row["away_id"]),
                          "liga_h": row.get("liga_h"), "liga_a": row.get("liga_a"),
                          "neutral": int(row.get("neutral", 0) or 0)}])
    salida = []
    for key, model in datos.get("modelos", {}).items():
        d = _with_factors(base, key)
        lh, la = (float(v[0]) for v in expected(model, d))
        mu = {"tot": lh + la, "home": lh, "away": la}
        k = {"tot": model["k_tot"], "home": model["k_h"], "away": model["k_a"]}
        equipo = {"tot": None, "home": row["home_team"], "away": row["away_team"]}
        for merc, lado, linea in _mercados(key):
            p = 0.5 + 0.9 * (float(_p_over(mu[lado], linea, k[lado])) - 0.5)
            for lado_pick, prob in (("más", p), ("menos", 1 - p)):
                m = merc.format(lado_pick)
                if m in permitidos and prob >= min_prob:
                    salida.append((m, STATS[key][0] if lado == "tot" else f"{STATS[key][0]} por equipo",
                                   lado_pick, linea, prob, mu[lado], equipo[lado]))
    return salida


def main() -> None:
    pd.set_option("display.width", 250)
    resumen, picks = evaluate()
    print("Ajuste con temporadas < 2026/27, prueba con 2026/27 (partidos sin prórroga)")
    print(resumen.round(3).to_string(index=False))
    if not picks.empty:
        p = picks.sort_values(["stat", "mercado"])
        p[["prometido", "real"]] = (100 * p[["prometido", "real"]]).round(0)
        print("\nPicks >= 65% en la prueba:")
        print(p.to_string(index=False))
        print("\nHabilitados:", allowed_markets(picks))


if __name__ == "__main__":
    if "--guardar" in sys.argv:
        d = save_params()
        print({k: v for k, v in d.items() if k != "modelos"})
    else:
        main()
