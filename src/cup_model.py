"""
Modelo para partidos de copa nacional entre equipos de distinta categoría
(dic-2026, pedido del usuario). Datos: src/domestic_cups.py (365scores).

Idea: cada equipo tiene ataque / defensa RELATIVOS a su propia liga (primera o
segunda), estimados con los partidos de liga de los 12 meses previos. Lo que
separa a una categoría de otra se estima con los partidos de copa ya jugados:

    log(goles esperados del local) = c + h + k·(ataque_local − defensa_visita)
                                     + A[cat_local] − D[cat_visita]

con A[1] = D[1] = 0 (primera), A[2]/D[2] para segunda y A[3]/D[3] para un
equipo de tercera o menos (sin datos propios: ataque = defensa = 0). k < 1
recoge que en copa los grandes rotan. Igual para el visitante (sin h).

Evaluación: se ajusta con temporadas anteriores y se prueba con las
siguientes; se compara contra la frecuencia histórica de cada cruce de
categorías (sin modelo).

Uso:
    python -m src.cup_model             # evaluación completa
    python -m src.cup_model --guardar   # ajusta con todo el historial y guarda los parámetros

Tips (app.py) usa day_predictions(): los partidos de copa del día en 365 con
estos parámetros (los guarda la tarea semanal en PARAMS_PATH).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from . import domestic_cups as dc

MESES_FORMA = 12
MAX_GOLES = 10
PARAMS_PATH = dc.DATA_DIR / "cup_model_params.json"
PARAM_NAMES = ["c", "h", "k", "A2", "D2", "A3", "D3"]


# --- Datos ------------------------------------------------------------------------

def _games(comp_id: int) -> pd.DataFrame:
    d = dc.load(comp_id)
    d["fecha"] = pd.to_datetime(d["fecha"], utc=True, errors="coerce")
    return d


@lru_cache(maxsize=None)
def _league(comp_id: int) -> pd.DataFrame:
    d = _games(comp_id)
    return d.dropna(subset=["hg", "ag", "fecha"])


def tiers() -> dict[tuple[int, int], int]:
    """(team_id, temporada) -> 1 (primera) / 2 (segunda). Los demás: 3."""
    t = {}
    for liga, (primera, segunda) in dc.LEAGUE_TIERS.items():
        for comp, nivel in ((segunda, 2), (primera, 1)):  # primera pisa a segunda
            d = _league(comp)
            for col in ("home_id", "away_id"):
                for team, temp in zip(d[col], d["temporada"]):
                    t[(int(team), int(temp))] = nivel
    return t


@lru_cache(maxsize=None)
def ratings(comp_id: int, mes: str) -> tuple[dict, float, float]:
    """Ataque y defensa por equipo (centrados en 0) con los partidos de liga de
    los 12 meses antes de `mes` ('2026-01'). Devuelve ({team_id: (at, de)}, mu, h)."""
    fin = pd.Timestamp(mes + "-01", tz="UTC")
    d = _league(comp_id)
    d = d[(d.fecha < fin) & (d.fecha >= fin - pd.DateOffset(months=MESES_FORMA))]
    if len(d) < 60:
        return {}, np.nan, np.nan
    equipos = sorted(set(d.home_id) | set(d.away_id))
    ix = {t: i for i, t in enumerate(equipos)}
    n = len(equipos)
    hi, ai = d.home_id.map(ix).values, d.away_id.map(ix).values
    hg, ag = d.hg.values, d.ag.values

    def nll(p):
        mu, h, at, de = p[0], p[1], p[2:2 + n], p[2 + n:]
        lh = mu + h + at[hi] - de[ai]
        la = mu + at[ai] - de[hi]
        reg = 0.5 * (at @ at + de @ de)  # contracción suave
        return (np.exp(lh) - hg * lh).sum() + (np.exp(la) - ag * la).sum() + reg

    x0 = np.r_[np.log(max((hg.mean() + ag.mean()) / 2, 0.3)), 0.2, np.zeros(2 * n)]
    r = minimize(nll, x0, method="L-BFGS-B")
    at, de = r.x[2:2 + n], r.x[2 + n:]
    at, de = at - at.mean(), de - de.mean()
    return {t: (at[i], de[i]) for t, i in ix.items()}, float(r.x[0]), float(r.x[1])


def cup_frame() -> pd.DataFrame:
    """Partidos de copa terminados (90') con la categoría y la fuerza de cada equipo."""
    nivel = tiers()
    filas = []
    for code, (cid, nombre, liga) in dc.CUPS.items():
        d = _games(cid).dropna(subset=["hg90", "ag90", "fecha"])
        primera, segunda = dc.LEAGUE_TIERS[liga]
        for r in d.itertuples(index=False):
            mes = r.fecha.strftime("%Y-%m")
            fila = {"copa": code, "fecha": r.fecha, "temporada": int(r.temporada), "home": r.home, "away": r.away,
                    "hg": r.hg90, "ag": r.ag90, "neutral": int(code in dc.NEUTRAL)}
            for lado, team in (("h", r.home_id), ("a", r.away_id)):
                t = nivel.get((int(team), int(r.temporada)), 3)
                at = de = 0.0
                if t in (1, 2):
                    rt, _, _ = ratings(primera if t == 1 else segunda, mes)
                    at, de = rt.get(int(team), (0.0, 0.0))
                fila.update({f"cat_{lado}": t, f"at_{lado}": at, f"de_{lado}": de})
            filas.append(fila)
    df = pd.DataFrame(filas)
    return df[(df.cat_h <= 2) | (df.cat_a <= 2)].reset_index(drop=True)  # al menos uno profesional


# --- Modelo -------------------------------------------------------------------------

def _rates(p, d: pd.DataFrame):
    c, h, k, a2, d2, a3, d3 = p
    A = {1: 0.0, 2: a2, 3: a3}
    D = {1: 0.0, 2: d2, 3: d3}
    Ah, Aa = d.cat_h.map(A).values, d.cat_a.map(A).values
    Dh, Da = d.cat_h.map(D).values, d.cat_a.map(D).values
    local = 1 - (d["neutral"].values if "neutral" in d else 0)  # cancha neutral: sin ventaja de local
    lh = c + h * local + k * (d.at_h.values - d.de_a.values) + Ah - Da
    la = c + k * (d.at_a.values - d.de_h.values) + Aa - Dh
    return np.exp(lh), np.exp(la)


def fit(train: pd.DataFrame) -> np.ndarray:
    def nll(p):
        lh, la = _rates(p, train)
        return (lh - train.hg.values * np.log(lh)).sum() + (la - train.ag.values * np.log(la)).sum()

    r = minimize(nll, np.array([0.3, 0.2, 0.8, -0.4, -0.4, -0.8, -0.8]), method="L-BFGS-B")
    return r.x


def probabilities(p, d: pd.DataFrame) -> pd.DataFrame:
    lh, la = _rates(p, d)
    g = np.arange(MAX_GOLES + 1)
    ph = poisson.pmf(g[None, :], lh[:, None])
    pa = poisson.pmf(g[None, :], la[:, None])
    m = ph[:, :, None] * pa[:, None, :]  # partido x goles local x goles visita
    i, j = np.indices((MAX_GOLES + 1, MAX_GOLES + 1))
    return pd.DataFrame({
        "p_h": (m * (i > j)).sum((1, 2)), "p_d": (m * (i == j)).sum((1, 2)), "p_a": (m * (i < j)).sum((1, 2)),
        "p_o25": (m * ((i + j) > 2.5)).sum((1, 2)), "p_btts": (m * ((i > 0) & (j > 0))).sum((1, 2)),
        "xg_h": lh, "xg_a": la}, index=d.index)


def _baseline(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Sin modelo: frecuencia de cada resultado en el mismo cruce de categorías."""
    t = train.assign(res=np.sign(train.hg - train.ag), o25=(train.hg + train.ag) > 2.5,
                     btts=(train.hg > 0) & (train.ag > 0))
    f = t.groupby(["cat_h", "cat_a"]).agg(p_h=("res", lambda s: (s > 0).mean()), p_d=("res", lambda s: (s == 0).mean()),
                                          p_a=("res", lambda s: (s < 0).mean()), p_o25=("o25", "mean"),
                                          p_btts=("btts", "mean"))
    glob = f.mean()
    return test[["cat_h", "cat_a"]].join(f, on=["cat_h", "cat_a"]).fillna(glob)[list(f.columns)]


def _metrics(pr: pd.DataFrame, d: pd.DataFrame) -> dict:
    res = np.sign(d.hg - d.ag)
    y = np.c_[res > 0, res == 0, res < 0].astype(float)
    P = pr[["p_h", "p_d", "p_a"]].clip(1e-6).values
    fav = P.argmax(1)
    o25, btts = ((d.hg + d.ag) > 2.5).astype(float), ((d.hg > 0) & (d.ag > 0)).astype(float)
    return {"partidos": len(d), "logloss_1x2": -np.log((P * y).sum(1)).mean(),
            "brier_1x2": ((P - y) ** 2).sum(1).mean(), "acierto_favorito_%": 100 * y[np.arange(len(y)), fav].mean(),
            "brier_mas_2_5": ((pr.p_o25 - o25) ** 2).mean(), "brier_ambos": ((pr.p_btts - btts) ** 2).mean()}


def calibration(pr: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Probabilidad del favorito (90') contra lo que pasó."""
    res = np.sign(d.hg - d.ag)
    p_fav = pr[["p_h", "p_a"]].max(1)
    gano = np.where(pr.p_h >= pr.p_a, res > 0, res < 0)
    x = pd.DataFrame({"p": p_fav, "y": gano, "b": pd.cut(p_fav, [0, .5, .6, .7, .8, 1])})
    t = x.groupby("b", observed=True).agg(partidos=("y", "size"), modelo=("p", "mean"), real=("y", "mean"))
    t[["modelo", "real"]] *= 100
    return t.round(1)


def evaluate(df: pd.DataFrame | None = None, corte: int = 2026) -> dict:
    df = cup_frame() if df is None else df
    train, test = df[df.temporada < corte], df[df.temporada >= corte]
    p = fit(train)
    pr, base = probabilities(p, test), _baseline(train, test)
    return {"params": dict(zip(["c", "h", "k", "A2", "D2", "A3", "D3"], np.round(p, 3))),
            "modelo": _metrics(pr, test), "sin_modelo": _metrics(base, test),
            "calibracion": calibration(pr, test), "test": test.join(pr), "train_n": len(train)}


# --- Para Tips ---------------------------------------------------------------------

def save_params() -> dict:
    """Ajusta con TODO el historial de copa y guarda los parámetros."""
    df = cup_frame()
    p = fit(df)
    datos = {"params": dict(zip(PARAM_NAMES, map(float, p))), "partidos": len(df),
             "ajustado": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
    PARAMS_PATH.write_text(json.dumps(datos, indent=1), encoding="utf-8")
    return datos


def load_params() -> np.ndarray | None:
    if not PARAMS_PATH.exists():
        return None
    p = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))["params"]
    return np.array([p[n] for n in PARAM_NAMES])


def _tier_now(team_id: int, temporada: int, liga: str) -> tuple[int, int | None]:
    """(categoría, id 365 de su liga) del equipo esta temporada (o la anterior
    si todavía no jugó de liga)."""
    primera, segunda = dc.LEAGUE_TIERS[liga]
    for temp in (temporada, temporada - 1):
        for comp, nivel in ((primera, 1), (segunda, 2)):
            d = _league(comp)
            d = d[d.temporada == temp]
            if ((d.home_id == team_id) | (d.away_id == team_id)).any():
                return nivel, comp
    return 3, None


def day_predictions(fecha_iso: str) -> pd.DataFrame:
    """Partidos de copa por jugar en `fecha_iso` (día de Colombia) con las
    columnas de las predicciones de liga (probabilidades en %)."""
    from . import scores365

    p = load_params()
    if p is None:
        return pd.DataFrame()
    ini = datetime.strptime(fecha_iso, "%Y-%m-%d").replace(tzinfo=timezone(timedelta(hours=-5)))
    desde = ini.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hasta = (ini + timedelta(days=1)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    mes = ini.strftime("%Y-%m")
    filas = []
    for code, (cid, nombre, liga) in dc.CUPS.items():
        for g in scores365.games(code, desde, hasta):
            if g.get("statusGroup") != scores365.STATUS_SCHEDULED:
                continue
            h, a = g.get("homeCompetitor") or {}, g.get("awayCompetitor") or {}
            fila = {"competition": code, "competition_name": nombre, "utc_date": scores365._utc(g.get("startTime")),
                    "home_team": h.get("name"), "away_team": a.get("name"), "home_team_short": h.get("name"),
                    "away_team_short": a.get("name"), "status": "SCHEDULED", "low_confidence": False,
                    "matchday": None, "ronda": g.get("roundName") or g.get("stageName"),
                    "neutral": int(code in dc.NEUTRAL)}
            temporada = dc.season_of(ini.date())
            for lado, eq in (("h", h), ("a", a)):
                t, comp = _tier_now(int(eq.get("id") or 0), temporada, liga)
                at = de = 0.0
                if comp is not None:
                    rt, _, _ = ratings(comp, mes)
                    at, de = rt.get(int(eq.get("id")), (0.0, 0.0))
                fila.update({f"cat_{lado}": t, f"at_{lado}": at, f"de_{lado}": de, f"{lado}_id": int(eq.get("id") or 0),
                             f"liga_{lado}": comp})
            fila["home_id"], fila["away_id"] = fila.pop("h_id"), fila.pop("a_id")
            if fila["cat_h"] == 3 and fila["cat_a"] == 3:
                continue  # dos amateurs: sin datos para nada
            filas.append(fila)
    if not filas:
        return pd.DataFrame()
    df = pd.DataFrame(filas)
    pr = probabilities(p, df)
    df["home_win"], df["draw"], df["away_win"] = 100 * pr.p_h, 100 * pr.p_d, 100 * pr.p_a
    df["over_2_5"], df["btts"] = 100 * pr.p_o25, 100 * pr.p_btts
    df["home_xg"], df["away_xg"] = pr.xg_h, pr.xg_a
    cat = {1: "1ª", 2: "2ª", 3: "3ª o menos"}
    df["competition_name"] = df["competition_name"] + " (" + df.cat_h.map(cat) + " vs " + df.cat_a.map(cat) + ")"
    return df.drop(columns=["at_h", "de_h", "at_a", "de_a"])


def main() -> None:
    pd.set_option("display.width", 250)
    df = cup_frame()
    print(f"{len(df)} partidos de copa con al menos un equipo profesional")
    print(df.groupby(["copa", "temporada"]).size().unstack(fill_value=0).to_string())
    print("\nCruces de categoría:", df.groupby(["cat_h", "cat_a"]).size().to_dict())
    r = evaluate(df)
    print(f"\nAjuste con {r['train_n']} partidos (temporadas < 2026/27); prueba con 2026/27")
    print("Parámetros:", r["params"])
    print(pd.DataFrame({"modelo": r["modelo"], "sin modelo (frecuencia del cruce)": r["sin_modelo"]}).round(3).to_string())
    print("\nCalibración del favorito (prueba):")
    print(r["calibracion"].to_string())
    t = r["test"]
    t["cruce"] = t.cat_h.astype(str) + "v" + t.cat_a.astype(str)
    print("\nPor cruce (prueba):")
    print(t.groupby("cruce").apply(lambda z: pd.Series(_metrics(z[["p_h", "p_d", "p_a", "p_o25", "p_btts"]], z)))
          .round(3).to_string())


if __name__ == "__main__":
    if "--guardar" in sys.argv:
        print(save_params())
    else:
        main()
