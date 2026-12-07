"""Does the as-issued weather forecast predict what the rolling optimizer gets wrong? (2024 only)

For each delivery day D (2024-02-24 .. 2024-12-31) we build features that were public at the
DAM decision (10:00 on D-1) and three targets that only become known later:

  spike      RT spike day: max hourly RT price on D > 2 x max DAM price on D and > $150/MWh.
             Selling day-ahead on such a day is what lost money in the spike weeks.
  dam_regret log(1 + sum over hours of max(RT - DAM, 0)): how much a day-ahead sell can be
             undercut by real time.
  spread_err actual DAM spread (max - min) on D minus the optimizer's forecast spread
             (same-hour mean of the last 7 published DAM days). Battery profit comes from spread.

Two feature sets, compared with month-blocked cross-validation (ridge regression in numpy):
  prices   what the optimizer already has (past DAM / RT prices) + weekend flag
  +weather prices + 48-hour-ahead weather forecasts for D (load-center temperature, West Texas
           wind, far-west solar), as levels and as changes vs the previous 7 days' forecasts.
2025 is not touched.

  uv run python scripts/weather_signal.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from gridbid.data.ercot import load_prices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "weather"
TZ = "US/Central"
LOAD = ["dallas", "houston", "san_antonio", "austin"]
WIND = ["sweetwater", "amarillo", "midland"]
SOLAR = ["fort_stockton", "midland"]


def weather_daily() -> pd.DataFrame:
    w = pd.read_parquet(ROOT / "data" / "processed" / "weather_d2_2024_2025.parquet")
    w["local"] = w["valid_utc"].dt.tz_convert(TZ)
    w["date"] = w["local"].dt.date
    w["hour"] = w["local"].dt.hour
    load = w[w.site.isin(LOAD)].groupby(["date", "hour"]).temperature_2m.mean().unstack()
    wind = w[w.site.isin(WIND)].groupby(["date", "hour"]).wind_speed_100m.mean().unstack()
    sol = w[w.site.isin(SOLAR)].groupby(["date", "hour"]).shortwave_radiation.mean().unstack()
    d = pd.DataFrame({
        "t_max": load.max(axis=1), "t_min": load.min(axis=1),
        "cdh": (load - 24).clip(lower=0).sum(axis=1), "hdh": (12 - load).clip(lower=0).sum(axis=1),
        "wind_day": wind.mean(axis=1), "wind_eve": wind[[17, 18, 19, 20, 21]].mean(axis=1),
        "wind_min": wind.min(axis=1), "solar": sol.sum(axis=1) / 1000,
    })
    d.index = pd.to_datetime(d.index)
    prev = d.shift(1).rolling(7, min_periods=5).mean()  # earlier forecasts (also as-issued)
    for c in ["t_max", "t_min", "cdh", "hdh", "wind_day", "wind_eve", "solar"]:
        d[c + "_chg"] = d[c] - prev[c]
    return d


def price_daily(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p["date"] = pd.to_datetime(p["local_date"])
    p["hour"] = p["local_time"].dt.hour
    hr = p.groupby(["date", "hour"]).agg(rt=("rt_price", "mean"), dam=("dam_price", "first"))
    dam = hr.dam.unstack()
    rt = hr.rt.unstack()
    out = pd.DataFrame(index=dam.index)
    # targets
    out["spike"] = ((rt.max(axis=1) > 2 * dam.max(axis=1)) & (rt.max(axis=1) > 150)).astype(float)
    out["dam_regret"] = np.log1p((rt - dam).clip(lower=0).sum(axis=1))
    fc = dam.shift(1).rolling(7, min_periods=7).mean()  # optimizer's DAM forecast for D
    out["spread_err"] = (dam.max(axis=1) - dam.min(axis=1)) - (fc.max(axis=1) - fc.min(axis=1))
    # price features known at 10:00 on D-1 (DAM for D-1 is published on D-2; RT up to ~10:00 D-1)
    out["fc_spread"] = fc.max(axis=1) - fc.min(axis=1)
    out["fc_mean"] = fc.mean(axis=1)
    out["dam_prev_max"] = dam.max(axis=1).shift(1)
    out["dam_prev_spread"] = (dam.max(axis=1) - dam.min(axis=1)).shift(1)
    rt_d2 = rt.shift(2)  # D-2 is the last full RT day
    out["rt_prev_max"] = np.log1p(rt_d2.max(axis=1).clip(lower=0))
    out["rt_prem_prev"] = np.log1p((rt.shift(2) - dam.shift(2)).clip(lower=0).sum(axis=1))
    out["rt_vol7"] = np.log1p(rt.std(axis=1).shift(2).rolling(7).mean())
    out["rt_morning_prev"] = rt.shift(1)[[6, 7, 8]].mean(axis=1)  # D-1 morning, before 10:00
    out["weekend"] = (out.index.dayofweek >= 5).astype(float)
    return out


PRICE_F = ["fc_spread", "fc_mean", "dam_prev_max", "dam_prev_spread", "rt_prev_max", "rt_prem_prev",
           "rt_vol7", "rt_morning_prev", "weekend"]
WX_F = ["t_max", "t_min", "cdh", "hdh", "wind_day", "wind_eve", "wind_min", "solar",
        "t_max_chg", "t_min_chg", "cdh_chg", "hdh_chg", "wind_day_chg", "wind_eve_chg", "solar_chg"]


def ridge_cv(df, feats, target, lam=3.0):
    """Month-blocked CV; returns out-of-fold predictions."""
    X, y, m = df[feats].to_numpy(float), df[target].to_numpy(float), df.index.month.to_numpy()
    pred = np.full(len(y), np.nan)
    for k in np.unique(m):
        tr, te = m != k, m == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = np.c_[np.ones(tr.sum()), (X[tr] - mu) / sd]
        reg = lam * np.eye(A.shape[1]); reg[0, 0] = 0
        beta = np.linalg.solve(A.T @ A + reg, A.T @ y[tr])
        pred[te] = np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ beta
    return pred


def auc(y, s):
    r = pd.Series(s).rank().to_numpy()
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prices = load_prices("HB_WEST", [2023, 2024])
    df = price_daily(prices).join(weather_daily(), how="inner")
    df = df[(df.index >= "2024-02-24") & (df.index <= "2024-12-31")].dropna()
    print(f"2024 days: {len(df)}, spike days: {int(df.spike.sum())}")
    rows = []
    rng = np.random.default_rng(0)
    for target in ["spike", "dam_regret", "spread_err"]:
        y = df[target].to_numpy()
        res = {}
        for name, feats in [("prices", PRICE_F), ("weather only", WX_F), ("prices+weather", PRICE_F + WX_F)]:
            p = ridge_cv(df, feats, target)
            res[name] = p
        # placebo: weather shuffled across days (keeps its distribution, breaks the link)
        sh = df.copy()
        sh[WX_F] = sh[WX_F].to_numpy()[rng.permutation(len(sh))]
        res["prices+shuffled weather"] = ridge_cv(sh, PRICE_F + WX_F, target)
        for name, p in res.items():
            if target == "spike":
                score, metric = auc(y, p), "AUC"
            else:
                score, metric = 1 - np.mean((y - p) ** 2) / np.var(y), "R2"
            rows.append(dict(target=target, features=name, metric=metric, score=round(float(score), 3)))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "signal_2024.csv", index=False)
    print(tab.pivot(index="features", columns="target", values="score").to_string())
    # which weather features matter (simple correlations with the targets, 2024)
    cor = df[WX_F + PRICE_F + ["spike", "dam_regret", "spread_err"]].corr()[["spike", "dam_regret", "spread_err"]]
    print("\ncorrelation with targets (2024):")
    print(cor.loc[WX_F + PRICE_F].round(2).to_string())
    df.to_parquet(OUT / "daily_2024.parquet")


if __name__ == "__main__":
    main()
