"""Does weather improve the optimizer's hourly DAM price forecast? (2024, month-blocked CV)

Baseline = the optimizer's forecast: same-hour mean of the last 7 published DAM days.
Model    = ridge on [baseline, D-1 same hour DAM, hour dummies x (weather at that hour, daily weather)].
Reports MAE and the error in each day's max-min spread (what the battery LP cares about).

  uv run python scripts/weather_forecast_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from weather_signal import ROOT, TZ, LOAD, WIND, SOLAR, OUT  # noqa: E402
from gridbid.data.ercot import load_prices  # noqa: E402

p = load_prices("HB_WEST", [2023, 2024])
p["date"] = pd.to_datetime(p["local_date"]); p["hour"] = p["local_time"].dt.hour
dam = p.groupby(["date", "hour"]).dam_price.first().unstack()
fc = dam.shift(1).rolling(7, min_periods=7).mean()
w = pd.read_parquet(ROOT / "data" / "processed" / "weather_d2_2024_2025.parquet")
w["local"] = w.valid_utc.dt.tz_convert(TZ); w["date"] = pd.to_datetime(w.local.dt.date); w["hour"] = w.local.dt.hour
T = w[w.site.isin(LOAD)].groupby(["date", "hour"]).temperature_2m.mean().unstack()
W = w[w.site.isin(WIND)].groupby(["date", "hour"]).wind_speed_100m.mean().unstack()
S = w[w.site.isin(SOLAR)].groupby(["date", "hour"]).shortwave_radiation.mean().unstack()
Tc, Wc = T - T.shift(1).rolling(7).mean(), W - W.shift(1).rolling(7).mean()
rows = []
for d in dam.index:
    if d < pd.Timestamp("2024-02-24") or d not in T.index or d not in W.index:
        continue
    for h in range(24):
        if h not in dam.columns or pd.isna(dam.at[d, h]) or pd.isna(fc.at[d, h]):
            continue
        rows.append(dict(date=d, hour=h, y=dam.at[d, h], fc=fc.at[d, h], prev=dam.shift(1).at[d, h],
                         t=T.at[d, h], w=W.at[d, h], s=S.at[d, h], tc=Tc.at[d, h], wc=Wc.at[d, h],
                         tmax=T.loc[d].max(), wmin=W.loc[d].min()))
df = pd.DataFrame(rows).dropna()
H = pd.get_dummies(df.hour, prefix="h").astype(float)
wx = ["t", "w", "s", "tc", "wc", "tmax", "wmin"]
inter = pd.concat({f"{v}_h{h}": df[v] * H[f"h_{h}"] for v in ["t", "w", "tc", "wc"] for h in range(24)}, axis=1)
Xb = pd.concat([df[["fc", "prev"]], H], axis=1)
Xw = pd.concat([Xb, df[wx], inter], axis=1)


def cv(X, lam):
    X = X.to_numpy(float); y = df.y.to_numpy(); m = df.date.dt.month.to_numpy(); pred = np.full(len(y), np.nan)
    for k in np.unique(m):
        tr, te = m != k, m == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = np.c_[np.ones(tr.sum()), (X[tr] - mu) / sd]; R = lam * np.eye(A.shape[1]); R[0, 0] = 0
        b = np.linalg.solve(A.T @ A + R, A.T @ y[tr]); pred[te] = np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ b
    return pred


res = {"optimizer (7-day mean)": df.fc.to_numpy(), "ridge, prices only": cv(Xb, 10), "ridge, prices+weather": cv(Xw, 30)}
out = []
for k, pr in res.items():
    e = df.assign(pr=pr)
    g = e.groupby("date")
    spread_err = ((g.y.max() - g.y.min()) - (g.pr.max() - g.pr.min())).abs()
    # how well does the forecast rank the hours within a day (what decides charge vs discharge)?
    rank_corr = g.apply(lambda x: x.y.corr(x.pr, method="spearman")).mean()
    out.append(dict(forecast=k, mae=np.mean(np.abs(e.y - e.pr)), spread_abs_err=spread_err.mean(),
                    within_day_rank_corr=rank_corr))
t = pd.DataFrame(out).set_index("forecast").round(3)
t.to_csv(OUT / "forecast_test_2024.csv")
print(f"{df.date.nunique()} days of 2024, DAM at HB_WEST, $/MWh"); print(t.to_string())
