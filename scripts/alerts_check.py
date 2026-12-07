"""Do ERCOT's public grid alerts (Weather Watches, conservation appeals, 2024-2025 press releases)
precede price spikes at HB_WEST?   uv run python scripts/alerts_check.py
"""
import pandas as pd

from gridbid.data.ercot import load_prices

p = load_prices("HB_WEST", [2024, 2025])
p["date"] = pd.to_datetime(p.local_date); p["hour"] = p.local_time.dt.hour
hr = p.groupby(["date", "hour"]).agg(rt=("rt_price", "mean"), dam=("dam_price", "first"))
rt, dam = hr.rt.unstack(), hr.dam.unstack()
d = pd.DataFrame({"rt_max": rt.max(1), "dam_max": dam.max(1), "regret": (rt - dam).clip(lower=0).sum(1)})
d = d[(d.index >= "2024-01-01") & (d.index <= "2025-12-04")]
d["spike"] = (d.rt_max > 2 * d.dam_max) & (d.rt_max > 150)
a = pd.read_csv("data/processed/ercot_alerts_2024_2025.csv", parse_dates=["issued_date", "covers_start", "covers_end"])
d["alert"] = False
for _, r in a.iterrows():
    d.loc[r.covers_start:r.covers_end, "alert"] = True
print(f"days {len(d)}, spike days {d.spike.sum()}, alert days {d.alert.sum()}")
print(f"spike days with an alert: {(d.spike & d.alert).sum()} (recall {(d.spike & d.alert).sum() / d.spike.sum():.1%})")
print(f"alert days that spiked: {(d.spike & d.alert).sum()} / {d.alert.sum()}")
print(f"share of day-ahead-sell regret on alert days: {d[d.alert].regret.sum() / d.regret.sum():.1%}")
d.to_csv("results/weather/alerts_vs_spikes.csv")
